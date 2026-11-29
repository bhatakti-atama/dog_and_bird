"""CPU MuJoCo ONNX policy runner for Plan 2's stand-jump policy (and reference for Plan 3 C++).

Reads all control parameters (timestep, decimation, action scale, clip_actions, default joint
positions, observation scales, ray-cast grid, and motor limits) directly from the task config
so CPU evaluation matches MuJoCo Warp training.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from dogbird_training.jump_rules import is_failure_contact_geom
from dogbird_training.robot import go2_entity_cfg
from dogbird_training.tasks.stand_jump import (
    stand_jump_entity_cfg,
    stand_jump_env_cfg,
    stand_jump_rl_cfg,
)


def dc_motor_torque(
    q: np.ndarray,
    qd: np.ndarray,
    q_target: np.ndarray,
    kp: np.ndarray | float,
    kd: np.ndarray | float,
    effort_limit: np.ndarray | float,
    velocity_limit: np.ndarray | float,
    saturation_effort: np.ndarray | float | None = None,
) -> np.ndarray:
    """Exact numpy equivalent of mjlab's DcMotorActuator.control_law (pd_torque + dc_motor_clip)."""
    sat = effort_limit if saturation_effort is None else saturation_effort
    torque = kp * (q_target - q) - kd * qd
    vel_at_lim = velocity_limit * (1.0 + effort_limit / sat)
    vel_clipped = np.clip(qd, -vel_at_lim, vel_at_lim)
    top = np.minimum(sat * (1.0 - vel_clipped / velocity_limit), effort_limit)
    bottom = np.maximum(sat * (-1.0 - vel_clipped / velocity_limit), -effort_limit)
    return np.clip(torque, bottom, top)


def _wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_from_xmat(mat: np.ndarray) -> float:
    return float(math.atan2(mat[1, 0], mat[0, 0]))


class CpuJumpRunner:
    """Runs an exported stand-jump ONNX policy on a standalone exported gap scene in CPU MuJoCo."""

    def __init__(self, scene_xml: Path | str, onnx_path: Path | str):
        self.scene_xml = Path(scene_xml)
        self.onnx_path = Path(onnx_path)

        env_cfg = stand_jump_env_cfg(play=True)
        rl_cfg = stand_jump_rl_cfg()
        self.decimation: int = env_cfg.decimation
        self.physics_dt: float = env_cfg.sim.mujoco.timestep
        self.step_dt: float = self.physics_dt * self.decimation
        self.action_scale: float = float(env_cfg.actions["joint_pos"].scale)
        self.clip_actions: float | None = rl_cfg.clip_actions

        jump_scan_cfg = next(s for s in env_cfg.scene.sensors if s.name == "jump_scan")
        self.max_distance: float = float(jump_scan_cfg.max_distance)
        sx, sy = jump_scan_cfg.pattern.size
        res = jump_scan_cfg.pattern.resolution
        xs = np.arange(-sx / 2, sx / 2 + res * 0.5, res, dtype=np.float64)
        ys = np.arange(-sy / 2, sy / 2 + res * 0.5, res, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        self._grid_x = gx.ravel()
        self._grid_y = gy.ravel()
        self._num_rays = len(self._grid_x)

        # Build CPU MuJoCo model using mjlab's Entity spec (identical robot, sites, sensors, collisions).
        from mjlab.entity.entity import Entity

        entity = Entity(stand_jump_entity_cfg())
        spec = entity.spec
        spec.meshdir = os.path.join(spec.modelfiledir, spec.meshdir)

        # Copy the terrain boxes from scene_xml into a 'terrain' body in spec.
        scene_spec = mujoco.MjSpec.from_file(str(self.scene_xml))
        t_body = spec.worldbody.add_body(name="terrain")
        for g in scene_spec.body("terrain").geoms:
            t_body.add_geom(
                type=g.type,
                size=list(g.size),
                pos=list(g.pos),
                rgba=list(g.rgba),
                group=0,
            )

        self.model = spec.compile()
        env_cfg.sim.mujoco.apply(self.model)
        self.data = mujoco.MjData(self.model)

        # Resolve joint, actuator, site, and sensor bindings.
        self._base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self._terrain_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
        self._scan_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "scan_center")
        self._foot_site_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, s) for s in ("FL", "FR", "RL", "RR")
        ]
        self._foot_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{s}_foot_collision")
            for s in ("FL", "FR", "RL", "RR")
        ]
        self._failure_geom_ids = {
            gid
            for gid in range(self.model.ngeom)
            if is_failure_contact_geom(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "")
        }

        imu_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
        assert imu_sid >= 0, "imu_ang_vel sensor missing from Go2 spec"
        self._imu_ang_vel_adr = int(self.model.sensor_adr[imu_sid])

        # Joint order matches mjlab Entity.joint_names (model hinge joints in XML order).
        self.joint_names: list[str] = []
        self._jnt_qpos_adr: list[int] = []
        self._jnt_dof_adr: list[int] = []
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                self.joint_names.append(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j))
                self._jnt_qpos_adr.append(int(self.model.jnt_qposadr[j]))
                self._jnt_dof_adr.append(int(self.model.jnt_dofadr[j]))
        self._jnt_qpos_adr_arr = np.array(self._jnt_qpos_adr, dtype=np.int32)
        self._jnt_dof_adr_arr = np.array(self._jnt_dof_adr, dtype=np.int32)

        # Actuator order -> joint index mapping and per-actuator DC motor parameters from go2_entity_cfg.
        robot_cfg = go2_entity_cfg()
        act_params: dict[str, tuple[float, float, float, float, float]] = {}
        import re

        for act_cfg in robot_cfg.articulation.actuators:
            for jname in self.joint_names:
                if any(re.match(pat, jname) for pat in act_cfg.target_names_expr):
                    act_params[jname] = (
                        float(act_cfg.stiffness),
                        float(act_cfg.damping),
                        float(act_cfg.effort_limit),
                        float(act_cfg.velocity_limit),
                        float(act_cfg.saturation_effort),
                    )

        self._act_jnt_idx = np.zeros(self.model.nu, dtype=np.int32)
        self._kp = np.zeros(self.model.nu, dtype=np.float64)
        self._kd = np.zeros(self.model.nu, dtype=np.float64)
        self._effort_lim = np.zeros(self.model.nu, dtype=np.float64)
        self._vel_lim = np.zeros(self.model.nu, dtype=np.float64)
        self._sat_effort = np.zeros(self.model.nu, dtype=np.float64)
        for i in range(self.model.nu):
            j_id = int(self.model.actuator_trnid[i, 0])
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j_id)
            self._act_jnt_idx[i] = self.joint_names.index(jname)
            self._kp[i], self._kd[i], self._effort_lim[i], self._vel_lim[i], self._sat_effort[i] = act_params[jname]

        # Default joint pose & standing z from keyframe 0 (Entity.init_state).
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.default_joint_pos = self.data.qpos[self._jnt_qpos_adr_arr].copy()
        self._stand_z = float(self.data.qpos[2])

        # Load ONNX policy.
        self._session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self._obs_input_name = self._session.get_inputs()[0].name
        self._act_output_name = self._session.get_outputs()[0].name

        # Episode state.
        self.hold_time = 0.5
        self.target_world = np.array([3.6, 2.0, -0.15], dtype=np.float64)
        self.target_yaw = 0.0
        self.last_action = np.zeros(len(self.joint_names), dtype=np.float64)
        self.step_count = 0
        self.had_failure_contact = False
        self.spawn_pos = np.zeros(3, dtype=np.float64)

    def reset(
        self,
        base_xy_offset: tuple[float, float] = (0.20, 0.0),
        yaw: float = 0.0,
        hold_time: float = 0.5,
        target_world: tuple[float, float, float] = (3.6, 2.0, -0.15),
        target_yaw: float = 0.0,
        origin: tuple[float, float, float] = (2.5, 2.0, 0.0),
    ) -> np.ndarray:
        """Reset Go2 to origin + base_xy_offset (default origin=(2.5, 2.0, 0) is 0.5 m before near edge)."""
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.time = 0.0
        self.data.qpos[0] = origin[0] + base_xy_offset[0]
        self.data.qpos[1] = origin[1] + base_xy_offset[1]
        self.data.qpos[2] = origin[2] + self._stand_z
        self.data.qpos[3] = math.cos(yaw / 2.0)
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = 0.0
        self.data.qpos[6] = math.sin(yaw / 2.0)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.hold_time = float(hold_time)
        self.target_world = np.asarray(target_world, dtype=np.float64).copy()
        self.target_yaw = float(target_yaw)
        self.last_action = np.zeros(len(self.joint_names), dtype=np.float64)
        self.step_count = 0
        self.had_failure_contact = False
        self.spawn_pos = self.data.qpos[:3].copy()
        return self.observation()

    def _height_grid(self) -> np.ndarray:
        pos = self.data.site_xpos[self._scan_site_id]
        mat = self.data.site_xmat[self._scan_site_id].reshape(3, 3)
        yaw = _yaw_from_xmat(mat)
        c, s = math.cos(yaw), math.sin(yaw)

        geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        geomid = np.zeros(1, dtype=np.int32)
        out = np.empty(self._num_rays, dtype=np.float32)
        pnt = np.empty(3, dtype=np.float64)
        pnt[2] = pos[2]
        for i in range(self._num_rays):
            gx, gy = self._grid_x[i], self._grid_y[i]
            pnt[0] = pos[0] + c * gx - s * gy
            pnt[1] = pos[1] + s * gx + c * gy
            dist = mujoco.mj_ray(self.model, self.data, pnt, vec, geomgroup, 1, -1, geomid)
            if dist < 0.0:
                pnt[0] += 1e-6
                dist = mujoco.mj_ray(self.model, self.data, pnt, vec, geomgroup, 1, -1, geomid)
            if dist < 0.0 or dist > self.max_distance:
                out[i] = 1.0  # miss_value / max_distance
            else:
                out[i] = float(dist / self.max_distance)
        return out

    def observation(self) -> np.ndarray:
        """Build the 596-float actor observation vector in exact Task 4 order."""
        base_ang_vel = self.data.sensordata[self._imu_ang_vel_adr : self._imu_ang_vel_adr + 3]
        R = self.data.xmat[self._base_id].reshape(3, 3)
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        ep_time = np.float32(self.step_count) * np.float32(self.step_dt)
        go = 1.0 if ep_time >= np.float32(self.hold_time) else 0.0
        yaw = _yaw_from_xmat(R)
        dxy = self.target_world[:2] - self.data.qpos[:2]
        c, s = math.cos(yaw), math.sin(yaw)
        x_b = c * dxy[0] + s * dxy[1]
        y_b = -s * dxy[0] + c * dxy[1]
        yaw_b = _wrap_to_pi(self.target_yaw - yaw)
        jump_cmd = np.array([go, x_b, y_b, yaw_b], dtype=np.float64)

        q_rel = self.data.qpos[self._jnt_qpos_adr_arr] - self.default_joint_pos
        qd = self.data.qvel[self._jnt_dof_adr_arr]
        hgrid = self._height_grid()
        unc = np.zeros(self._num_rays, dtype=np.float32)

        return np.concatenate(
            [
                base_ang_vel.astype(np.float32),
                proj_grav.astype(np.float32),
                jump_cmd.astype(np.float32),
                q_rel.astype(np.float32),
                qd.astype(np.float32),
                self.last_action.astype(np.float32),
                hgrid,
                unc,
            ]
        )

    def _check_contacts(self) -> None:
        geom_body = self.model.geom_bodyid
        for i in range(self.data.ncon):
            g1 = int(self.data.contact.geom1[i])
            g2 = int(self.data.contact.geom2[i])
            if (g1 in self._failure_geom_ids and geom_body[g2] == self._terrain_body_id) or (
                g2 in self._failure_geom_ids and geom_body[g1] == self._terrain_body_id
            ):
                self.had_failure_contact = True

    def feet_in_contact(self) -> np.ndarray:
        """Boolean (4,) array [FL, FR, RL, RR] of foot geoms touching the terrain."""
        down = np.zeros(4, dtype=bool)
        geom_body = self.model.geom_bodyid
        foot_to_idx = {gid: idx for idx, gid in enumerate(self._foot_geom_ids)}
        for i in range(self.data.ncon):
            g1 = int(self.data.contact.geom1[i])
            g2 = int(self.data.contact.geom2[i])
            if g1 in foot_to_idx and geom_body[g2] == self._terrain_body_id:
                down[foot_to_idx[g1]] = True
            elif g2 in foot_to_idx and geom_body[g1] == self._terrain_body_id:
                down[foot_to_idx[g2]] = True
        return down

    def foot_positions(self) -> np.ndarray:
        """(4, 3) world positions of foot sites [FL, FR, RL, RR]."""
        return self.data.site_xpos[self._foot_site_ids].copy()

    def upright(self) -> float:
        """Body z-axis dot world z."""
        return float(self.data.xmat[self._base_id].reshape(3, 3)[2, 2])

    def step(self) -> np.ndarray:
        """Run one control step (policy inference + `decimation` physics substeps)."""
        obs = self.observation()
        raw_act = self._session.run([self._act_output_name], {self._obs_input_name: obs[None, :]})[0][0]
        act = raw_act.astype(np.float64)
        if self.clip_actions is not None:
            act = np.clip(act, -self.clip_actions, self.clip_actions)
        self.last_action = act.copy()
        q_target_jnt = self.default_joint_pos + self.action_scale * act
        q_target_act = q_target_jnt[self._act_jnt_idx]

        for _ in range(self.decimation):
            q = self.data.qpos[self._jnt_qpos_adr_arr][self._act_jnt_idx]
            qd = self.data.qvel[self._jnt_dof_adr_arr][self._act_jnt_idx]
            self.data.ctrl[:] = dc_motor_torque(
                q, qd, q_target_act, self._kp, self._kd, self._effort_lim, self._vel_lim, self._sat_effort
            )
            mujoco.mj_step(self.model, self.data)
            self._check_contacts()

        # Refresh kinematics & velocity sensors (imu_ang_vel) at the post-step state, matching mjlab.
        mujoco.mj_forward(self.model, self.data)
        self.step_count += 1
        return act
