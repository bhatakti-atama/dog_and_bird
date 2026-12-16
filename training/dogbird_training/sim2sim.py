"""CPU MuJoCo ONNX policy runner for Plan 2's stand-jump policy (and reference for Plan 3 C++).

Reads all control parameters (timestep, decimation, action scale, clip_actions, default joint
positions, observation scales, ray-cast grid, and motor limits) directly from the task config
so CPU evaluation matches MuJoCo Warp training.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Callable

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


GO2_BODY_WEIGHT_N = 15.0 * 9.81  # 147.15 N (Unitree Go2 EDU ~15 kg with battery)


@dataclass
class SafetyTelemetry:
    """Peak Go2 hardware-safety telemetry recorded across an episode."""

    peak_foot_grf_n: float = 0.0
    peak_foot_grf_bw: float = 0.0
    peak_torque_pct: float = 0.0
    peak_vel_pct: float = 0.0
    peak_power_w: float = 0.0
    total_energy_j: float = 0.0


@dataclass(frozen=True)
class Sim2RealPerturbCfg:
    """Sim-to-real hardware perturbation config (Plan 12; no payload randomization)."""

    actuator_delay_steps: int = 0  # 50 Hz control ticks (1 = 20 ms, 2 = 40 ms)
    torque_scale: float = 1.0  # motor torque gain multiplier [0.90, 1.10]
    friction_scale: float = 1.0  # foot sliding friction multiplier [0.35, 1.15]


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


@dataclass
class FrozenMapGrid:
    """2D frozen elevation/variance grid loaded from frozen_map_recorder `.npz`."""

    elevation: np.ndarray  # shape (rows, cols), row 0 = +x max, col 0 = +y max
    variance: np.ndarray  # shape (rows, cols)
    resolution: float
    length_x: float
    length_y: float
    center_x: float
    center_y: float

    @classmethod
    def from_npz(cls, path: Path | str) -> FrozenMapGrid:
        d = np.load(str(path))
        elev = np.asarray(d["elevation"], dtype=np.float32)
        var = np.asarray(d["variance"], dtype=np.float32) if "variance" in d else np.zeros_like(elev)
        return cls(
            elevation=elev,
            variance=var,
            resolution=float(d["resolution"]),
            length_x=float(d["length_x"]),
            length_y=float(d["length_y"]),
            center_x=float(d["center_x"]),
            center_y=float(d["center_y"]),
        )


def lookup_frozen_map_grid(grid: FrozenMapGrid, wx: float, wy: float) -> tuple[bool, float, float]:
    """Exact Python equivalent of C++ PolicyRunner::lookup_frozen_map."""
    rows, cols = grid.elevation.shape
    dx = (grid.center_x + 0.5 * grid.length_x) - wx
    dy = (grid.center_y + 0.5 * grid.length_y) - wy
    r = int(math.floor(dx / grid.resolution))
    c = int(math.floor(dy / grid.resolution))
    if r < 0 or r >= rows or c < 0 or c >= cols:
        return False, 0.0, 0.0
    e = float(grid.elevation[r, c])
    if not math.isfinite(e):
        return False, 0.0, 0.0
    v = float(grid.variance[r, c])
    if not math.isfinite(v):
        v = 0.0
    return True, e, max(0.0, v)


class CpuJumpRunner:
    """Runs an exported stand-jump ONNX policy on a standalone exported gap scene in CPU MuJoCo."""

    def __init__(
        self,
        scene_xml: Path | str,
        onnx_path: Path | str,
        frozen_map_npz: Path | str | None = None,
        map_origin_shift: tuple[float, float] = (0.0, 0.0),
        map_noise_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
        payload_kg: float = 0.0,
        perturb: Sim2RealPerturbCfg | None = None,
    ):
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

        # Copy terrain geoms (boxes and <hfield> assets) from scene_xml into 'terrain' body in spec.
        scene_spec = mujoco.MjSpec.from_file(str(self.scene_xml))
        for hf in scene_spec.hfields:
            hf_kwargs: dict = {"name": hf.name, "size": list(hf.size)}
            if hf.file:
                hf_path = Path(hf.file)
                if not hf_path.is_absolute():
                    hf_path = (self.scene_xml.parent / hf_path).resolve()
                hf_kwargs["file"] = str(hf_path)
            else:
                hf_kwargs["nrow"] = int(hf.nrow)
                hf_kwargs["ncol"] = int(hf.ncol)
                hf_kwargs["userdata"] = list(hf.userdata)
            spec.add_hfield(**hf_kwargs)

        t_body = spec.worldbody.add_body(name="terrain")
        for g in scene_spec.body("terrain").geoms:
            geom_kwargs: dict = {
                "type": g.type,
                "size": list(g.size),
                "pos": list(g.pos),
                "rgba": list(g.rgba),
                "group": 0,
            }
            if g.type == mujoco.mjtGeom.mjGEOM_HFIELD:
                geom_kwargs["hfieldname"] = g.hfieldname
            if len(g.quat) == 4 and any(abs(float(q)) > 0.0 for q in g.quat):
                geom_kwargs["quat"] = list(g.quat)
            t_body.add_geom(**geom_kwargs)

        self.model = spec.compile()
        env_cfg.sim.mujoco.apply(self.model)
        self.data = mujoco.MjData(self.model)

        # Resolve joint, actuator, site, and sensor bindings.
        self._base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self._base_orig_mass = float(self.model.body_mass[self._base_id])
        self._base_orig_inertia = self.model.body_inertia[self._base_id].copy()
        self.payload_kg: float = 0.0
        if payload_kg > 0.0:
            self.set_payload_kg(payload_kg)
        self._terrain_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
        self._scan_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "scan_center")
        self._foot_site_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, s) for s in ("FL", "FR", "RL", "RR")
        ]
        self._foot_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{s}_foot_collision")
            for s in ("FL", "FR", "RL", "RR")
        ]
        self._foot_geom_to_idx = {gid: idx for idx, gid in enumerate(self._foot_geom_ids) if gid >= 0}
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

        # Load ONNX policy (auto-detect stateful GRU h_in/h_out tensors).
        self._session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        in_meta = self._session.get_inputs()
        out_meta = self._session.get_outputs()
        self._obs_input_name = in_meta[0].name
        self._act_output_name = out_meta[0].name
        self._h_input_name: str | None = None
        self._h_output_name: str | None = None
        self._h_shape: tuple[int, ...] = ()
        for inp in in_meta[1:]:
            if inp.name == "h_in" or "hidden" in inp.name.lower():
                self._h_input_name = inp.name
                self._h_shape = tuple(int(d) if isinstance(d, int) and d > 0 else 1 for d in inp.shape)
                break
        for out in out_meta[1:]:
            if out.name == "h_out" or "hidden" in out.name.lower():
                self._h_output_name = out.name
                break
        self.is_recurrent: bool = self._h_input_name is not None and self._h_output_name is not None
        self._h_state: np.ndarray | None = (
            np.zeros(self._h_shape, dtype=np.float32) if self.is_recurrent else None
        )

        # Episode state.
        self.hold_time = 0.5
        self.target_world = np.array([3.6, 2.0, -0.15], dtype=np.float64)
        self.target_yaw = 0.0
        self.last_action = np.zeros(len(self.joint_names), dtype=np.float64)
        self.last_executed_action = np.zeros(len(self.joint_names), dtype=np.float64)
        self._orig_geom_friction = self.model.geom_friction.copy()
        self.perturb = Sim2RealPerturbCfg()
        self._action_delay_buf: deque[np.ndarray] = deque()
        self.set_perturb(perturb if perturb is not None else Sim2RealPerturbCfg())
        self.step_count = 0
        self.had_failure_contact = False
        self.safety_telemetry = SafetyTelemetry()
        self.spawn_pos = np.zeros(3, dtype=np.float64)
        self._frozen_map: FrozenMapGrid | None = (
            FrozenMapGrid.from_npz(frozen_map_npz) if frozen_map_npz is not None else None
        )
        self._map_origin_shift = (float(map_origin_shift[0]), float(map_origin_shift[1]))
        self._map_noise_fn = map_noise_fn

    def set_perturb(self, perturb: Sim2RealPerturbCfg) -> None:
        """Apply sim-to-real actuator delay, torque scale, and foot friction scale."""
        if perturb.actuator_delay_steps < 0:
            raise ValueError(f"actuator_delay_steps must be >= 0, got {perturb.actuator_delay_steps}")
        if perturb.torque_scale <= 0.0:
            raise ValueError(f"torque_scale must be > 0, got {perturb.torque_scale}")
        if perturb.friction_scale <= 0.0:
            raise ValueError(f"friction_scale must be > 0, got {perturb.friction_scale}")
        self.perturb = perturb
        for gid in self._foot_geom_ids:
            if gid >= 0:
                self.model.geom_friction[gid, 0] = self._orig_geom_friction[gid, 0] * float(perturb.friction_scale)
        self._action_delay_buf = deque(
            np.zeros(len(self.joint_names), dtype=np.float64) for _ in range(perturb.actuator_delay_steps)
        )
        self.last_executed_action = np.zeros(len(self.joint_names), dtype=np.float64)

    def set_frozen_map_npz(self, path: Path | str | None, origin_shift: tuple[float, float] = (0.0, 0.0)) -> None:
        self._frozen_map = FrozenMapGrid.from_npz(path) if path is not None else None
        self._map_origin_shift = (float(origin_shift[0]), float(origin_shift[1]))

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
        self.last_executed_action = np.zeros(len(self.joint_names), dtype=np.float64)
        self._action_delay_buf = deque(
            np.zeros(len(self.joint_names), dtype=np.float64) for _ in range(self.perturb.actuator_delay_steps)
        )
        self.step_count = 0
        self.had_failure_contact = False
        self.safety_telemetry = SafetyTelemetry()
        if self.is_recurrent:
            self._h_state = np.zeros(self._h_shape, dtype=np.float32)
        self.spawn_pos = self.data.qpos[:3].copy()
        return self.observation()

    def _height_grid_and_uncertainty(self) -> tuple[np.ndarray, np.ndarray]:
        pos = self.data.site_xpos[self._scan_site_id]
        mat = self.data.site_xmat[self._scan_site_id].reshape(3, 3)
        yaw = _yaw_from_xmat(mat)
        c, s = math.cos(yaw), math.sin(yaw)

        out = np.empty(self._num_rays, dtype=np.float32)
        unc = np.zeros(self._num_rays, dtype=np.float32)

        if self._frozen_map is not None:
            sx_off, sy_off = self._map_origin_shift
            sz = float(pos[2])
            for i in range(self._num_rays):
                gx, gy = self._grid_x[i], self._grid_y[i]
                wx = pos[0] + c * gx - s * gy + sx_off
                wy = pos[1] + s * gx + c * gy + sy_off
                ok, elev, var = lookup_frozen_map_grid(self._frozen_map, wx, wy)
                if ok:
                    dist = sz - elev
                    if dist < 0.0:
                        out[i] = 0.0
                    elif dist > self.max_distance:
                        out[i] = 1.0
                    else:
                        out[i] = float(dist / self.max_distance)
                    unc[i] = float(min(1.0, max(0.0, math.sqrt(max(0.0, var)))))
                else:
                    out[i] = 1.0
                    unc[i] = 1.0
            return out, unc

        geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        geomid = np.zeros(1, dtype=np.int32)
        pnt = np.empty(3, dtype=np.float64)
        pnt[2] = pos[2]
        world_x = np.empty(self._num_rays, dtype=np.float64)
        world_y = np.empty(self._num_rays, dtype=np.float64)
        for i in range(self._num_rays):
            gx, gy = self._grid_x[i], self._grid_y[i]
            wx = pos[0] + c * gx - s * gy
            wy = pos[1] + s * gx + c * gy
            world_x[i] = wx
            world_y[i] = wy
            pnt[0] = wx
            pnt[1] = wy
            dist = mujoco.mj_ray(self.model, self.data, pnt, vec, geomgroup, 1, -1, geomid)
            if dist < 0.0:
                pnt[0] += 1e-6
                dist = mujoco.mj_ray(self.model, self.data, pnt, vec, geomgroup, 1, -1, geomid)
            if dist < 0.0 or dist > self.max_distance:
                out[i] = 1.0  # miss_value / max_distance
            else:
                out[i] = float(dist / self.max_distance)
        if self._map_noise_fn is not None:
            out, unc = self._map_noise_fn(out, world_x, world_y)
        return out, unc

    def _height_grid(self) -> np.ndarray:
        return self._height_grid_and_uncertainty()[0]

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
        hgrid, unc = self._height_grid_and_uncertainty()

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

    def foot_grf_n(self) -> np.ndarray:
        """(4,) per-foot ground-reaction force magnitude in Newtons [FL, FR, RL, RR]."""
        grf = np.zeros(4, dtype=np.float64)
        geom_body = self.model.geom_bodyid
        cforce = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            g1 = int(self.data.contact.geom1[i])
            g2 = int(self.data.contact.geom2[i])
            foot_idx = -1
            if g1 in self._foot_geom_to_idx and geom_body[g2] == self._terrain_body_id:
                foot_idx = self._foot_geom_to_idx[g1]
            elif g2 in self._foot_geom_to_idx and geom_body[g1] == self._terrain_body_id:
                foot_idx = self._foot_geom_to_idx[g2]
            if foot_idx >= 0:
                mujoco.mj_contactForce(self.model, self.data, i, cforce)
                grf[foot_idx] += float(math.sqrt(cforce[0] ** 2 + cforce[1] ** 2 + cforce[2] ** 2))
        return grf

    def _update_safety_telemetry(self, tau: np.ndarray, qd: np.ndarray) -> None:
        torque_pct = float(np.max(np.abs(tau) / self._effort_lim) * 100.0)
        vel_pct = float(np.max(np.abs(qd) / self._vel_lim) * 100.0)
        power_w = float(np.sum(np.abs(tau * qd)))
        peak_foot = float(np.max(self.foot_grf_n()))
        tel = self.safety_telemetry
        if peak_foot > tel.peak_foot_grf_n:
            tel.peak_foot_grf_n = peak_foot
            tel.peak_foot_grf_bw = peak_foot / GO2_BODY_WEIGHT_N
        if torque_pct > tel.peak_torque_pct:
            tel.peak_torque_pct = torque_pct
        if vel_pct > tel.peak_vel_pct:
            tel.peak_vel_pct = vel_pct
        if power_w > tel.peak_power_w:
            tel.peak_power_w = power_w
        tel.total_energy_j += power_w * self.physics_dt

    def set_payload_kg(self, payload_kg: float) -> None:
        """Add payload mass (kg) to Go2 base_link and scale inertia proportionally."""
        self.payload_kg = max(0.0, float(payload_kg))
        new_mass = self._base_orig_mass + self.payload_kg
        scale = new_mass / max(self._base_orig_mass, 1e-6)
        self.model.body_mass[self._base_id] = new_mass
        self.model.body_inertia[self._base_id] = self._base_orig_inertia * scale
        mujoco.mj_setConst(self.model, self.data)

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
        if self.is_recurrent:
            assert self._h_input_name is not None and self._h_output_name is not None
            assert self._h_state is not None
            raw_act, h_next = self._session.run(
                [self._act_output_name, self._h_output_name],
                {self._obs_input_name: obs[None, :], self._h_input_name: self._h_state},
            )
            self._h_state = np.asarray(h_next, dtype=np.float32)
            raw_act = raw_act[0]
        else:
            raw_act = self._session.run([self._act_output_name], {self._obs_input_name: obs[None, :]})[0][0]
        act = raw_act.astype(np.float64)
        if self.clip_actions is not None:
            act = np.clip(act, -self.clip_actions, self.clip_actions)
        self.last_action = act.copy()
        if self.perturb.actuator_delay_steps > 0:
            self._action_delay_buf.append(act.copy())
            act_exec = self._action_delay_buf.popleft()
        else:
            act_exec = act
        self.last_executed_action = act_exec.copy()
        q_target_jnt = self.default_joint_pos + self.action_scale * act_exec
        q_target_act = q_target_jnt[self._act_jnt_idx]

        for _ in range(self.decimation):
            q = self.data.qpos[self._jnt_qpos_adr_arr][self._act_jnt_idx]
            qd = self.data.qvel[self._jnt_dof_adr_arr][self._act_jnt_idx]
            tau = dc_motor_torque(
                q, qd, q_target_act, self._kp, self._kd, self._effort_lim, self._vel_lim, self._sat_effort
            )
            if self.perturb.torque_scale != 1.0:
                tau = np.clip(tau * self.perturb.torque_scale, -self._effort_lim, self._effort_lim)
            self.data.ctrl[:] = tau
            mujoco.mj_step(self.model, self.data)
            self._check_contacts()
            self._update_safety_telemetry(tau, qd)

        # Refresh kinematics & velocity sensors (imu_ang_vel) at the post-step state, matching mjlab.
        mujoco.mj_forward(self.model, self.data)
        self.step_count += 1
        return act
