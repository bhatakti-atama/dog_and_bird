"""CPU MuJoCo evaluation & video renderer for DogBird-GO2-Walk (Plan 3, Task 1).

Tests the exported ONNX walking policy on the same 10-trial waypoint-and-hold benchmark
used for the PIE baseline (`offshelf/pie_walk_test.py`):
  - Walk 1.5 m to (1.5, goal_y in [-0.25, 0.25], goal_yaw in [-0.15, 0.15])
  - Pass criteria: final pos error <= 0.10 m AND 2.0 s hold-still mean speed < 0.05 m/s
    on >= 9/10 trials.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import time
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from dogbird_training.robot import go2_entity_cfg
from dogbird_training.sim2sim import dc_motor_torque
from dogbird_training.tasks.walk import walk_env_cfg


def _wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_from_xmat(mat: np.ndarray) -> float:
    return float(math.atan2(mat[1, 0], mat[0, 0]))


class CpuWalkRunner:
    """Runs an exported DogBird-GO2-Walk ONNX policy in CPU MuJoCo with exact DC-motor physics."""

    def __init__(self, onnx_path: Path | str):
        self.onnx_path = Path(onnx_path)
        env_cfg = walk_env_cfg(play=True)
        self.decimation: int = env_cfg.decimation
        self.physics_dt: float = env_cfg.sim.mujoco.timestep
        self.step_dt: float = self.physics_dt * self.decimation
        self.action_scale: float = float(env_cfg.actions["joint_pos"].scale)
        self.phase_period: float = 0.6

        from mjlab.entity.entity import Entity

        entity = Entity(go2_entity_cfg())
        spec = entity.spec
        spec.meshdir = os.path.join(spec.modelfiledir, spec.meshdir)
        spec.worldbody.add_geom(
            name="ground",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            pos=[0.0, 0.0, 0.0],
            size=[20.0, 20.0, 0.1],
            rgba=[0.45, 0.48, 0.50, 1.0],
        )
        # Visual target marker (non-colliding).
        spec.worldbody.add_site(
            name="goal_marker",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[1.5, 0.0, 0.005],
            size=[0.10, 0.005, 0.0],
            rgba=[0.15, 0.85, 0.30, 0.85],
        )

        self.model = spec.compile()
        env_cfg.sim.mujoco.apply(self.model)
        self.data = mujoco.MjData(self.model)

        self._base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self._goal_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_marker")
        imu_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
        self._imu_ang_vel_adr = int(self.model.sensor_adr[imu_sid])

        self.joint_names: list[str] = []
        jnt_qpos, jnt_dof = [], []
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                self.joint_names.append(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j))
                jnt_qpos.append(int(self.model.jnt_qposadr[j]))
                jnt_dof.append(int(self.model.jnt_dofadr[j]))
        self._jnt_qpos_adr = np.array(jnt_qpos, dtype=np.int32)
        self._jnt_dof_adr = np.array(jnt_dof, dtype=np.int32)

        robot_cfg = go2_entity_cfg()
        act_params: dict[str, tuple[float, float, float, float, float]] = {}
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

        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.default_joint_pos = self.data.qpos[self._jnt_qpos_adr].copy()
        self._stand_z = float(self.data.qpos[2])

        self._session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self._obs_input = self._session.get_inputs()[0].name
        self._act_output = self._session.get_outputs()[0].name

        self.last_action = np.zeros(len(self.joint_names), dtype=np.float64)
        self.step_count = 0

    def reset(self, goal_xy: tuple[float, float] = (1.5, 0.0)) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.time = 0.0
        self.data.qpos[0:3] = [0.0, 0.0, self._stand_z]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.model.site_pos[self._goal_site_id] = [goal_xy[0], goal_xy[1], 0.005]
        mujoco.mj_forward(self.model, self.data)
        self.last_action = np.zeros(len(self.joint_names), dtype=np.float64)
        self.step_count = 0

    def observation(self, cmd: tuple[float, float, float]) -> np.ndarray:
        base_ang_vel = self.data.sensordata[self._imu_ang_vel_adr : self._imu_ang_vel_adr + 3]
        R = self.data.xmat[self._base_id].reshape(3, 3)
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        vx, vy, wz = cmd
        # Unitree mdp.phase: zeroed when command norm is tiny (standing), else [sin, cos](2*pi*t/period).
        if math.hypot(vx, vy) < 0.05 and abs(wz) < 0.05:
            phase = np.array([0.0, 0.0], dtype=np.float64)
        else:
            ang = 2.0 * math.pi * ((self.step_count * self.step_dt) % self.phase_period) / self.phase_period
            phase = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)

        q_rel = self.data.qpos[self._jnt_qpos_adr] - self.default_joint_pos
        qd = self.data.qvel[self._jnt_dof_adr]
        return np.concatenate(
            [
                base_ang_vel.astype(np.float32),
                proj_grav.astype(np.float32),
                np.array([vx, vy, wz], dtype=np.float32),
                phase.astype(np.float32),
                q_rel.astype(np.float32),
                qd.astype(np.float32),
                self.last_action.astype(np.float32),
            ]
        )

    def step(self, cmd: tuple[float, float, float]) -> None:
        obs = self.observation(cmd)
        act = self._session.run([self._act_output], {self._obs_input: obs[None, :]})[0][0].astype(np.float64)
        self.last_action = act.copy()
        q_target_act = (self.default_joint_pos + self.action_scale * act)[self._act_jnt_idx]
        for _ in range(self.decimation):
            q = self.data.qpos[self._jnt_qpos_adr][self._act_jnt_idx]
            qd = self.data.qvel[self._jnt_dof_adr][self._act_jnt_idx]
            self.data.ctrl[:] = dc_motor_torque(
                q, qd, q_target_act, self._kp, self._kd, self._effort_lim, self._vel_lim, self._sat_effort
            )
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.step_count += 1


def run_trial(
    runner: CpuWalkRunner,
    goal_x: float,
    goal_y: float,
    goal_yaw: float,
    renderer: mujoco.Renderer | None = None,
    frames: list[np.ndarray] | None = None,
) -> dict:
    runner.reset((goal_x, goal_y))
    arrived = False
    arrive_time = None
    hold_speeds: list[float] = []
    step_ms: list[float] = []

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.75, 0.0, 0.25]
    cam.distance = 2.8
    cam.azimuth = 115.0
    cam.elevation = -22.0

    for step_idx in range(500):
        x, y = float(runner.data.qpos[0]), float(runner.data.qpos[1])
        R = runner.data.xmat[runner._base_id].reshape(3, 3)
        yaw = _yaw_from_xmat(R)
        dx_w, dy_w = goal_x - x, goal_y - y
        dist = math.hypot(dx_w, dy_w)
        yaw_err = _wrap_to_pi(goal_yaw - yaw)

        if not arrived:
            if dist <= 0.05 and abs(yaw_err) <= 0.08:
                arrived = True
                arrive_time = float(runner.data.time)
                cmd = (0.0, 0.0, 0.0)
            else:
                # Omnidirectional body-frame proportional velocity controller.
                c, s = math.cos(yaw), math.sin(yaw)
                dx_b = c * dx_w + s * dy_w
                dy_b = -s * dx_w + c * dy_w
                vx = float(np.clip(1.2 * dx_b, -0.5, 0.8))
                vy = float(np.clip(1.2 * dy_b, -0.4, 0.4))
                wz = float(np.clip(1.5 * yaw_err, -0.8, 0.8))
                cmd = (vx, vy, wz)
        else:
            cmd = (0.0, 0.0, 0.0)
            hold_speeds.append(math.hypot(float(runner.data.qvel[0]), float(runner.data.qvel[1])))
            if float(runner.data.time) - arrive_time >= 2.0:
                break

        t0 = time.perf_counter()
        runner.step(cmd)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        if renderer is not None and frames is not None and step_idx % 2 == 0:
            cam.lookat[:] = [0.5 * (x + goal_x), 0.5 * (y + goal_y), 0.22]
            renderer.update_scene(runner.data, camera=cam)
            frames.append(renderer.render().copy())

    x, y = float(runner.data.qpos[0]), float(runner.data.qpos[1])
    yaw = _yaw_from_xmat(runner.data.xmat[runner._base_id].reshape(3, 3))
    pos_err = math.hypot(goal_x - x, goal_y - y)
    yaw_err = abs(_wrap_to_pi(goal_yaw - yaw))
    mean_hold = float(np.mean(hold_speeds)) if hold_speeds else float("nan")
    passed = arrived and (pos_err <= 0.10) and (mean_hold < 0.05)
    return {
        "arrived": arrived,
        "pos_err": pos_err,
        "yaw_err": yaw_err,
        "mean_hold": mean_hold,
        "passed": passed,
        "p50_ms": float(np.percentile(step_ms, 50)),
        "p95_ms": float(np.percentile(step_ms, 95)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--render-dir", type=Path, default=None)
    args = ap.parse_args()

    runner = CpuWalkRunner(args.onnx)
    rng = np.random.default_rng(42)
    results = []
    for i in range(args.trials):
        gy = float(rng.uniform(-0.25, 0.25))
        gyaw = float(rng.uniform(-0.15, 0.15))
        res = run_trial(runner, 1.5, gy, gyaw)
        results.append(res)

    n_pass = sum(r["passed"] for r in results)
    mean_err = float(np.mean([r["pos_err"] for r in results]))
    mean_hold = float(np.mean([r["mean_hold"] for r in results if not math.isnan(r["mean_hold"])]))
    p50 = float(np.mean([r["p50_ms"] for r in results]))
    p95 = float(np.mean([r["p95_ms"] for r in results]))
    print(f"DogBird-GO2-Walk CPU eval ({args.trials} trials):")
    print(f"  Passed (<=0.10 m & hold <0.05 m/s): {n_pass}/{args.trials}")
    print(f"  Mean final pos error: {mean_err:.4f} m")
    print(f"  Mean hold-still speed: {mean_hold:.4f} m/s")
    print(f"  Control step wall time: p50={p50:.2f} ms, p95={p95:.2f} ms (budget 20.0 ms)")

    if args.render_dir is not None and n_pass >= 9:
        args.render_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MUJOCO_GL", "egl")
        renderer = mujoco.Renderer(runner.model, height=360, width=640)
        frames: list[np.ndarray] = []
        demo = run_trial(runner, 1.5, 0.20, 0.10, renderer=renderer, frames=frames)
        renderer.close()
        mp4_path = args.render_dir / "walk_v1_waypoint.mp4"
        gif_path = args.render_dir / "walk_v1_waypoint.gif"
        import imageio.v2 as imageio

        imageio.mimsave(str(mp4_path), frames, fps=25, macro_block_size=1)
        imageio.mimsave(str(gif_path), frames[::2], fps=12, loop=0)
        print(f"Rendered demo (pos_err={demo['pos_err']:.3f} m, hold={demo['mean_hold']:.3f} m/s):")
        print(f"  {mp4_path} ({mp4_path.stat().st_size / 1024:.0f} KB)")
        print(f"  {gif_path} ({gif_path.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
