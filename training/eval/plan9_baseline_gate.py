#!/usr/bin/env python3
"""Plan 9 Task 1: Baseline gate testing existing policies on new Stage 7 regimes.

Tests existing production policies before training any new Plan 9 policies (per 14-delivery-stages.md):
  1. walk_rough_v2 on 2.0 m/s dynamic rough running and 0.30 m narrow-beam crossing
  2. rough_v4 on 0.90 m gap + -0.25 m drop + +0.14 m far-side occluder hurdle
  3. stepup_v2 on +0.35 m rough step-up ledge (0.20 m gap)
  4. walk_rough_v2 on autonomous fall recovery from side-roll / inverted tumble
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from dogbird_training.jump_rules import (
    STABLE_TIME_S,
    STILL_SPEED_MAX,
    TARGET_TOLERANCE_M,
    UPRIGHT_MIN,
    format_reasons,
)
from dogbird_training.map_synthesis import load_map_synthesis_cfg, make_cpu_map_noise_fn
from dogbird_training.robot import go2_entity_cfg
from dogbird_training.scene_export import export_runup_gap_scene
from dogbird_training.sim2sim import CpuJumpRunner, dc_motor_torque
from dogbird_training.tasks.walk import walk_env_cfg
from dogbird_training.terrains import FallRecoveryTerrainCfg, NarrowBeamTerrainCfg


def _build_walk_runtime(terrain_cfg, seed: int, onnx_path: Path):
    from mjlab.entity.entity import Entity

    env_cfg = walk_env_cfg(play=True)
    decimation = env_cfg.decimation
    step_dt = env_cfg.sim.mujoco.timestep * decimation
    action_scale = float(env_cfg.actions["joint_pos"].scale)

    robot_cfg = go2_entity_cfg()
    entity = Entity(robot_cfg)
    spec = entity.spec
    spec.meshdir = os.path.join(spec.modelfiledir, spec.meshdir)
    spec.worldbody.add_body(name="terrain")
    terrain_cfg.function(0.0, spec, np.random.default_rng(seed))

    model = spec.compile()
    env_cfg.sim.mujoco.apply(model)
    assert model.nu == 12, f"Expected 12 Go2 actuators, got {model.nu}"
    data = mujoco.MjData(model)

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    imu_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
    imu_adr = int(model.sensor_adr[imu_sid])

    jnt_names, jnt_qpos, jnt_dof = [], [], []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            jnt_names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j))
            jnt_qpos.append(int(model.jnt_qposadr[j]))
            jnt_dof.append(int(model.jnt_dofadr[j]))
    jnt_qpos_arr = np.array(jnt_qpos, dtype=np.int32)
    jnt_dof_arr = np.array(jnt_dof, dtype=np.int32)

    def _match(mapping, name):
        for pat, val in mapping.items():
            if re.fullmatch(pat, name):
                return float(val)
        raise KeyError(name)

    default_q = np.array([_match(robot_cfg.init_state.joint_pos, n) for n in jnt_names], dtype=np.float64)
    kp, kd, eff, vel_lim, sat, act_jnt = [], [], [], [], [], []
    for i in range(model.nu):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[i, 0]))
        act_jnt.append(jnt_names.index(jname))
        for acfg in robot_cfg.articulation.actuators:
            if any(re.fullmatch(p, jname) for p in acfg.target_names_expr):
                kp.append(float(acfg.stiffness))
                kd.append(float(acfg.damping))
                eff.append(float(acfg.effort_limit))
                vel_lim.append(float(acfg.velocity_limit))
                sat.append(float(acfg.saturation_effort))
                break

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return {
        "model": model,
        "data": data,
        "decimation": decimation,
        "step_dt": step_dt,
        "action_scale": action_scale,
        "base_id": base_id,
        "imu_adr": imu_adr,
        "jnt_qpos": jnt_qpos_arr,
        "jnt_dof": jnt_dof_arr,
        "default_q": default_q,
        "kp": np.array(kp),
        "kd": np.array(kd),
        "eff": np.array(eff),
        "vel_lim": np.array(vel_lim),
        "sat": np.array(sat),
        "act_jnt": np.array(act_jnt, dtype=np.int32),
        "sess": sess,
        "in_name": sess.get_inputs()[0].name,
        "out_name": sess.get_outputs()[0].name,
    }


def _step_walk(rt: dict, vx_cmd: float, vy_cmd: float, wz_cmd: float, step_idx: int, last_act: np.ndarray) -> tuple[np.ndarray, float]:
    model, data = rt["model"], rt["data"]
    R = data.xmat[rt["base_id"]].reshape(3, 3)
    ang_vel_b = data.sensordata[rt["imu_adr"] : rt["imu_adr"] + 3]
    proj_g = R.T @ np.array([0.0, 0.0, -1.0])
    if math.hypot(vx_cmd, vy_cmd) < 0.05 and abs(wz_cmd) < 0.05:
        phase_vec = np.array([0.0, 0.0], dtype=np.float64)
    else:
        ang = 2.0 * math.pi * ((step_idx * rt["step_dt"]) % 0.6) / 0.6
        phase_vec = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
    q_rel = data.qpos[rt["jnt_qpos"]] - rt["default_q"]
    qd = data.qvel[rt["jnt_dof"]]
    obs = np.concatenate([ang_vel_b, proj_g, np.array([vx_cmd, vy_cmd, wz_cmd]), phase_vec, q_rel, qd, last_act]).astype(np.float32)
    raw_act = rt["sess"].run([rt["out_name"]], {rt["in_name"]: obs[None, :]})[0][0].astype(np.float64)
    q_tgt = (rt["default_q"] + rt["action_scale"] * raw_act)[rt["act_jnt"]]
    peak_p = 0.0
    for _ in range(rt["decimation"]):
        q = data.qpos[rt["jnt_qpos"]][rt["act_jnt"]]
        qd_a = data.qvel[rt["jnt_dof"]][rt["act_jnt"]]
        tau = dc_motor_torque(q, qd_a, q_tgt, rt["kp"], rt["kd"], rt["eff"], rt["vel_lim"], rt["sat"])
        data.ctrl[:] = tau
        peak_p = max(peak_p, float(np.sum(np.abs(tau * qd_a))))
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return raw_act, peak_p


def eval_narrow_beam(walk_onnx: Path, trials: int = 10) -> dict:
    cfg = NarrowBeamTerrainCfg(
        beam_length_range=(2.5, 2.5),
        beam_width_range=(0.30, 0.30),
        beam_roughness_range=(0.02, 0.02),
    )
    rt = _build_walk_runtime(cfg, seed=11, onnx_path=walk_onnx)
    rng = np.random.default_rng(11)
    successes = 0
    max_power = 0.0
    for _ in range(trials):
        mujoco.mj_resetData(rt["model"], rt["data"])
        rt["data"].qpos[0:3] = [1.5, 2.0 + float(rng.uniform(-0.04, 0.04)), 0.34]
        rt["data"].qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        rt["data"].qpos[rt["jnt_qpos"]] = rt["default_q"]
        mujoco.mj_forward(rt["model"], rt["data"])
        last_act = np.zeros(12)
        crossed = False
        for step in range(int(10.0 / rt["step_dt"])):
            pos = rt["data"].qpos[:3]
            if pos[2] < -0.30:
                break
            if pos[0] >= 5.30:
                crossed = True
                break
            R = rt["data"].xmat[rt["base_id"]].reshape(3, 3)
            yaw = math.atan2(R[1, 0], R[0, 0])
            ey = 2.0 - pos[1]
            vy_cmd = float(np.clip(1.5 * ey, -0.3, 0.3))
            wz_cmd = float(np.clip(-1.5 * yaw, -0.5, 0.5))
            last_act, p = _step_walk(rt, 0.80, vy_cmd, wz_cmd, step, last_act)
            max_power = max(max_power, p)
        if crossed:
            successes += 1
    return {
        "regime": "narrow_beam_0.30m",
        "policy": "walk_rough_v2",
        "trials": trials,
        "successes": successes,
        "success_rate": successes / trials,
        "max_power_w": max_power,
    }


def eval_fast_run(walk_onnx: Path, trials: int = 10) -> dict:
    cfg = FallRecoveryTerrainCfg(roughness_range=(0.03, 0.03))
    rt = _build_walk_runtime(cfg, seed=12, onnx_path=walk_onnx)
    successes = 0
    mean_vxs = []
    max_power = 0.0
    for _ in range(trials):
        mujoco.mj_resetData(rt["model"], rt["data"])
        rt["data"].qpos[0:3] = [1.5, 3.0, 0.34]
        rt["data"].qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        rt["data"].qpos[rt["jnt_qpos"]] = rt["default_q"]
        mujoco.mj_forward(rt["model"], rt["data"])
        last_act = np.zeros(12)
        vxs = []
        fell = False
        for step in range(int(2.5 / rt["step_dt"])):
            last_act, p = _step_walk(rt, 2.0, 0.0, 0.0, step, last_act)
            max_power = max(max_power, p)
            R = rt["data"].xmat[rt["base_id"]].reshape(3, 3)
            if R[2, 2] < 0.5 or rt["data"].qpos[2] < 0.14:
                fell = True
                break
            if step >= 25:
                vxs.append(float(rt["data"].qvel[0]))
        mvx = float(np.mean(vxs)) if vxs else 0.0
        mean_vxs.append(mvx)
        if not fell and mvx >= 1.50:
            successes += 1
    return {
        "regime": "dynamic_run_2.0mps_rough",
        "policy": "walk_rough_v2",
        "trials": trials,
        "successes": successes,
        "success_rate": successes / trials,
        "mean_vx_mps": float(np.mean(mean_vxs)),
        "max_power_w": max_power,
    }


def eval_fall_recovery(walk_onnx: Path, trials: int = 20) -> dict:
    cfg = FallRecoveryTerrainCfg(roughness_range=(0.04, 0.04))
    rt = _build_walk_runtime(cfg, seed=13, onnx_path=walk_onnx)
    rng = np.random.default_rng(13)
    successes = 0
    max_power = 0.0
    for _ in range(trials):
        mujoco.mj_resetData(rt["model"], rt["data"])
        roll = float(rng.choice([math.pi / 2, -math.pi / 2, math.pi])) + float(rng.uniform(-0.25, 0.25))
        pitch = float(rng.uniform(-0.3, 0.3))
        cy, sy = 1.0, 0.0
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        quat = [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]
        rt["data"].qpos[0:3] = [3.0, 3.0, 0.22]
        rt["data"].qpos[3:7] = quat
        rt["data"].qpos[rt["jnt_qpos"]] = rt["default_q"] + rng.uniform(-0.3, 0.3, size=12)
        mujoco.mj_forward(rt["model"], rt["data"])
        last_act = np.zeros(12)
        upright_steps = 0
        recovered = False
        for step in range(int(6.0 / rt["step_dt"])):
            last_act, p = _step_walk(rt, 0.0, 0.0, 0.0, step, last_act)
            max_power = max(max_power, p)
            R = rt["data"].xmat[rt["base_id"]].reshape(3, 3)
            proj_gz = -(R[2, 2])
            if proj_gz < -0.92 and rt["data"].qpos[2] > 0.28:
                upright_steps += 1
                if upright_steps >= int(0.5 / rt["step_dt"]):
                    recovered = True
                    break
            else:
                upright_steps = 0
        if recovered:
            successes += 1
    return {
        "regime": "fall_recovery_rough_0.04m",
        "policy": "walk_rough_v2",
        "trials": trials,
        "successes": successes,
        "success_rate": successes / trials,
        "max_power_w": max_power,
    }


def eval_jump_regime(
    name: str,
    policy_label: str,
    onnx_path: Path,
    gap_width: float,
    delta_z: float,
    hurdle_h: float,
    tmp_dir: Path,
    trials: int = 20,
    seed: int = 21,
) -> dict:
    scene = export_runup_gap_scene(
        gap_width=gap_width,
        delta_z=delta_z,
        roughness=0.02,
        far_hurdle_height=hurdle_h,
        seed=seed,
        path=tmp_dir / f"{name}.xml",
        takeoff_roughness=0.015,
    )
    runway_x = 4.0
    far_edge_x = runway_x + gap_width
    y_mid = 2.0
    origin = (runway_x - 0.5, y_mid, 0.0)
    rng = np.random.default_rng(seed)
    noise_fn = make_cpu_map_noise_fn(load_map_synthesis_cfg(), near_edge_x=runway_x, far_edge_x=far_edge_x, seed=seed)
    runner = CpuJumpRunner(str(scene), str(onnx_path), map_noise_fn=noise_fn)

    successes = 0
    reasons: dict[str, int] = {}
    max_power = 0.0
    for _ in range(trials):
        dx = float(rng.uniform(0.05, 0.15))
        dy = float(rng.uniform(-0.08, 0.08))
        yaw = float(rng.uniform(-0.08, 0.08))
        hold_time = float(rng.uniform(0.2, 0.6))
        target_x = far_edge_x + 0.50
        target_y = y_mid + float(rng.uniform(-0.08, 0.08))
        runner.reset(
            base_xy_offset=(dx, dy),
            yaw=yaw,
            hold_time=hold_time,
            target_world=(target_x, target_y, delta_z),
            target_yaw=0.0,
            origin=origin,
        )
        landed = False
        stable_since = 0.0
        succeeded = False
        failed_reason = None
        for _step in range(300):
            runner.step()
            t = runner.step_count * runner.step_dt
            pos = runner.data.qpos[:3]
            vel = runner.data.qvel[:3]
            speed = float(np.linalg.norm(vel))
            is_upright = runner.upright() >= UPRIGHT_MIN
            feet_down = bool(runner.feet_in_contact().all())
            foot_pos = runner.foot_positions()
            past_edge = bool((foot_pos[:, 0] > far_edge_x + (0.20 if hurdle_h > 0 else 0.0)).all())
            if runner.had_failure_contact:
                failed_reason = "body_contact"
                break
            if pos[2] < min(-0.5, delta_z - 0.6):
                failed_reason = "fell"
                break
            if not landed and feet_down and t >= hold_time and past_edge:
                landed = True
                stable_since = t
            if landed and not succeeded:
                over_landing = pos[0] > far_edge_x and pos[2] > delta_z + 0.10
                if not is_upright or not over_landing:
                    failed_reason = "unstable_after_landing"
                    break
                if feet_down and speed < STILL_SPEED_MAX:
                    if t - stable_since >= STABLE_TIME_S:
                        if float(np.linalg.norm(pos[:2] - np.array([target_x, target_y]))) <= TARGET_TOLERANCE_M:
                            succeeded = True
                        else:
                            failed_reason = "missed_target"
                            break
                else:
                    stable_since = t
        max_power = max(max_power, runner.safety_telemetry.peak_power_w)
        if succeeded:
            successes += 1
            outcome = "success"
        else:
            outcome = failed_reason or "timeout"
        reasons[outcome] = reasons.get(outcome, 0) + 1

    return {
        "regime": name,
        "policy": policy_label,
        "trials": trials,
        "successes": successes,
        "success_rate": successes / trials,
        "max_power_w": max_power,
        "reasons": format_reasons(reasons),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan 9 Task 1 baseline gate")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    walk_onnx = data_dir / "logs/rsl_rl/go2_walk_rough/walk_rough_v2/2026-12-01_01-41-49_seg0/policy.onnx"
    rough_onnx = data_dir / "logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx"
    stepup_onnx = data_dir / "logs/rsl_rl/go2_step_up/stepup_v2/2026-12-04_18-19-40_seg0/policy.onnx"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        results = [
            eval_fast_run(walk_onnx, trials=10),
            eval_narrow_beam(walk_onnx, trials=10),
            eval_jump_regime("runup_gap_0.90m_hurdle_0.14m", "rough_v4", rough_onnx, 0.90, -0.25, 0.14, tmp, trials=20, seed=21),
            eval_jump_regime("high_stepup_0.35m_gap_0.20m", "stepup_v2", stepup_onnx, 0.20, 0.35, 0.0, tmp, trials=20, seed=22),
            eval_fall_recovery(walk_onnx, trials=20),
        ]

    print(json.dumps(results, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
