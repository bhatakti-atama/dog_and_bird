#!/usr/bin/env python3
"""Fast CPU MuJoCo evaluation for Plan 9 skills (used both locally and as RunPod post_cmd).

Outputs a structured JSON compatible with ``training/eval/cloud_gate.py --metrics-json``.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from dogbird_training.jump_rules import (
    STABLE_TIME_S,
    STILL_SPEED_MAX,
    TARGET_TOLERANCE_M,
    UPRIGHT_MIN,
    format_reasons,
)
from dogbird_training.map_synthesis import load_map_synthesis_cfg, make_cpu_map_noise_fn
from dogbird_training.scene_export import export_runup_gap_scene
from dogbird_training.sim2sim import CpuJumpRunner
from dogbird_training.terrains import FallRecoveryTerrainCfg, NarrowBeamTerrainCfg

from eval.plan9_baseline_gate import _build_walk_runtime, _step_walk


def eval_run_beam_skill(onnx_path: Path, trials: int = 20, seed: int = 42) -> dict:
    """Evaluate dynamic rough running (1.8 m/s) + 0.30 m narrow beam crossing."""
    half = max(1, trials // 2)
    # 1. Dynamic rough run (2.0 m/s cmd, must sustain >= 1.50 m/s)
    cfg_run = FallRecoveryTerrainCfg(roughness_range=(0.03, 0.03))
    rt_run = _build_walk_runtime(cfg_run, seed=seed, onnx_path=onnx_path)
    run_ok = 0
    max_power = 0.0
    vxs_all = []
    for _ in range(half):
        mujoco.mj_resetData(rt_run["model"], rt_run["data"])
        rt_run["data"].qpos[0:3] = [1.5, 3.0, 0.34]
        rt_run["data"].qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        rt_run["data"].qpos[rt_run["jnt_qpos"]] = rt_run["default_q"]
        mujoco.mj_forward(rt_run["model"], rt_run["data"])
        last_act = np.zeros(12)
        vxs = []
        fell = False
        for step in range(int(2.5 / rt_run["step_dt"])):
            last_act, p = _step_walk(rt_run, 2.0, 0.0, 0.0, step, last_act)
            max_power = max(max_power, p)
            R = rt_run["data"].xmat[rt_run["base_id"]].reshape(3, 3)
            if R[2, 2] < 0.5 or rt_run["data"].qpos[2] < 0.14:
                fell = True
                break
            if step >= 25:
                vxs.append(float(rt_run["data"].qvel[0]))
        mvx = float(np.mean(vxs)) if vxs else 0.0
        vxs_all.append(mvx)
        if not fell and mvx >= 1.50:
            run_ok += 1

    # 2. 0.30 m narrow beam crossing
    cfg_beam = NarrowBeamTerrainCfg(
        beam_length_range=(2.5, 2.5),
        beam_width_range=(0.30, 0.30),
        beam_roughness_range=(0.02, 0.02),
    )
    rt_beam = _build_walk_runtime(cfg_beam, seed=seed + 1, onnx_path=onnx_path)
    rng = np.random.default_rng(seed + 1)
    beam_ok = 0
    for _ in range(trials - half):
        mujoco.mj_resetData(rt_beam["model"], rt_beam["data"])
        rt_beam["data"].qpos[0:3] = [1.5, 2.0 + float(rng.uniform(-0.04, 0.04)), 0.34]
        rt_beam["data"].qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        rt_beam["data"].qpos[rt_beam["jnt_qpos"]] = rt_beam["default_q"]
        mujoco.mj_forward(rt_beam["model"], rt_beam["data"])
        last_act = np.zeros(12)
        crossed = False
        for step in range(int(10.0 / rt_beam["step_dt"])):
            pos = rt_beam["data"].qpos[:3]
            if pos[2] < -0.30:
                break
            if pos[0] >= 5.30:
                crossed = True
                break
            R = rt_beam["data"].xmat[rt_beam["base_id"]].reshape(3, 3)
            yaw = math.atan2(R[1, 0], R[0, 0])
            vy_cmd = float(np.clip(1.5 * (2.0 - pos[1]), -0.3, 0.3))
            wz_cmd = float(np.clip(-1.5 * yaw, -0.5, 0.5))
            last_act, p = _step_walk(rt_beam, 1.0, vy_cmd, wz_cmd, step, last_act)
            max_power = max(max_power, p)
        if crossed:
            beam_ok += 1

    total_ok = run_ok + beam_ok
    return {
        "run_name": onnx_path.parent.parent.name,
        "task": "DogBird-GO2-RunBeam",
        "seed": seed,
        "n_trials": trials,
        "success_rate": total_ok / trials,
        "zero_contact_rate": total_ok / trials,
        "max_power_w": max_power,
        "run_success_rate": run_ok / half,
        "beam_success_rate": beam_ok / max(1, trials - half),
        "mean_run_vx_mps": float(np.mean(vxs_all)) if vxs_all else 0.0,
    }


def eval_fall_recovery_skill(onnx_path: Path, trials: int = 30, seed: int = 42) -> dict:
    cfg = FallRecoveryTerrainCfg(roughness_range=(0.04, 0.04))
    rt = _build_walk_runtime(cfg, seed=seed, onnx_path=onnx_path)
    rng = np.random.default_rng(seed)
    successes = 0
    max_power = 0.0
    recovery_times = []
    for _ in range(trials):
        mujoco.mj_resetData(rt["model"], rt["data"])
        roll = float(rng.choice([math.pi / 2, -math.pi / 2, math.pi])) + float(rng.uniform(-0.25, 0.25))
        pitch = float(rng.uniform(-0.3, 0.3))
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        quat = [cr * cp, sr * cp, cr * sp, -sr * sp]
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
            proj_gz = -R[2, 2]
            if proj_gz < -0.92 and rt["data"].qpos[2] > 0.28:
                upright_steps += 1
                if upright_steps >= int(0.5 / rt["step_dt"]):
                    recovered = True
                    recovery_times.append(step * rt["step_dt"])
                    break
            else:
                upright_steps = 0
        if recovered:
            successes += 1

    return {
        "run_name": onnx_path.parent.parent.name,
        "task": "DogBird-GO2-FallRecovery",
        "seed": seed,
        "n_trials": trials,
        "success_rate": successes / trials,
        "zero_contact_rate": successes / trials,
        "max_power_w": max_power,
        "mean_recovery_sec": float(np.mean(recovery_times)) if recovery_times else None,
    }


def eval_runup_parkour_skill(onnx_path: Path, trials: int = 30, seed: int = 42) -> dict:
    """Evaluate run-up parkour across 3 regimes: 0.90m+hurdle, 1.00m drop, +0.35m step-up."""
    regimes = [
        ("gap_0.90m_hurdle_0.14m", 0.90, -0.25, 0.14),
        ("gap_1.00m_drop_0.25m", 1.00, -0.25, 0.0),
        ("stepup_0.35m_gap_0.20m", 0.20, 0.35, 0.0),
    ]
    per_regime = max(1, trials // len(regimes))
    total_trials = 0
    total_ok = 0
    max_power = 0.0
    breakdown = {}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for r_idx, (r_name, gap_w, dz, hurdle_h) in enumerate(regimes):
            scene = export_runup_gap_scene(
                gap_width=gap_w,
                delta_z=dz,
                roughness=0.02,
                far_hurdle_height=hurdle_h,
                seed=seed + r_idx,
                path=tmp / f"{r_name}.xml",
                takeoff_roughness=0.015,
            )
            runway_x = 4.0
            far_edge_x = runway_x + gap_w
            y_mid = 2.0
            origin = (runway_x - 2.2, y_mid, 0.0)
            rng = np.random.default_rng(seed + r_idx)
            noise_fn = make_cpu_map_noise_fn(
                load_map_synthesis_cfg(), near_edge_x=runway_x, far_edge_x=far_edge_x, seed=seed + r_idx
            )
            runner = CpuJumpRunner(str(scene), str(onnx_path), map_noise_fn=noise_fn)

            ok = 0
            reasons: dict[str, int] = {}
            for _ in range(per_regime):
                dx = float(rng.uniform(-0.20, 0.20))
                dy = float(rng.uniform(-0.10, 0.10))
                yaw = float(rng.uniform(-0.08, 0.08))
                hold_time = float(rng.uniform(0.10, 0.30))
                target_x = far_edge_x + 0.55
                target_y = y_mid + float(rng.uniform(-0.10, 0.10))
                runner.reset(
                    base_xy_offset=(dx, dy),
                    yaw=yaw,
                    hold_time=hold_time,
                    target_world=(target_x, target_y, dz),
                    target_yaw=0.0,
                    origin=origin,
                )
                landed = False
                stable_since = 0.0
                succeeded = False
                failed_reason = None
                for _step in range(350):
                    runner.step()
                    t = runner.step_count * runner.step_dt
                    pos = runner.data.qpos[:3]
                    speed = float(np.linalg.norm(runner.data.qvel[:3]))
                    is_upright = runner.upright() >= UPRIGHT_MIN
                    feet_down = bool(runner.feet_in_contact().all())
                    foot_pos = runner.foot_positions()
                    past_edge = bool((foot_pos[:, 0] > far_edge_x + (0.20 if hurdle_h > 0 else 0.0)).all())
                    if runner.had_failure_contact:
                        failed_reason = "body_contact"
                        break
                    if pos[2] < min(-0.5, dz - 0.6):
                        failed_reason = "fell"
                        break
                    if not landed and feet_down and t >= hold_time and past_edge:
                        landed = True
                        stable_since = t
                    if landed and not succeeded:
                        over_landing = pos[0] > far_edge_x and pos[2] > dz + 0.10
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
                    ok += 1
                    outcome = "success"
                else:
                    outcome = failed_reason or "timeout"
                reasons[outcome] = reasons.get(outcome, 0) + 1
            total_trials += per_regime
            total_ok += ok
            breakdown[r_name] = {
                "success_rate": ok / per_regime,
                "reasons": format_reasons(reasons),
            }

    return {
        "run_name": onnx_path.parent.parent.name,
        "task": "DogBird-GO2-RunUpParkour",
        "seed": seed,
        "n_trials": total_trials,
        "success_rate": total_ok / max(1, total_trials),
        "zero_contact_rate": total_ok / max(1, total_trials),
        "max_power_w": max_power,
        "breakdown": breakdown,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a Plan 9 ONNX skill on CPU MuJoCo.")
    p.add_argument("--skill", choices=("run_beam", "fall_recovery", "runup_parkour"), required=True)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.skill == "run_beam":
        res = eval_run_beam_skill(args.onnx, trials=args.trials, seed=args.seed)
    elif args.skill == "fall_recovery":
        res = eval_fall_recovery_skill(args.onnx, trials=args.trials, seed=args.seed)
    else:
        res = eval_runup_parkour_skill(args.onnx, trials=args.trials, seed=args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
