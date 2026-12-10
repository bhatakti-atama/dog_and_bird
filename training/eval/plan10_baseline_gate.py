#!/usr/bin/env python3
"""Plan 10b Task 1: Baseline Gate — Multi-Policy Go2 X Noise, Shadowed-Pit OOD, 4-Foot Hold & Payload Audit.

Measures current Stage 8a specialist policies before training Plan 10b's unified CNN+GRU policy:
  1. Map-noise sensitivity audit (Go2 EDU calibrated vs Go2 X LiDAR-only vs raw shadowed-pit unc=1.0)
     across standing drop-down (`rough_v4`), standing step-up (`stepup_v2`),
     run-up hurdle (`runup_clean_hurdle_v2`), and run-up step-up (`runup_clean_stepup_v1`).
  2. Payload degradation audit (`0 kg`, `2 kg`, `4 kg` on `base_link`) across all 4 jump specialists.
  3. Continuous 4-foot settle/hold rate (`>= 1.0 s` all-4-feet down post-landing) and mechanical energy (J).
  4. 30 cm narrow-beam baseline on `run_v5` (deferred from Plan 9 to Plan 10b CNN+GRU).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from dogbird_training.jump_rules import (
    STABLE_TIME_S,
    STILL_SPEED_MAX,
    TARGET_TOLERANCE_M,
    UPRIGHT_MIN,
    format_reasons,
)
from dogbird_training.map_synthesis import (
    MapSynthesisCfg,
    load_map_synthesis_cfg,
    make_cpu_map_noise_fn,
)
from dogbird_training.scene_export import (
    export_gap_scene,
    export_runup_gap_scene,
    export_step_up_scene,
)
from dogbird_training.sim2sim import CpuJumpRunner
from eval.plan9_baseline_gate import eval_narrow_beam


def _default_data_root() -> Path:
    return Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))


def _default_policies(data_root: Path) -> dict[str, Path]:
    logs = data_root / "logs" / "rsl_rl"
    return {
        "rough_v4": logs / "go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx",
        "stepup_v2": logs / "go2_step_up/stepup_v2/2026-12-04_18-19-40_seg0/policy.onnx",
        "runup_clean_hurdle_v2": logs / "go2_runup_hurdle/runup_clean_hurdle_v2/2026-12-09_06-44-14_seg0/policy.onnx",
        "runup_clean_stepup_v1": logs / "go2_runup_stepup/runup_clean_stepup_v1/2026-12-09_05-26-41_seg4/policy.onnx",
        "run_v5": logs / "go2_run_beam/run_v5/2026-12-07_17-04-45_seg0/policy.onnx",
    }


def _noise_profiles() -> dict[str, MapSynthesisCfg]:
    base = load_map_synthesis_cfg()
    go2x = replace(
        base,
        dog_sigma_m=0.055,
        cliff_smear_std_m=0.25,
        hole_rate_near=0.08,
        freeze_pose_z_std_m=0.025,
        edge_shift_x_range=(-0.08, 0.08),
    )
    raw_shadow = replace(
        go2x,
        gap_hole_rate=0.45,
        hole_rate_landing=0.08,
        var_ceil=0.0025,
    )
    return {
        "edu_calibrated": base,
        "go2x_lidar": go2x,
        "raw_shadow_unc1": raw_shadow,
    }


def _eval_jump_regime(
    onnx_path: Path,
    scene_path: Path,
    *,
    near_edge_x: float,
    far_edge_x: float,
    landing_z: float,
    origin: tuple[float, float, float],
    target_offset_x: float,
    noise_cfg: MapSynthesisCfg,
    payload_kg: float,
    trials: int,
    seed: int,
    is_runup: bool = False,
    hurdle_h: float = 0.0,
) -> dict:
    noise_fn = make_cpu_map_noise_fn(
        noise_cfg, near_edge_x=near_edge_x, far_edge_x=far_edge_x, seed=seed
    )
    runner = CpuJumpRunner(
        str(scene_path),
        str(onnx_path),
        map_noise_fn=noise_fn,
        payload_kg=payload_kg,
    )
    rng = np.random.default_rng(seed)

    ok_0n = 0
    ok_4foot_hold = 0
    reasons: dict[str, int] = {}
    energies_j: list[float] = []
    peak_powers_w: list[float] = []
    max_steps = 400 if is_runup else 250
    settle_speed_lim = 1.00 if is_runup else STILL_SPEED_MAX

    for _ in range(trials):
        dx = float(rng.uniform(-0.15, 0.15) if is_runup else rng.uniform(-0.04, 0.04))
        dy = float(rng.uniform(-0.08, 0.08))
        yaw = float(rng.uniform(-0.08, 0.08))
        hold_time = float(rng.uniform(0.15, 0.30) if is_runup else rng.uniform(0.30, 0.50))
        target_x = far_edge_x + target_offset_x
        target_y = origin[1] + float(rng.uniform(-0.08, 0.08))

        runner.reset(
            base_xy_offset=(dx, dy),
            yaw=yaw,
            hold_time=hold_time,
            target_world=(target_x, target_y, landing_z),
            target_yaw=0.0,
            origin=origin,
        )

        landed = False
        stable_since = 0.0
        four_foot_since = 0.0
        four_foot_held_1s = False
        succeeded = False
        failed_reason = None

        for _step in range(max_steps):
            runner.step()
            t = runner.step_count * runner.step_dt
            pos = runner.data.qpos[:3]
            speed = float(np.linalg.norm(runner.data.qvel[:3]))
            is_upright = runner.upright() >= UPRIGHT_MIN
            feet_down = bool(runner.feet_in_contact().all())
            three_plus_feet = int(runner.feet_in_contact().sum()) >= 3
            foot_pos = runner.foot_positions()
            past_edge = bool((foot_pos[:, 0] > far_edge_x + (0.15 if hurdle_h > 0 else -0.02)).all())

            if runner.had_failure_contact:
                failed_reason = "body_contact"
                break
            if pos[2] < min(-0.5, landing_z - 0.6):
                failed_reason = "fell"
                break

            if not landed and three_plus_feet and t >= hold_time and past_edge:
                landed = True
                stable_since = t
                four_foot_since = t

            if landed:
                over_landing = pos[0] > far_edge_x - 0.05 and pos[2] > landing_z + 0.10
                if not is_upright or not over_landing:
                    failed_reason = "unstable_after_landing"
                    break
                if feet_down:
                    if t - four_foot_since >= 1.0:
                        four_foot_held_1s = True
                else:
                    four_foot_since = t

                if not succeeded:
                    if three_plus_feet and speed < settle_speed_lim:
                        if t - stable_since >= STABLE_TIME_S:
                            if float(np.linalg.norm(pos[:2] - np.array([target_x, target_y]))) <= max(
                                TARGET_TOLERANCE_M, 1.00 if is_runup else TARGET_TOLERANCE_M
                            ):
                                succeeded = True
                                break
                            else:
                                failed_reason = "missed_target"
                                break
                    else:
                        stable_since = t

        energies_j.append(runner.safety_telemetry.total_energy_j)
        peak_powers_w.append(runner.safety_telemetry.peak_power_w)
        if succeeded:
            ok_0n += 1
            if four_foot_held_1s:
                ok_4foot_hold += 1
            outcome = "success"
        else:
            outcome = failed_reason or "timeout"
        reasons[outcome] = reasons.get(outcome, 0) + 1

    return {
        "n_trials": trials,
        "success_rate": ok_0n / max(1, trials),
        "four_foot_hold_rate": ok_4foot_hold / max(1, trials),
        "mean_energy_j": float(np.mean(energies_j)) if energies_j else 0.0,
        "max_power_w": float(np.max(peak_powers_w)) if peak_powers_w else 0.0,
        "reasons": format_reasons(reasons),
    }


def run_baseline_gate(
    trials: int = 10,
    seed: int = 42,
    data_root: Path | None = None,
    unified_onnx: Path | None = None,
) -> dict:
    root = data_root or _default_data_root()
    policies = _default_policies(root)
    if unified_onnx is not None:
        for k in ("rough_v4", "stepup_v2", "runup_clean_hurdle_v2", "runup_clean_stepup_v1"):
            policies[k] = unified_onnx
    missing = [k for k, p in policies.items() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing baseline policies: {missing}")

    profiles = _noise_profiles()
    results: dict = {
        "trials_per_cell": trials,
        "seed": seed,
        "noise_audit": {},
        "payload_audit": {},
        "narrow_beam": {},
    }

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        scene_drop = export_gap_scene(
            gap_width=0.45, drop=0.25, roughness=0.02, seed=seed, path=tmp / "drop_045.xml", takeoff_roughness=0.015
        )
        scene_stepup = export_step_up_scene(
            rise=0.15, roughness=0.02, gap_width=0.0, seed=seed + 1, path=tmp / "stepup_015.xml", takeoff_roughness=0.015
        )
        scene_hurdle = export_runup_gap_scene(
            gap_width=0.90,
            delta_z=-0.25,
            roughness=0.02,
            far_hurdle_height=0.14,
            seed=seed + 2,
            path=tmp / "runup_hurdle.xml",
            takeoff_roughness=0.015,
        )
        scene_runup_stepup = export_runup_gap_scene(
            gap_width=0.20,
            delta_z=0.38,
            roughness=0.02,
            far_hurdle_height=0.0,
            seed=seed + 3,
            path=tmp / "runup_stepup.xml",
            takeoff_roughness=0.015,
        )

        regimes = [
            (
                "stand_drop_045 (rough_v4)",
                policies["rough_v4"],
                scene_drop,
                dict(near_edge_x=3.0, far_edge_x=3.45, landing_z=-0.25, origin=(2.70, 2.0, 0.0), target_offset_x=0.40, is_runup=False, hurdle_h=0.0),
            ),
            (
                "stand_stepup_015 (stepup_v2)",
                policies["stepup_v2"],
                scene_stepup,
                dict(near_edge_x=3.0, far_edge_x=3.0, landing_z=0.15, origin=(2.60, 2.0, 0.0), target_offset_x=0.42, is_runup=False, hurdle_h=0.0),
            ),
            (
                "runup_hurdle_090 (runup_clean_hurdle_v2)",
                policies["runup_clean_hurdle_v2"],
                scene_hurdle,
                dict(near_edge_x=4.0, far_edge_x=4.90, landing_z=-0.25, origin=(1.80, 2.0, 0.0), target_offset_x=0.55, is_runup=True, hurdle_h=0.14),
            ),
            (
                "runup_stepup_038 (runup_clean_stepup_v1)",
                policies["runup_clean_stepup_v1"],
                scene_runup_stepup,
                dict(near_edge_x=4.0, far_edge_x=4.20, landing_z=0.38, origin=(1.80, 2.0, 0.0), target_offset_x=0.55, is_runup=True, hurdle_h=0.0),
            ),
        ]

        # 1. Noise sensitivity audit (payload = 0 kg)
        for prof_name, prof_cfg in profiles.items():
            results["noise_audit"][prof_name] = {}
            for r_name, onnx_p, sc_p, kw in regimes:
                results["noise_audit"][prof_name][r_name] = _eval_jump_regime(
                    onnx_p, sc_p, noise_cfg=prof_cfg, payload_kg=0.0, trials=trials, seed=seed, **kw
                )

        # 2. Payload degradation audit (0, 2, 4 kg under edu_calibrated)
        for payload_kg in (0.0, 2.0, 4.0):
            key = f"{int(payload_kg)}kg"
            results["payload_audit"][key] = {}
            for r_name, onnx_p, sc_p, kw in regimes:
                results["payload_audit"][key][r_name] = _eval_jump_regime(
                    onnx_p,
                    sc_p,
                    noise_cfg=profiles["edu_calibrated"],
                    payload_kg=payload_kg,
                    trials=trials,
                    seed=seed,
                    **kw,
                )

    # 3. Narrow beam baseline on run_v5
    results["narrow_beam"]["run_v5"] = eval_narrow_beam(policies["run_v5"], trials=trials)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Plan 10b Task 1 baseline gate audit.")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("/tmp/plan10_baseline_gate.json"))
    p.add_argument("--unified-onnx", type=Path, default=None, help="Evaluate a single unified ONNX across all 4 jump regimes.")
    args = p.parse_args()

    res = run_baseline_gate(trials=args.trials, seed=args.seed, unified_onnx=args.unified_onnx)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
