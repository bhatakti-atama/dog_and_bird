#!/usr/bin/env python3
"""Plan 12 Task 1: Zero-Shot Baseline Gate — Sim-to-Real DR & Banked (±15 deg) Landings.

Evaluates existing Stage 8a/8b ONNX policies locally ($0.00) across:
  1. Nominal (delay=0, torque=1.0, friction=1.0)
  2. Actuator latency only (delay=1 tick = 20 ms)
  3. Combined sim-to-real DR (delay=1 tick = 20 ms, torque in {0.90, 1.10}, friction=0.40)
  4. Banked ±15 deg landing slab (nominal actuator, diagonal landing offset)
  5. Banked ±15 deg landing slab + combined sim-to-real DR

Note: No torso payload randomization (per Plan 12 locked user decision).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile

import mujoco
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
from dogbird_training.sim2sim import CpuJumpRunner, Sim2RealPerturbCfg


def _default_data_root() -> Path:
    return Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))


def _default_policies(data_root: Path) -> dict[str, Path]:
    logs = data_root / "logs" / "rsl_rl"
    return {
        "rough_v4": logs / "go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx",
        "stepup_v2": logs / "go2_step_up/stepup_v2/2026-12-04_18-19-40_seg0/policy.onnx",
        "runup_clean_hurdle_v2": logs / "go2_runup_hurdle/runup_clean_hurdle_v2/2026-12-09_06-44-14_seg0/policy.onnx",
        "runup_clean_stepup_v1": logs / "go2_runup_stepup/runup_clean_stepup_v1/2026-12-09_05-26-41_seg4/policy.onnx",
        "unified_parkour_v3": logs / "go2_unified_parkour/unified_parkour_v3/policy.onnx",
    }


def export_banked_gap_scene(
    gap_width: float,
    delta_z: float,
    bank_roll_deg: float,
    path: Path,
    *,
    takeoff_length: float = 3.0,
    total_length: float = 8.0,
    width_y: float = 4.0,
    pit_depth: float = 2.0,
    far_hurdle_height: float = 0.0,
) -> Path:
    """Export an analytic box gap scene whose landing slab is rolled by `bank_roll_deg`."""
    spec = mujoco.MjSpec()
    spec.modelname = f"banked_w{gap_width:.2f}_dz{delta_z:+.2f}_r{bank_roll_deg:+.0f}"
    body = spec.worldbody.add_body(name="terrain")

    # Takeoff platform (top at z=0.0)
    hz_to = 0.5
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[takeoff_length / 2.0, width_y / 2.0, hz_to],
        pos=[takeoff_length / 2.0, width_y / 2.0, -hz_to],
        rgba=[0.55, 0.52, 0.48, 1.0],
        group=0,
    )
    # Pit floor
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[total_length / 2.0, width_y / 2.0, 0.1],
        pos=[total_length / 2.0, width_y / 2.0, -pit_depth - 0.1],
        rgba=[0.25, 0.23, 0.22, 1.0],
        group=0,
    )

    # Banked landing slab: top surface passes through (x_mid, width_y/2, delta_z)
    far_x = takeoff_length + gap_width
    land_len = max(1.0, total_length - far_x)
    x_mid = far_x + land_len / 2.0
    hz_land = 0.25
    roll = math.radians(bank_roll_deg)
    quat = [math.cos(roll / 2.0), math.sin(roll / 2.0), 0.0, 0.0]
    cy = width_y / 2.0 + hz_land * math.sin(roll)
    cz = delta_z - hz_land * math.cos(roll)
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[land_len / 2.0, width_y / 2.0, hz_land],
        pos=[x_mid, cy, cz],
        quat=quat,
        rgba=[0.62, 0.50, 0.38, 1.0],
        group=0,
    )

    if far_hurdle_height > 0.0:
        hx = 0.06
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[hx, width_y / 2.0, far_hurdle_height / 2.0],
            pos=[far_x + hx, width_y / 2.0, delta_z + far_hurdle_height / 2.0],
            rgba=[0.70, 0.40, 0.30, 1.0],
            group=0,
        )

    spec.worldbody.add_light(pos=[total_length / 2.0, width_y / 2.0, 6.0], dir=[0, 0, -1])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(spec.to_xml())
    return path


def _eval_condition(
    onnx_path: Path,
    scene_paths: list[Path],
    *,
    near_edge_x: float,
    far_edge_x: float,
    landing_z: float,
    origin: tuple[float, float, float],
    target_offset_x: float,
    noise_cfg: MapSynthesisCfg,
    perturbs: list[Sim2RealPerturbCfg],
    trials: int,
    seed: int,
    is_runup: bool = False,
    hurdle_h: float = 0.0,
    lateral_target_range: tuple[float, float] = (-0.08, 0.08),
) -> dict:
    rng = np.random.default_rng(seed)
    runners = [
        CpuJumpRunner(
            str(sp),
            str(onnx_path),
            map_noise_fn=make_cpu_map_noise_fn(
                noise_cfg, near_edge_x=near_edge_x, far_edge_x=far_edge_x, seed=seed + idx
            ),
            perturb=perturbs[0],
        )
        for idx, sp in enumerate(scene_paths)
    ]

    ok_0n = 0
    reasons: dict[str, int] = {}
    peak_powers_w: list[float] = []
    peak_grf_bw: list[float] = []
    max_steps = 400 if is_runup else 250
    settle_speed_lim = 1.00 if is_runup else STILL_SPEED_MAX

    for i in range(trials):
        runner = runners[i % len(runners)]
        runner.set_perturb(perturbs[i % len(perturbs)])

        dx = float(rng.uniform(-0.15, 0.15) if is_runup else rng.uniform(-0.04, 0.04))
        dy = float(rng.uniform(-0.08, 0.08))
        yaw = float(rng.uniform(-0.08, 0.08))
        hold_time = float(rng.uniform(0.15, 0.30) if is_runup else rng.uniform(0.30, 0.50))
        target_x = far_edge_x + target_offset_x
        target_y = origin[1] + float(rng.uniform(*lateral_target_range))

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
        succeeded = False
        failed_reason = None

        for _step in range(max_steps):
            runner.step()
            t = runner.step_count * runner.step_dt
            pos = runner.data.qpos[:3]
            speed = float(np.linalg.norm(runner.data.qvel[:3]))
            is_upright = runner.upright() >= UPRIGHT_MIN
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

            if landed:
                over_landing = pos[0] > far_edge_x - 0.05 and pos[2] > landing_z - 0.15
                if not is_upright or not over_landing:
                    failed_reason = "unstable_after_landing"
                    break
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

        peak_powers_w.append(runner.safety_telemetry.peak_power_w)
        peak_grf_bw.append(runner.safety_telemetry.peak_foot_grf_bw)
        if succeeded:
            ok_0n += 1
            outcome = "success"
        else:
            outcome = failed_reason or "timeout"
        reasons[outcome] = reasons.get(outcome, 0) + 1

    return {
        "n_trials": trials,
        "success_count": ok_0n,
        "success_rate": ok_0n / max(1, trials),
        "max_power_w": round(float(np.max(peak_powers_w)) if peak_powers_w else 0.0, 1),
        "median_grf_bw": round(float(np.median(peak_grf_bw)) if peak_grf_bw else 0.0, 2),
        "reasons": format_reasons(reasons),
    }


def run_baseline_gate(trials: int = 20, seed: int = 42, data_root: Path | None = None) -> dict:
    root = data_root or _default_data_root()
    policies = _default_policies(root)
    missing = [k for k, p in policies.items() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing baseline policies: {missing}")

    noise_cfg = load_map_synthesis_cfg()
    p_nom = [Sim2RealPerturbCfg(actuator_delay_steps=0, torque_scale=1.0, friction_scale=1.0)]
    p_delay = [Sim2RealPerturbCfg(actuator_delay_steps=1, torque_scale=1.0, friction_scale=1.0)]
    p_dr = [
        Sim2RealPerturbCfg(actuator_delay_steps=1, torque_scale=0.90, friction_scale=0.40),
        Sim2RealPerturbCfg(actuator_delay_steps=1, torque_scale=1.10, friction_scale=0.40),
    ]

    results: dict = {
        "trials_per_cell": trials,
        "seed": seed,
        "trigger_threshold": 0.80,
        "regimes": {},
    }

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Nominal rough scenes
        sc_drop = [
            export_gap_scene(
                gap_width=0.45, drop=0.25, roughness=0.02, seed=seed, path=tmp / "drop.xml", takeoff_roughness=0.015
            )
        ]
        sc_stepup = [
            export_step_up_scene(
                rise=0.15, roughness=0.02, gap_width=0.0, seed=seed + 1, path=tmp / "stepup.xml", takeoff_roughness=0.015
            )
        ]
        sc_hurdle = [
            export_runup_gap_scene(
                gap_width=0.90,
                delta_z=-0.25,
                roughness=0.02,
                far_hurdle_height=0.14,
                seed=seed + 2,
                path=tmp / "hurdle.xml",
                takeoff_roughness=0.015,
            )
        ]
        sc_runup_stepup = [
            export_runup_gap_scene(
                gap_width=0.20,
                delta_z=0.38,
                roughness=0.02,
                far_hurdle_height=0.0,
                seed=seed + 3,
                path=tmp / "runup_stepup.xml",
                takeoff_roughness=0.015,
            )
        ]

        # Banked ±15 deg scenes
        sc_drop_bank = [
            export_banked_gap_scene(0.45, -0.25, +15.0, tmp / "drop_bank_p15.xml"),
            export_banked_gap_scene(0.45, -0.25, -15.0, tmp / "drop_bank_m15.xml"),
        ]
        sc_stepup_bank = [
            export_banked_gap_scene(0.0, +0.15, +15.0, tmp / "stepup_bank_p15.xml"),
            export_banked_gap_scene(0.0, +0.15, -15.0, tmp / "stepup_bank_m15.xml"),
        ]
        sc_hurdle_bank = [
            export_banked_gap_scene(0.90, -0.25, +15.0, tmp / "hurdle_bank_p15.xml", takeoff_length=4.0, total_length=10.0, far_hurdle_height=0.14),
            export_banked_gap_scene(0.90, -0.25, -15.0, tmp / "hurdle_bank_m15.xml", takeoff_length=4.0, total_length=10.0, far_hurdle_height=0.14),
        ]

        specs = [
            (
                "stand_drop_rough_v4",
                policies["rough_v4"],
                sc_drop,
                sc_drop_bank,
                dict(near_edge_x=3.0, far_edge_x=3.45, landing_z=-0.25, origin=(2.70, 2.0, 0.0), target_offset_x=0.40, is_runup=False, hurdle_h=0.0),
            ),
            (
                "stand_stepup_stepup_v2",
                policies["stepup_v2"],
                sc_stepup,
                sc_stepup_bank,
                dict(near_edge_x=3.0, far_edge_x=3.0, landing_z=0.15, origin=(2.60, 2.0, 0.0), target_offset_x=0.42, is_runup=False, hurdle_h=0.0),
            ),
            (
                "runup_hurdle_v2",
                policies["runup_clean_hurdle_v2"],
                sc_hurdle,
                sc_hurdle_bank,
                dict(near_edge_x=4.0, far_edge_x=4.90, landing_z=-0.25, origin=(1.80, 2.0, 0.0), target_offset_x=0.55, is_runup=True, hurdle_h=0.14),
            ),
            (
                "runup_stepup_v1",
                policies["runup_clean_stepup_v1"],
                sc_runup_stepup,
                None,
                dict(near_edge_x=4.0, far_edge_x=4.20, landing_z=0.38, origin=(1.80, 2.0, 0.0), target_offset_x=0.55, is_runup=True, hurdle_h=0.0),
            ),
            (
                "unified_drop_v3",
                policies["unified_parkour_v3"],
                sc_drop,
                sc_drop_bank,
                dict(near_edge_x=3.0, far_edge_x=3.45, landing_z=-0.25, origin=(2.70, 2.0, 0.0), target_offset_x=0.40, is_runup=False, hurdle_h=0.0),
            ),
        ]

        for name, onnx_p, sc_nom, sc_bank, kw in specs:
            print(f"=== Evaluating {name} ({trials} trials/cond) ===", flush=True)
            row: dict = {}
            row["nominal"] = _eval_condition(
                onnx_p, sc_nom, noise_cfg=noise_cfg, perturbs=p_nom, trials=trials, seed=seed, **kw
            )
            row["delay_20ms"] = _eval_condition(
                onnx_p, sc_nom, noise_cfg=noise_cfg, perturbs=p_delay, trials=trials, seed=seed + 100, **kw
            )
            row["sim2real_dr"] = _eval_condition(
                onnx_p, sc_nom, noise_cfg=noise_cfg, perturbs=p_dr, trials=trials, seed=seed + 200, **kw
            )
            if sc_bank is not None:
                row["banked_15deg"] = _eval_condition(
                    onnx_p,
                    sc_bank,
                    noise_cfg=noise_cfg,
                    perturbs=p_nom,
                    trials=trials,
                    seed=seed + 300,
                    lateral_target_range=(-0.25, 0.25),
                    **kw,
                )
                row["banked_15deg_dr"] = _eval_condition(
                    onnx_p,
                    sc_bank,
                    noise_cfg=noise_cfg,
                    perturbs=p_dr,
                    trials=trials,
                    seed=seed + 400,
                    lateral_target_range=(-0.25, 0.25),
                    **kw,
                )
            results["regimes"][name] = row
            summary = {k: f"{v['success_rate']*100:.0f}%" for k, v in row.items()}
            print(f"  -> {name}: {summary}", flush=True)

    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Plan 12 Task 1 zero-shot baseline gate.")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("/tmp/plan12_baseline_gate.json"))
    args = p.parse_args()

    res = run_baseline_gate(trials=args.trials, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
