"""Plan 8 Task 2: Official CPU MuJoCo 3D envelope sweep for the unified drop-down + step-up jump policy.

Measures strict 0-N success rate (50 trials/cell) with calibrated fused-map noise and rough take-offs
across:
  - Drop-down gaps: gap in {0.10..0.60} x drop in {0.05, 0.15, 0.25, 0.40} x rough in {0.00, 0.02, 0.04}
  - Step-up ledges: gap in {0.00, 0.10} x drop in {-0.15, -0.20, -0.25, -0.30} x rough in {0.00, 0.02, 0.04}

Writes the raw CSV and updates `config/jump_envelope.yaml` (keeping negative `drop` keys for step-ups
with `-1.0` sentinel for unjumpable step-up cells and `>= 0.0` for passing cells).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import multiprocessing as mp
import os
import tempfile
from pathlib import Path

import numpy as np
import yaml

from dogbird_training.jump_rules import (
    STABLE_TIME_S,
    STILL_SPEED_MAX,
    TARGET_TOLERANCE_M,
    UPRIGHT_MIN,
    format_reasons,
)
from dogbird_training.map_synthesis import load_map_synthesis_cfg, make_cpu_map_noise_fn
from dogbird_training.scene_export import export_gap_scene, export_step_up_scene
from dogbird_training.sim2sim import CpuJumpRunner

TAKEOFF_LENGTH = 3.0
TERRAIN_SIZE_Y = 4.0
ORIGIN = (TAKEOFF_LENGTH - 0.5, TERRAIN_SIZE_Y / 2.0, 0.0)
EPISODE_STEPS = 300
MOVED_BEFORE_GO_MAX = 0.10


def _eval_cell(args: tuple[str, float, float, float, float, int, int]) -> dict:
    onnx_path, gap_w, drop, rough, takeoff_rough, trials, seed = args
    is_step_up = drop < 0.0
    rise = -drop if is_step_up else 0.0
    far_edge_x = TAKEOFF_LENGTH + gap_w
    far_edge_y = TERRAIN_SIZE_Y / 2.0

    with tempfile.TemporaryDirectory() as td:
        scene_xml = Path(td) / "scene.xml"
        if is_step_up:
            export_step_up_scene(
                rise=rise,
                roughness=rough,
                seed=seed,
                path=scene_xml,
                gap_width=gap_w,
                takeoff_roughness=takeoff_rough,
            )
        else:
            export_gap_scene(
                gap_width=gap_w,
                drop=drop,
                roughness=rough,
                seed=seed,
                path=scene_xml,
                takeoff_roughness=takeoff_rough,
            )

        rng = np.random.default_rng(seed)
        noise_fn = make_cpu_map_noise_fn(
            load_map_synthesis_cfg(),
            near_edge_x=TAKEOFF_LENGTH,
            far_edge_x=far_edge_x,
            seed=seed,
        )
        runner = CpuJumpRunner(scene_xml, onnx_path, map_noise_fn=noise_fn)

        successes = 0
        reasons: dict[str, int] = {}
        grf_bws: list[float] = []
        powers: list[float] = []

        for _ in range(trials):
            dx = float(rng.uniform(0.06, 0.20))
            dy = float(rng.uniform(-0.10, 0.10))
            yaw = float(rng.uniform(-0.087, 0.087))
            hold_time = float(rng.uniform(0.2, 1.0))
            target_x = far_edge_x + float(rng.uniform(0.35, 0.50))
            target_y = far_edge_y + float(rng.uniform(-0.10, 0.10))
            target_yaw = float(rng.uniform(-0.1, 0.1))
            target_z = rise if is_step_up else -drop

            runner.reset(
                base_xy_offset=(dx, dy),
                yaw=yaw,
                hold_time=hold_time,
                target_world=(target_x, target_y, target_z),
                target_yaw=target_yaw,
                origin=ORIGIN,
            )

            landed = False
            stable_since = 0.0
            succeeded = False
            failed_reason: str | None = None

            for _step in range(EPISODE_STEPS):
                runner.step()
                t = runner.step_count * runner.step_dt
                pos = runner.data.qpos[:3]
                vel = runner.data.qvel[:3]
                speed = float(np.linalg.norm(vel))
                is_upright = runner.upright() >= UPRIGHT_MIN
                feet_down = bool(runner.feet_in_contact().all())
                foot_pos = runner.foot_positions()
                if is_step_up:
                    past_edge = bool((foot_pos[:, 0] > far_edge_x).all() and (foot_pos[:, 2] > rise - 0.08).all())
                else:
                    past_edge = bool((foot_pos[:, 0] > far_edge_x).all())
                go = t >= hold_time

                if runner.had_failure_contact:
                    failed_reason = "body_contact"
                    break
                if not go and float(np.linalg.norm(pos[:2] - runner.spawn_pos[:2])) > MOVED_BEFORE_GO_MAX:
                    failed_reason = "moved_before_go"
                    break
                if pos[2] < min(0.0, target_z) - 0.5:
                    failed_reason = "fell_in_gap"
                    break

                if not landed and feet_down and go and past_edge:
                    landed = True
                    stable_since = t

                if landed and not succeeded:
                    over_landing = pos[0] > far_edge_x and (not is_step_up or pos[2] > rise + 0.10)
                    if not is_upright or not over_landing:
                        failed_reason = "unstable_after_landing"
                        break
                    still = is_upright and over_landing and feet_down and (speed < STILL_SPEED_MAX)
                    if not still:
                        stable_since = t
                    elif t - stable_since >= STABLE_TIME_S:
                        dist = float(np.linalg.norm(pos[:2] - np.array([target_x, target_y])))
                        if dist <= TARGET_TOLERANCE_M:
                            succeeded = True
                        else:
                            failed_reason = "missed_target"
                            break

            grf_bws.append(runner.safety_telemetry.peak_foot_grf_bw)
            powers.append(runner.safety_telemetry.peak_power_w)
            if succeeded:
                successes += 1
                outcome = "success"
            elif failed_reason is not None:
                outcome = failed_reason
            else:
                outcome = "timeout"
            reasons[outcome] = reasons.get(outcome, 0) + 1

    return {
        "gap_width": gap_w,
        "drop": drop,
        "roughness": rough,
        "takeoff_roughness": takeoff_rough,
        "trials": trials,
        "successes": successes,
        "success_rate": successes / trials,
        "med_grf_bw": float(np.median(grf_bws)) if grf_bws else 0.0,
        "max_power_w": float(np.max(powers)) if powers else 0.0,
        "reasons": format_reasons(reasons),
    }


def build_envelope_yaml(
    rows: list[dict],
    onnx_path: Path,
    *,
    min_success_rate: float = 0.90,
    trials_per_cell: int = 50,
) -> dict:
    passing_cells = [
        {"gap_width": float(r["gap_width"]), "drop": float(r["drop"]), "roughness": float(r["roughness"])}
        for r in rows
        if r["success_rate"] >= min_success_rate - 1e-9
    ]
    roughs = sorted({float(r["roughness"]) for r in rows})
    drops = sorted({float(r["drop"]) for r in rows})

    table: dict[float, dict[float, float]] = {}
    for rough in roughs:
        table[rough] = {}
        for d in drops:
            if d < 0.0:
                pass_ws = [
                    float(r["gap_width"])
                    for r in rows
                    if abs(r["roughness"] - rough) < 1e-9
                    and abs(r["drop"] - d) < 1e-9
                    and r["success_rate"] >= min_success_rate - 1e-9
                ]
                table[rough][d] = max(pass_ws) if pass_ws else -1.0
            else:
                pass_ws = [
                    float(r["gap_width"])
                    for r in rows
                    if abs(r["roughness"] - rough) < 1e-9
                    and abs(r["drop"] - d) < 1e-9
                    and r["success_rate"] >= min_success_rate - 1e-9
                ]
                table[rough][d] = max(pass_ws) if pass_ws else 0.0

    # Preserve flat max_gap_by_drop for backward compatibility.
    flat_drop = {d: table.get(0.0, {}).get(d, 0.0) for d in drops if d > 0.0}
    step_up_max_rise = {}
    for rough in roughs:
        rises = [-d for d in drops if d < 0.0 and table[rough][d] >= 0.0]
        step_up_max_rise[rough] = max(rises) if rises else 0.0

    return {
        "robot": "go2_edu",
        "policy": str(onnx_path),
        "date": datetime.date.today().isoformat(),
        "min_success_rate": min_success_rate,
        "trials_per_cell": trials_per_cell,
        "cells": passing_cells,
        "max_gap_by_drop": flat_drop,
        "max_gap_by_drop_and_roughness": table,
        "step_up_max_rise_by_roughness": step_up_max_rise,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--takeoff-roughness", type=float, default=0.015)
    p.add_argument("--out-csv", type=Path, default=data_dir / "offshelf/plan8_unified_envelope.csv")
    p.add_argument("--write-envelope", type=Path, default=None, help="If set, write updated jump_envelope.yaml")
    p.add_argument("--stepup-only", action="store_true", help="Only sweep step-up cells (negative drop).")
    p.add_argument(
        "--merge-base-envelope",
        type=Path,
        default=None,
        help="Merge measured step-up cells into an existing drop-down jump_envelope.yaml (dual-skill dispatch).",
    )
    args = p.parse_args()

    jobs: list[tuple[str, float, float, float, float, int, int]] = []
    idx = 0
    if not args.stepup_only:
        # 1. Drop-down grid.
        for rough in (0.00, 0.02, 0.04):
            for drop in (0.05, 0.15, 0.25, 0.40):
                if rough >= drop - 1e-6:
                    continue
                for w in (0.10, 0.20, 0.30, 0.40, 0.50, 0.60):
                    jobs.append((str(args.onnx), w, drop, rough, args.takeoff_roughness, args.trials, 5000 + idx))
                    idx += 1
    # 2. Step-up grid (negative drop).
    for rough in (0.00, 0.02, 0.04):
        for rise in (0.15, 0.20, 0.25, 0.30):
            for w in (0.00, 0.10):
                jobs.append((str(args.onnx), w, -rise, rough, args.takeoff_roughness, args.trials, 6000 + idx))
                idx += 1

    print(f"Running unified 3D envelope sweep: {len(jobs)} cells x {args.trials} trials ({args.workers} workers)...")
    with mp.Pool(processes=args.workers) as pool:
        rows = pool.map(_eval_cell, jobs)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== Step-Up Cells ===")
    for r in [x for x in rows if x["drop"] < 0.0]:
        mark = "PASS" if r["success_rate"] >= 0.90 else "    "
        print(
            f"[{mark}] rise={-r['drop']:.2f}m w={r['gap_width']:.2f}m rough={r['roughness']:.2f}m: "
            f"{r['successes']}/{r['trials']} ({100*r['success_rate']:.1f}%) "
            f"med_grf={r['med_grf_bw']:.2f}BW max_p={r['max_power_w']:.0f}W | {r['reasons']}"
        )

    print("\n=== Drop-Down Summary (passing >= 90%) ===")
    env_dict = build_envelope_yaml(rows, args.onnx, min_success_rate=0.90, trials_per_cell=args.trials)
    for rough, dmap in env_dict["max_gap_by_drop_and_roughness"].items():
        dd = {d: v for d, v in dmap.items() if d > 0.0}
        su = {d: v for d, v in dmap.items() if d < 0.0}
        print(f"  rough={rough:.2f}: drop_down={dd} | step_up={su}")

    if args.write_envelope is not None:
        if args.merge_base_envelope is not None:
            base = yaml.safe_load(args.merge_base_envelope.read_text())
            base["date"] = datetime.date.today().isoformat()
            base["stepup_policy"] = str(args.onnx)
            base_cells = [c for c in base.get("cells", []) if float(c.get("drop", 0.0)) >= 0.0]
            su_cells = [c for c in env_dict["cells"] if float(c.get("drop", 0.0)) < 0.0]
            base["cells"] = base_cells + su_cells
            base_tbl = base.get("max_gap_by_drop_and_roughness", {})
            for rough, dmap in env_dict["max_gap_by_drop_and_roughness"].items():
                row = {float(k): float(v) for k, v in base_tbl.get(rough, {}).items() if float(k) >= 0.0}
                for d, v in dmap.items():
                    if float(d) < 0.0:
                        row[float(d)] = float(v)
                base_tbl[float(rough)] = dict(sorted(row.items()))
            base["max_gap_by_drop_and_roughness"] = base_tbl
            base["step_up_max_rise_by_roughness"] = env_dict["step_up_max_rise_by_roughness"]
            args.write_envelope.write_text(yaml.safe_dump(base, sort_keys=False))
        else:
            args.write_envelope.write_text(yaml.safe_dump(env_dict, sort_keys=False))
        print(f"Wrote updated envelope to {args.write_envelope}")


if __name__ == "__main__":
    main()
