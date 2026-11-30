"""Plan 5 Task 1: Baseline gate for Plan 2's gap_v4 on rough landings and Stage 2 real .npz maps."""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import re
from pathlib import Path

import numpy as np

from dogbird_training.jump_rules import (
    STABLE_TIME_S,
    STILL_SPEED_MAX,
    TARGET_TOLERANCE_M,
    UPRIGHT_MIN,
    format_reasons,
)
from dogbird_training.scene_export import export_gap_scene, export_rough_sweep
from dogbird_training.sim2sim import CpuJumpRunner

ROUGH_SCENE_RE = re.compile(
    r"gap_w(?P<w>[0-9.]+)_d(?P<d>[0-9.]+)_r(?P<r>[0-9.]+)_l(?P<l>[0-9.]+)\.xml$"
)
TAKEOFF_LENGTH = 3.0
TERRAIN_SIZE_Y = 4.0
ORIGIN = (TAKEOFF_LENGTH - 0.5, TERRAIN_SIZE_Y / 2.0, 0.0)
EPISODE_STEPS = 300
MOVED_BEFORE_GO_MAX = 0.10


def _eval_one_scene(args: tuple[str, str, int, int, str | None, tuple[float, float]]) -> dict:
    scene_path, onnx_path, trials, seed, npz_path, origin_shift = args
    m = ROUGH_SCENE_RE.search(Path(scene_path).name)
    if m is not None:
        w, drop, rough, lip = float(m["w"]), float(m["d"]), float(m["r"]), float(m["l"])
    else:
        w, drop, rough, lip = 0.50, 0.15, 0.0, 0.0
    far_edge_x = TAKEOFF_LENGTH + w
    far_edge_y = TERRAIN_SIZE_Y / 2.0

    runner = CpuJumpRunner(
        scene_path,
        onnx_path,
        frozen_map_npz=npz_path,
        map_origin_shift=origin_shift,
    )
    rng = np.random.default_rng(seed)

    successes = 0
    reasons: dict[str, int] = {}
    for _ in range(trials):
        dx = float(rng.uniform(0.12, 0.28))
        dy = float(rng.uniform(-0.10, 0.10))
        yaw = float(rng.uniform(-0.087, 0.087))
        hold_time = float(rng.uniform(0.2, 1.0))
        target_x = far_edge_x + float(rng.uniform(0.35, 0.55))
        target_y = far_edge_y + float(rng.uniform(-0.10, 0.10))
        target_yaw = float(rng.uniform(-0.1, 0.1))
        runner.reset(
            base_xy_offset=(dx, dy),
            yaw=yaw,
            hold_time=hold_time,
            target_world=(target_x, target_y, -drop),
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
            past_edge = bool((runner.foot_positions()[:, 0] > far_edge_x).all())
            go = t >= hold_time

            if runner.had_failure_contact:
                failed_reason = "body_contact"
                break
            if not go and float(np.linalg.norm(pos[:2] - runner.spawn_pos[:2])) > MOVED_BEFORE_GO_MAX:
                failed_reason = "moved_before_go"
                break
            if pos[2] < -drop - 0.5:
                failed_reason = "fell_in_gap"
                break

            if not landed and feet_down and go and past_edge:
                landed = True
                stable_since = t

            if landed and not succeeded:
                over_landing = pos[0] > far_edge_x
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

        if succeeded:
            outcome = "success"
            successes += 1
        elif failed_reason is not None:
            outcome = failed_reason
        elif landed:
            outcome = "unstable_after_landing"
        else:
            outcome = "did_not_reach"
        reasons[outcome] = reasons.get(outcome, 0) + 1

    return {
        "label": Path(npz_path).name if npz_path else Path(scene_path).name,
        "gap_width": w,
        "drop": drop,
        "roughness": rough,
        "far_lip": lip,
        "trials": trials,
        "successes": successes,
        "success_rate": successes / trials,
        "reasons": reasons,
    }


def main(argv: list[str] | None = None) -> None:
    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    default_onnx = data_dir / "logs/rsl_rl/go2_stand_jump/gap_v4/2026-11-29_18-23-24_seg0/policy.onnx"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=default_onnx)
    parser.add_argument("--out-dir", type=Path, default=data_dir / "eval" / "plan5_baseline")
    parser.add_argument("--real-maps-dir", type=Path, default=data_dir / "real_maps")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    scenes_dir = args.out_dir / "scenes"
    scenes = export_rough_sweep(
        scenes_dir,
        gap_widths=(0.40, 0.50, 0.60),
        drops=(0.15, 0.25, 0.40),
        roughnesses=(0.00, 0.04, 0.08),
        far_lip_heights=(0.00, 0.06),
    )

    jobs = [(str(p), str(args.onnx), args.trials, 100 + i, None, (0.0, 0.0)) for i, p in enumerate(scenes)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_eval_one_scene, jobs)
    rows.sort(key=lambda r: (r["far_lip"], r["roughness"], r["gap_width"], r["drop"]))

    csv_path = args.out_dir / "gap_v4_rough_baseline.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["label", "gap_width", "drop", "roughness", "far_lip", "trials", "successes", "success_rate", "reasons"]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({**{k: r[k] for k in fields[:-1]}, "reasons": format_reasons(r["reasons"])})

    print("=== gap_v4 on Rough & Lipped Landings ===")
    for lip in (0.0, 0.06):
        for rough in (0.0, 0.04, 0.08):
            sub = [r for r in rows if abs(r["far_lip"] - lip) < 1e-6 and abs(r["roughness"] - rough) < 1e-6]
            if not sub:
                continue
            mean_sr = float(np.mean([r["success_rate"] for r in sub]))
            passing = sum(1 for r in sub if r["success_rate"] >= 0.90)
            print(f"  lip={lip:.2f}m rough={rough:.2f}m: mean={mean_sr:.1%} ({passing}/{len(sub)} cells >= 90%)")

    # Stage 2 real .npz map replay (takeoff_length=4.0 in Stage 2 vs 3.0 in exported scene -> +1.0 m shift).
    flat_050 = export_gap_scene(0.50, 0.15, 0.0, seed=0, path=scenes_dir / "stage2_equiv_w0.50_d0.15.xml")
    npz_files = sorted(args.real_maps_dir.glob("frozen_*.npz"))
    if npz_files:
        npz_jobs = [
            (str(flat_050), str(args.onnx), args.trials, 500 + i, str(p), (1.0, 0.0))
            for i, p in enumerate(npz_files)
        ]
        with mp.get_context("spawn").Pool(args.workers) as pool:
            npz_rows = pool.map(_eval_one_scene, npz_jobs)
        npz_csv = args.out_dir / "gap_v4_stage2_real_maps.csv"
        with npz_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in npz_rows:
                w.writerow({**{k: r[k] for k in fields[:-1]}, "reasons": format_reasons(r["reasons"])})
        mean_real = float(np.mean([r["success_rate"] for r in npz_rows]))
        print(f"=== gap_v4 on {len(npz_rows)} Stage 2 Real .npz Maps ===")
        for r in npz_rows:
            print(f"  {r['label']}: {r['successes']}/{r['trials']} ({r['success_rate']:.0%}) {format_reasons(r['reasons'])}")
        print(f"  OVERALL real-map replay: {mean_real:.1%}")


if __name__ == "__main__":
    main()
