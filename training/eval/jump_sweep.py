"""Plan 2 Task 10: Official CPU MuJoCo 40-cell (gap x drop) envelope sweep.

Runs the exported ONNX policy through CpuJumpRunner on all 40 exported gap scenes
(10 widths 0.10..1.00 m x 4 drops 0.05, 0.15, 0.25, 0.40 m), scores every trial with the
shared jump_rules module (both full spec and PIE's no-target rule), writes the sweep CSV,
and generates config/jump_envelope.yaml from the CPU results.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import multiprocessing as mp
import os
import re
from pathlib import Path

import numpy as np
import yaml

from dogbird_training.jump_rules import (
    STABLE_TIME_S,
    STILL_SPEED_MAX,
    SUCCESS_RATE_MIN,
    TARGET_TOLERANCE_M,
    UPRIGHT_MIN,
    format_reasons,
)
from dogbird_training.sim2sim import CpuJumpRunner

SCENE_RE = re.compile(
    r"gap_w(?P<w>[0-9.]+)_d(?P<d>[0-9.]+)(?:_r(?P<r>[0-9.]+))?(?:_l(?P<l>[0-9.]+))?\.xml$"
)
TAKEOFF_LENGTH = 3.0
TERRAIN_SIZE_Y = 4.0
ORIGIN = (TAKEOFF_LENGTH - 0.5, TERRAIN_SIZE_Y / 2.0, 0.0)
EPISODE_STEPS = 300  # 6.0 s at 50 Hz
MOVED_BEFORE_GO_MAX = 0.10
PIE_REACH_MARGIN = 0.25


def trial_start(rng: np.random.Generator) -> tuple[float, float, float]:
    """Sample take-off pose offset relative to ORIGIN=(2.5, 2.0, 0): ~0.30m +/- 0.08m before edge, +/-5 deg yaw."""
    dx = float(rng.uniform(0.12, 0.28))
    dy = float(rng.uniform(-0.10, 0.10))
    yaw = float(rng.uniform(-0.087, 0.087))
    return dx, dy, yaw


def envelope_from_rows(
    rows: list[dict],
    robot: str = "go2_edu",
    policy: str = "",
    min_success_rate: float = SUCCESS_RATE_MIN,
) -> dict:
    """Build the config/jump_envelope.yaml structure from 2D (gap x drop) or 3D (gap x drop x roughness) rows."""
    has_rough = any("roughness" in r for r in rows)
    passing = []
    for r in rows:
        if float(r["success_rate"]) >= min_success_rate:
            entry: dict[str, float] = {"gap_width": float(r["gap_width"]), "drop": float(r["drop"])}
            if has_rough:
                entry["roughness"] = float(r.get("roughness", 0.0))
            passing.append(entry)

    drops = sorted({float(r["drop"]) for r in rows})
    max_gap_by_drop: dict[float, float] = {}
    for d in drops:
        widths = [
            c["gap_width"]
            for c in passing
            if abs(c["drop"] - d) < 1e-6 and (not has_rough or abs(c["roughness"] - 0.0) < 1e-6)
        ]
        max_gap_by_drop[d] = max(widths) if widths else 0.0

    trials = int(rows[0]["trials"]) if rows else 0
    out: dict = {
        "robot": robot,
        "policy": policy,
        "date": datetime.date.today().isoformat(),
        "min_success_rate": float(min_success_rate),
        "trials_per_cell": trials,
        "cells": passing,
        "max_gap_by_drop": max_gap_by_drop,
    }
    if has_rough:
        roughs = sorted({float(r.get("roughness", 0.0)) for r in rows})
        by_r: dict[float, dict[float, float]] = {}
        for rv in roughs:
            by_r[rv] = {}
            for d in drops:
                widths = [
                    c["gap_width"]
                    for c in passing
                    if abs(c["drop"] - d) < 1e-6 and abs(c["roughness"] - rv) < 1e-6
                ]
                by_r[rv][d] = max(widths) if widths else 0.0
        out["max_gap_by_drop_and_roughness"] = by_r
    return out


def _run_scene(args: tuple[str, str, int, int, str | None]) -> dict:
    scene_path, onnx_path, trials, seed, map_noise_cfg_path = args
    match = SCENE_RE.search(Path(scene_path).name)
    assert match is not None, scene_path
    w, drop = float(match["w"]), float(match["d"])
    rough = float(match["r"]) if match["r"] is not None else None
    far_lip = float(match["l"]) if match["l"] is not None else None
    far_edge_x = TAKEOFF_LENGTH + w
    far_edge_y = TERRAIN_SIZE_Y / 2.0

    map_noise_cfg = None
    if map_noise_cfg_path:
        from dogbird_training.map_synthesis import load_map_synthesis_cfg, make_cpu_map_noise_fn

        map_noise_cfg = load_map_synthesis_cfg(map_noise_cfg_path)

    runner = CpuJumpRunner(scene_path, onnx_path)
    rng = np.random.default_rng(seed)

    successes = 0
    successes_pie = 0
    reasons: dict[str, int] = {}

    for trial_idx in range(trials):
        if map_noise_cfg is not None:
            runner._map_noise_fn = make_cpu_map_noise_fn(
                map_noise_cfg,
                near_edge_x=TAKEOFF_LENGTH,
                far_edge_x=far_edge_x,
                seed=seed * 1000 + trial_idx,
            )
        dx, dy, yaw = trial_start(rng)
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

        pie_t_reach: float | None = None
        pie_ok = False
        pie_failed = False

        for _step in range(EPISODE_STEPS):
            runner.step()
            t = runner.step_count * runner.step_dt
            pos = runner.data.qpos[:3]
            vel = runner.data.qvel[:3]
            speed = float(np.linalg.norm(vel))
            upright = runner.upright()
            is_upright = upright >= UPRIGHT_MIN
            feet_down = bool(runner.feet_in_contact().all())
            feet_x = runner.foot_positions()[:, 0]
            past_edge = bool((feet_x > far_edge_x).all())
            go = t >= hold_time

            # PIE rule tracking (no target tolerance, no stillness requirement)
            if not pie_failed and not pie_ok:
                if runner.had_failure_contact:
                    pie_failed = True
                elif pie_t_reach is None:
                    if pos[0] > far_edge_x + PIE_REACH_MARGIN:
                        pie_t_reach = t
                elif not is_upright or pos[0] <= far_edge_x or pos[2] <= -drop - 0.5:
                    pie_failed = True
                elif t - pie_t_reach >= STABLE_TIME_S:
                    pie_ok = True

            # Full spec rule tracking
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

        if pie_ok:
            successes_pie += 1
        reasons[outcome] = reasons.get(outcome, 0) + 1

    row = {
        "gap_width": w,
        "drop": drop,
        "trials": trials,
        "successes": successes,
        "success_rate": successes / trials,
        "successes_pie_rule": successes_pie,
        "reasons": reasons,
    }
    if rough is not None:
        row["roughness"] = rough
    if far_lip is not None:
        row["far_lip"] = far_lip
    return row


def main(argv: list[str] | None = None) -> None:
    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--map-noise-cfg", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=data_dir / "eval" / "stand_jump_sweep.csv")
    parser.add_argument("--envelope-out", type=Path, default=None)
    args = parser.parse_args(argv)

    scenes = sorted(p for p in args.scenes.glob("gap_w*_d*.xml") if SCENE_RE.search(p.name))
    if not scenes:
        raise SystemExit(f"no gap scenes in {args.scenes}")

    noise_path = str(args.map_noise_cfg) if args.map_noise_cfg is not None else None
    jobs = [(str(p), str(args.onnx), args.trials, args.seed + i, noise_path) for i, p in enumerate(scenes)]
    if args.workers <= 1:
        rows = [_run_scene(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            rows = pool.map(_run_scene, jobs)
    has_rough = any("roughness" in r for r in rows)
    rows.sort(key=lambda r: (r.get("roughness", 0.0), r["gap_width"], r["drop"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        ["gap_width", "drop", "roughness", "trials", "successes", "success_rate", "successes_pie_rule", "reasons"]
        if has_rough
        else ["gap_width", "drop", "trials", "successes", "success_rate", "successes_pie_rule", "reasons"]
    )
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k: r[k] for k in fields[:-1]}, "reasons": format_reasons(r["reasons"])})

    if args.envelope_out is not None:
        env_yaml = envelope_from_rows(rows, policy=str(args.onnx))
        args.envelope_out.parent.mkdir(parents=True, exist_ok=True)
        args.envelope_out.write_text(yaml.safe_dump(env_yaml, sort_keys=False))
        print(f"wrote {args.envelope_out}")

    for r in rows:
        r_tag = f" r={r['roughness']:.2f}" if has_rough else ""
        print(
            f"w={r['gap_width']:.2f} d={r['drop']:.2f}{r_tag} "
            f"succ={r['successes']}/{r['trials']} ({r['success_rate']:.0%}) "
            f"pie_rule={r['successes_pie_rule']}/{r['trials']} {format_reasons(r['reasons'])}"
        )
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
