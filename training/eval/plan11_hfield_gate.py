#!/usr/bin/env python3
"""Plan 11 Task 1: Zero-Shot 4 cm Continuous <hfield> Multi-Biome Gate.

Evaluates existing Stage 8a/8b ONNX policies (`rough_v4`, `stepup_v2`,
`runup_clean_hurdle_v2`, `runup_clean_stepup_v1`, `unified_parkour_v3`) zero-shot
in CPU MuJoCo across all 3 continuous `4 cm` `<hfield>` biomes (`desert_canyon`,
`alpine_scree`, `urban_rubble`) under calibrated Go2 EDU map noise and strict 0-N
failure-contact scoring.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from dogbird_training.map_synthesis import load_map_synthesis_cfg
from dogbird_training.scene_export import export_hfield_gap_scene
from dogbird_training.terrains import BIOME_NAMES
from eval.plan10_baseline_gate import _eval_jump_regime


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan 11 Task 1 zero-shot 4 cm <hfield> multi-biome gate")
    parser.add_argument("--trials", type=int, default=10, help="Trials per (biome, regime, policy) cell")
    parser.add_argument("--seed", type=int, default=1100)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    policies = _default_policies(_default_data_root())
    noise_cfg = load_map_synthesis_cfg()

    regimes = [
        # (name, specialist_key, gap_w, delta_z, rough, to_rough, hurdle_h, takeoff_len, origin_x, target_off, is_runup)
        ("stand_drop", "rough_v4", 0.50, -0.25, 0.025, 0.015, 0.0, 3.0, 2.74, 0.45, False),
        ("stand_stepup", "stepup_v2", 0.04, 0.20, 0.020, 0.015, 0.0, 3.0, 2.58, 0.45, False),
        ("runup_hurdle", "runup_clean_hurdle_v2", 0.90, -0.25, 0.025, 0.015, 0.14, 4.0, 1.80, 0.55, True),
        ("runup_stepup", "runup_clean_stepup_v1", 0.50, 0.35, 0.020, 0.015, 0.0, 4.0, 1.80, 0.55, True),
    ]

    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for biome in BIOME_NAMES:
            results[biome] = {}
            for r_idx, (r_name, spec_key, gw, dz, rough, to_r, hh, to_len, ox, toff, is_runup) in enumerate(regimes):
                scene_path = export_hfield_gap_scene(
                    biome=biome,
                    gap_width=gw,
                    delta_z=dz,
                    roughness=rough,
                    takeoff_roughness=to_r,
                    far_hurdle_height=hh,
                    resolution_m=0.04,
                    takeoff_length=to_len,
                    size=(10.0, 4.0),
                    seed=args.seed + r_idx,
                    path=tmp / f"{biome}_{r_name}.xml",
                )
                cell_res: dict[str, dict] = {}
                for pol_key in (spec_key, "unified_parkour_v3"):
                    onnx_path = policies[pol_key]
                    if not onnx_path.is_file():
                        continue
                    res = _eval_jump_regime(
                        onnx_path,
                        scene_path,
                        near_edge_x=to_len,
                        far_edge_x=to_len + gw,
                        landing_z=dz,
                        origin=(ox, 2.0, 0.0),
                        target_offset_x=toff,
                        noise_cfg=noise_cfg,
                        payload_kg=0.0,
                        trials=args.trials,
                        seed=args.seed + 100 * r_idx,
                        is_runup=is_runup,
                        hurdle_h=hh,
                    )
                    cell_res[pol_key] = res
                    pct = 100.0 * res["success_rate"]
                    print(
                        f"[{biome:13s}] {r_name:13s} | {pol_key:22s}: "
                        f"0-N={pct:5.1f}% (n={res['n_trials']}) "
                        f"P_max={res['max_power_w']:6.1f}W reasons={res['reasons']}"
                    )
                results[biome][r_name] = cell_res

    # Summary per specialist across all 3 biomes
    print("\n=== PLAN 11 ZERO-SHOT 4 cm <hfield> SUMMARY ===")
    all_pass = True
    for r_name, spec_key, *_ in regimes:
        rates = [100.0 * results[b][r_name][spec_key]["success_rate"] for b in BIOME_NAMES]
        mean_rate = sum(rates) / len(rates)
        verdict = "PASS (>=85%)" if min(rates) >= 85.0 else "TRIGGER FINE-TUNE (<85%)"
        if min(rates) < 85.0:
            all_pass = False
        print(
            f"  {r_name:13s} ({spec_key:22s}): "
            + ", ".join(f"{b}={100.0 * results[b][r_name][spec_key]['success_rate']:.0f}%" for b in BIOME_NAMES)
            + f" | mean={mean_rate:.1f}% -> {verdict}"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2))
        print(f"Saved JSON report to {args.json_out}")
    print(f"OVERALL_ZERO_SHOT_GATE={'PASS' if all_pass else 'TRIGGER_TASK2'}")


if __name__ == "__main__":
    main()
