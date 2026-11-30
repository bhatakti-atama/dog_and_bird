#!/usr/bin/env python3
"""Assemble Stage 3 rough-landing MuJoCo scene (`stage3_rough_gap_050.xml`).

By default builds the `0.50 m` gap, `0.25 m` drop, `0.04 m` uneven 20 cm rubble landing used for
Stage 3 live `mode:=real` E2E verification (checking near-edge LiDAR and Bird landing visibility).
Pass `--require-blind-landing --drop 0.40 --lip-z-top 0.12` to enforce strict zero Dog LiDAR and
zero Dog D435i landing returns via a far-side occluder lip.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_stage2_scene import build_stage2_scene, check_scene_visibility  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "scenes" / "stage3_rough_gap_050.xml"


def build_stage3_scene(
    out_path: Path = DEFAULT_OUT,
    gap_width: float = 0.50,
    drop: float = 0.25,
    roughness: float = 0.04,
    occluder_lip_z_top: float | None = None,
    seed: int = 3,
    require_blind_landing: bool = False,
) -> Path:
    p = build_stage2_scene(
        out_path=out_path,
        gap_width=gap_width,
        drop=drop,
        takeoff_length=4.0,
        roughness=roughness,
        occluder_lip_z_top=occluder_lip_z_top,
        occluder_lip_thickness=0.05,
        seed=seed,
        model_name="dog_bird_stage3_rough",
    )
    rep = check_scene_visibility(
        p,
        landing_x_range=(4.0 + gap_width + 0.06, 4.0 + gap_width + 0.80),
        landing_z=-drop,
        landing_z_tol=roughness + 0.04,
    )
    if rep.near_edge_lidar_hits < 20:
        raise RuntimeError(f"Stage 3 scene failed near-edge visibility: {rep}")
    if require_blind_landing and (rep.landing_lidar_hits > 0 or rep.landing_depth_hits > 0):
        raise RuntimeError(f"Stage 3 scene violated blind-landing visibility rule: {rep}")
    if rep.bird_landing_hits < 50:
        raise RuntimeError(f"Stage 3 scene failed Bird landing visibility: {rep}")
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--gap-width", type=float, default=0.50)
    ap.add_argument("--drop", type=float, default=0.25)
    ap.add_argument("--roughness", type=float, default=0.04)
    ap.add_argument("--lip-z-top", type=float, default=None)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--require-blind-landing", action="store_true")
    args = ap.parse_args()
    p = build_stage3_scene(
        out_path=args.out,
        gap_width=args.gap_width,
        drop=args.drop,
        roughness=args.roughness,
        occluder_lip_z_top=args.lip_z_top,
        seed=args.seed,
        require_blind_landing=args.require_blind_landing,
    )
    print(f"Built Stage 3 rough scene: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
