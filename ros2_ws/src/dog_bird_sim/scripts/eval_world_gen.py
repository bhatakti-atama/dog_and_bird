#!/usr/bin/env python3
"""Strict-visibility randomized world generator for Stage 5 evaluation (Plan 7a Task 3).

Generates randomized gap-and-drop rough-landing scenes with arbitrary gap width, drop height,
landing roughness, approach angle (yaw), non-grid-aligned near edge jitter, and far-side occluder
lip. Mechanically runs `check_scene_visibility()` on every generated world and raises
`VisibilityViolationError` if Dog L1 LiDAR or Dog D435i hits the landing surface (`> 0`).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_stage2_scene import VisibilityReport, build_stage2_scene, check_scene_visibility  # noqa: E402


class VisibilityViolationError(RuntimeError):
    """Raised when a generated world fails the strict 0-hit blind-landing visibility rule."""


def generate_eval_world(
    out_path: Path | str,
    *,
    gap_width: float = 0.45,
    drop: float = 0.40,
    roughness: float = 0.02,
    approach_yaw_deg: float = 0.0,
    x_near_jitter: float = 0.0,
    occluder_lip_z_top: float | None = 0.14,
    occluder_lip_thickness: float = 0.05,
    seed: int = 0,
) -> tuple[Path, VisibilityReport]:
    """Generate a single randomized eval world and enforce strict 0-hit blind-landing visibility."""
    out = Path(out_path)
    takeoff_len = 4.0 + float(x_near_jitter)

    # Build axis-aligned base scene with jittered near edge.
    xml_path = build_stage2_scene(
        out_path=out,
        gap_width=gap_width,
        drop=drop,
        takeoff_length=takeoff_len,
        roughness=roughness,
        occluder_lip_z_top=occluder_lip_z_top,
        occluder_lip_thickness=occluder_lip_thickness,
        seed=seed,
        model_name=f"dog_bird_eval_s{seed}",
    )

    yaw_rad = math.radians(float(approach_yaw_deg))
    pivot_x, pivot_y = takeoff_len, 2.0

    # Rotate the terrain body around (pivot_x, pivot_y, 0.0) when approach_yaw_deg != 0.
    if abs(yaw_rad) > 1e-6:
        spec = mujoco.MjSpec.from_file(str(xml_path))
        tb = spec.body("terrain")
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        # World position of rotated origin so that (pivot_x, pivot_y) stays fixed in world frame:
        # p' = R * p + t  =>  t = p_pivot - R * p_pivot
        tx = pivot_x - (c * pivot_x - s * pivot_y)
        ty = pivot_y - (s * pivot_x + c * pivot_y)
        tb.pos = [tx, ty, 0.0]
        tb.quat = [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]
        xml_path.write_text(spec.to_xml())

    # Compute take-off pose (0.30 m behind pivot along -yaw) and Bird scout pose (0.35 m past pivot along +yaw).
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    to_x = pivot_x - 0.30 * c
    to_y = pivot_y - 0.30 * s
    scout_x = pivot_x + 0.35 * c
    scout_y = pivot_y + 0.35 * s

    rep = check_scene_visibility(
        xml_path,
        takeoff_xy=(to_x, to_y),
        near_edge_x_range=(to_x + 0.05, to_x + 0.32),
        landing_x_range=(to_x + 0.30 + gap_width + 0.06, to_x + 0.30 + gap_width + 0.80),
        landing_z=-drop,
        landing_z_tol=roughness + 0.04,
        bird_scout_xyz=(scout_x, scout_y, 1.60),
        takeoff_yaw=yaw_rad,
    )

    if (
        rep.near_edge_lidar_hits < 20
        or rep.landing_lidar_hits > 0
        or rep.landing_depth_hits > 0
        or rep.bird_landing_hits < 50
    ):
        xml_path.unlink(missing_ok=True)
        raise VisibilityViolationError(
            f"Generated world failed strict visibility rule "
            f"(gap={gap_width}, drop={drop}, rough={roughness}, yaw={approach_yaw_deg}deg, lip={occluder_lip_z_top}): {rep}"
        )

    return xml_path, rep


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate a strict 0-hit visibility-checked Stage 5 eval world.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gap-width", type=float, default=0.45)
    ap.add_argument("--drop", type=float, default=0.40)
    ap.add_argument("--roughness", type=float, default=0.02)
    ap.add_argument("--approach-yaw-deg", type=float, default=0.0)
    ap.add_argument("--x-near-jitter", type=float, default=0.0)
    ap.add_argument("--lip-z-top", type=float, default=0.14)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xml_path, rep = generate_eval_world(
        args.out,
        gap_width=args.gap_width,
        drop=args.drop,
        roughness=args.roughness,
        approach_yaw_deg=args.approach_yaw_deg,
        x_near_jitter=args.x_near_jitter,
        occluder_lip_z_top=args.lip_z_top,
        seed=args.seed,
    )
    print(f"Generated strict 0-hit eval world: {xml_path} ({rep})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
