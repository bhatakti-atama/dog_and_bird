"""Extract real fused-map error statistics from Stage 2/3 frozen_map_recorder `.npz` snapshots.

Produces `config/map_synthesis_calibration.yaml` used to calibrate Plan 5 training-map synthesis
(per-source noise, cliff-wall boundary smearing, dropout hole rates, variance quantiles, and
freeze pose-offset bounds).
"""

from __future__ import annotations

import argparse
import datetime
import os
from pathlib import Path

import numpy as np
import yaml


def _cliff_band_mask(gt: np.ndarray, threshold_m: float = 0.15) -> np.ndarray:
    """True for cells adjacent to a vertical cliff step in gt_elevation."""
    rows, cols = gt.shape
    cliff = np.zeros((rows, cols), dtype=bool)
    finite = np.isfinite(gt)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0 = max(0, -dr)
        r1 = rows - max(0, dr)
        c0 = max(0, -dc)
        c1 = cols - max(0, dc)
        a = gt[r0:r1, c0:c1]
        b = gt[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        both = finite[r0:r1, c0:c1] & finite[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        jump = both & (np.abs(a - b) >= threshold_m)
        cliff[r0:r1, c0:c1] |= jump
    return cliff


def calibrate_from_npz_files(
    paths: list[Path],
    takeoff_xy: tuple[float, float] = (3.70, 2.00),
    landing_xy: tuple[float, float] = (4.95, 2.00),
) -> dict:
    """Compute pooled map-error calibration dict from frozen_map_recorder `.npz` snapshots."""
    if not paths:
        raise ValueError("No .npz files provided for calibration")

    dog_diffs: list[np.ndarray] = []
    bird_diffs: list[np.ndarray] = []
    cliff_diffs: list[np.ndarray] = []
    all_vars: list[np.ndarray] = []
    dog_vars: list[np.ndarray] = []
    bird_vars: list[np.ndarray] = []
    near_hole_rates: list[float] = []
    land_hole_rates: list[float] = []

    for p in paths:
        d = np.load(str(p))
        elev = np.asarray(d["elevation"], dtype=np.float32)
        var = np.asarray(d["variance"], dtype=np.float32)
        src = np.asarray(d["source"], dtype=np.float32)
        gt = np.asarray(d["gt_elevation"], dtype=np.float32)
        res = float(d["resolution"])
        lx = float(d["length_x"])
        ly = float(d["length_y"])
        cx = float(d["center_x"])
        cy = float(d["center_y"])

        rows, cols = elev.shape
        wx = (cx + 0.5 * lx) - (np.arange(rows, dtype=np.float32) + 0.5) * res
        wy = (cy + 0.5 * ly) - (np.arange(cols, dtype=np.float32) + 0.5) * res
        wx_grid, wy_grid = np.meshgrid(wx, wy, indexing="ij")

        valid = np.isfinite(elev) & np.isfinite(gt)
        cliff = _cliff_band_mask(gt, threshold_m=0.15)
        interior = valid & (~cliff) & (gt > -1.0)  # ignore deep pit floor

        dog_mask = interior & ((src == 1.0) | (src == 3.0))
        bird_mask = interior & ((src == 2.0) | (src == 3.0))
        cliff_valid = valid & cliff & (gt > -1.0)

        if np.any(dog_mask):
            dog_diffs.append(elev[dog_mask] - gt[dog_mask])
            v = var[dog_mask]
            if np.any(np.isfinite(v)):
                dog_vars.append(np.clip(v[np.isfinite(v)], 1e-6, 1.0))
        if np.any(bird_mask):
            bird_diffs.append(elev[bird_mask] - gt[bird_mask])
            v = var[bird_mask]
            if np.any(np.isfinite(v)):
                bird_vars.append(np.clip(v[np.isfinite(v)], 1e-6, 1.0))
        if np.any(cliff_valid):
            cliff_diffs.append(elev[cliff_valid] - gt[cliff_valid])

        finite_var = var[valid & np.isfinite(var)]
        if len(finite_var) > 0:
            all_vars.append(np.clip(finite_var, 1e-6, 1.0))

        near_roi = (
            (wx_grid >= takeoff_xy[0] - 0.25)
            & (wx_grid <= takeoff_xy[0] + 0.28)
            & (wy_grid >= takeoff_xy[1] - 0.35)
            & (wy_grid <= takeoff_xy[1] + 0.35)
        )
        land_roi = (
            (wx_grid >= landing_xy[0] - 0.35)
            & (wx_grid <= landing_xy[0] + 0.35)
            & (wy_grid >= landing_xy[1] - 0.35)
            & (wy_grid <= landing_xy[1] + 0.35)
        )
        if np.any(near_roi):
            near_hole_rates.append(float(np.mean(~np.isfinite(elev[near_roi]))))
        if np.any(land_roi):
            land_hole_rates.append(float(np.mean(~np.isfinite(elev[land_roi]))))

    def _rmse(chunks: list[np.ndarray], default: float) -> float:
        if not chunks:
            return default
        arr = np.concatenate(chunks)
        return float(np.sqrt(np.mean(arr * arr)))

    dog_sigma = _rmse(dog_diffs, 0.018)
    bird_sigma = _rmse(bird_diffs, 0.025)
    if cliff_diffs:
        c_arr = np.concatenate(cliff_diffs)
        cliff_bias = float(np.mean(c_arr))
        cliff_std = float(np.std(c_arr))
    else:
        cliff_bias = -0.15
        cliff_std = 0.15

    if all_vars:
        v_arr = np.concatenate(all_vars)
        var_floor = float(np.quantile(v_arr, 0.05))
        var_ceil = float(np.quantile(v_arr, 0.95))
    else:
        var_floor = 0.0002
        var_ceil = 0.01

    var_med_dog = float(np.median(np.concatenate(dog_vars))) if dog_vars else dog_sigma ** 2
    var_med_bird = float(np.median(np.concatenate(bird_vars))) if bird_vars else bird_sigma ** 2

    return {
        "date": datetime.date.today().isoformat(),
        "num_maps": len(paths),
        "source_maps": [p.name for p in paths],
        "dog_sigma_m": round(dog_sigma, 5),
        "bird_sigma_m": round(bird_sigma, 5),
        "cliff_smear_width_m": 0.10,
        "cliff_smear_bias_m": round(cliff_bias, 4),
        "cliff_smear_std_m": round(cliff_std, 4),
        "hole_rate_near": round(float(np.mean(near_hole_rates)) if near_hole_rates else 0.02, 4),
        "hole_rate_landing": round(float(np.mean(land_hole_rates)) if land_hole_rates else 0.03, 4),
        "var_floor": round(var_floor, 6),
        "var_ceil": round(max(var_ceil, var_floor + 1e-4), 6),
        "var_median_dog": round(var_med_dog, 6),
        "var_median_bird": round(var_med_bird, 6),
        # Conservative freeze pose-offset bounds from Stage 2 measured EKF (1.7 cm, 0.004 rad)
        # + 40 ms Bird delay + Bird VIO drift (2-3 cm).
        "freeze_pose_xy_std_m": 0.03,
        "freeze_pose_z_std_m": 0.015,
        "freeze_pose_yaw_std_rad": 0.03,
    }


def main(argv: list[str] | None = None) -> None:
    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--maps-dir", type=Path, default=data_dir / "real_maps")
    parser.add_argument("--out", type=Path, default=repo_root / "config" / "map_synthesis_calibration.yaml")
    args = parser.parse_args(argv)

    paths = sorted(args.maps_dir.glob("frozen_*.npz"))
    cal = calibrate_from_npz_files(paths)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(cal, sort_keys=False))
    print(yaml.safe_dump(cal, sort_keys=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
