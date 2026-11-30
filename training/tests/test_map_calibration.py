"""Tests for Plan 5 Task 1: real-map error calibration, rough scene export, and CpuJumpRunner .npz replay."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from dogbird_training.scene_export import export_gap_scene, export_rough_sweep
from dogbird_training.sim2sim import FrozenMapGrid, lookup_frozen_map_grid


def _make_synthetic_npz(path: Path, near_err: float = 0.015, land_err: float = 0.025, hole_frac: float = 0.05) -> Path:
    rng = np.random.default_rng(42)
    res = 0.05
    lx, ly = 4.0, 2.0
    cx, cy = 4.25, 2.0
    rows, cols = int(round(lx / res)), int(round(ly / res))

    # Cell centers matching PolicyRunner & frozen_map_recorder convention:
    # row 0 = +x max, col 0 = +y max.
    wx = (cx + 0.5 * lx) - (np.arange(rows, dtype=np.float32) + 0.5) * res
    wy = (cy + 0.5 * ly) - (np.arange(cols, dtype=np.float32) + 0.5) * res
    wx_grid, _ = np.meshgrid(wx, wy, indexing="ij")

    gt = np.where(wx_grid <= 4.0, 0.0, np.where(wx_grid >= 4.5, -0.15, -2.0)).astype(np.float32)
    elev = gt.copy()
    var = np.full((rows, cols), 0.0004, dtype=np.float32)
    src = np.full((rows, cols), np.nan, dtype=np.float32)

    near_mask = (wx_grid >= 3.45) & (wx_grid <= 3.98)
    land_mask = (wx_grid >= 4.52) & (wx_grid <= 5.50)
    cliff_mask = (wx_grid >= 4.50) & (wx_grid <= 4.55)

    src[near_mask] = 1.0  # Dog
    src[land_mask] = 2.0  # Bird
    elev[near_mask] += rng.normal(0.0, near_err, size=int(near_mask.sum())).astype(np.float32)
    elev[land_mask] += rng.normal(0.0, land_err, size=int(land_mask.sum())).astype(np.float32)
    var[near_mask] = near_err ** 2
    var[land_mask] = land_err ** 2

    # Simulate cliff-wall smearing on the far lip boundary cells.
    src[cliff_mask] = 2.0
    elev[cliff_mask] = -0.55

    # Inject uniform random holes in landing.
    land_idx = np.argwhere(land_mask)
    n_holes = max(1, int(round(len(land_idx) * hole_frac))) if hole_frac > 0.0 else 0
    if n_holes > 0:
        pick = rng.choice(len(land_idx), size=n_holes, replace=False)
        for r, c in land_idx[pick]:
            elev[r, c] = np.nan
            var[r, c] = np.nan
            src[r, c] = np.nan

    np.savez_compressed(
        path,
        elevation=elev,
        variance=var,
        source=src,
        gt_elevation=gt,
        resolution=np.float32(res),
        length_x=np.float32(lx),
        length_y=np.float32(ly),
        center_x=np.float32(cx),
        center_y=np.float32(cy),
        dog_odom_xyz=np.asarray([3.70, 2.00, 0.32], dtype=np.float32),
    )
    return path


def test_calibrate_from_npz_files(tmp_path: Path):
    from eval.calibrate_map_errors import calibrate_from_npz_files

    p1 = _make_synthetic_npz(tmp_path / "frozen_1_edu.npz", near_err=0.015, land_err=0.025, hole_frac=0.05)
    p2 = _make_synthetic_npz(tmp_path / "frozen_2_go2x.npz", near_err=0.018, land_err=0.022, hole_frac=0.05)

    cal = calibrate_from_npz_files([p1, p2])
    assert cal["num_maps"] == 2
    assert 0.010 <= cal["dog_sigma_m"] <= 0.030
    assert 0.015 <= cal["bird_sigma_m"] <= 0.040
    assert cal["cliff_smear_bias_m"] < -0.10
    assert 0.01 <= cal["hole_rate_landing"] <= 0.15
    assert 0.0 < cal["var_floor"] < cal["var_ceil"] <= 1.0
    assert cal["freeze_pose_xy_std_m"] > 0.0


def test_frozen_map_grid_matches_policy_runner_convention(tmp_path: Path):
    p = _make_synthetic_npz(tmp_path / "frozen_test.npz", near_err=0.0, land_err=0.0, hole_frac=0.0)
    grid = FrozenMapGrid.from_npz(p)

    # Near edge (x=3.70, y=2.00) -> elev ~= 0.0, valid.
    ok, elev, var = lookup_frozen_map_grid(grid, 3.70, 2.00)
    assert ok
    assert abs(elev - 0.0) < 1e-4
    assert var >= 0.0

    # Landing (x=5.00, y=2.00) -> elev ~= -0.15, valid.
    ok, elev, var = lookup_frozen_map_grid(grid, 5.00, 2.00)
    assert ok
    assert abs(elev - (-0.15)) < 1e-4

    # Out of bounds -> not found (PolicyRunner maps missing to hgrid=1.0, unc=1.0).
    ok, _, _ = lookup_frozen_map_grid(grid, 10.0, 2.00)
    assert not ok


def test_export_rough_sweep_creates_lip_and_roughness_scenes(tmp_path: Path):
    paths = export_rough_sweep(
        tmp_path,
        gap_widths=(0.40, 0.50),
        drops=(0.15, 0.25),
        roughnesses=(0.00, 0.06),
        far_lip_heights=(0.00, 0.05),
    )
    assert len(paths) == 2 * 2 * 2 * 2
    assert all(p.is_file() for p in paths)
    # Single scene export with lip & roughness should also work.
    one = export_gap_scene(0.50, 0.25, 0.06, seed=1, path=tmp_path / "one.xml", far_lip_height=0.05)
    assert one.is_file()
    assert "terrain" in one.read_text()
