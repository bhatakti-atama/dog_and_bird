"""Tests for Plan 5 Task 2: calibrated fused-map synthesis, PolicyRunner parity, and rough task config."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dogbird_training.map_synthesis import (
    DEFAULT_CALIBRATION_PATH,
    MapSynthesisCfg,
    apply_fused_map_synthesis,
    load_map_synthesis_cfg,
)
from dogbird_training.tasks.stand_jump import (
    ROUGH_SOFT_TASK_ID,
    ROUGH_TASK_ID,
    stand_jump_rough_env_cfg,
)
from dogbird_training.tasks.symmetry import mirror_actor_obs


def test_load_calibration_yaml():
    cfg = load_map_synthesis_cfg(DEFAULT_CALIBRATION_PATH)
    assert isinstance(cfg, MapSynthesisCfg)
    assert cfg.dog_sigma_m > 0.0
    assert cfg.bird_sigma_m > 0.0
    assert cfg.var_floor > 0.0
    assert cfg.var_ceil >= cfg.var_floor


def test_uncertainty_and_missing_match_policy_runner():
    """Exact parity with C++ PolicyRunner::sample_height_grid:
    - valid cells: hgrid in [0, 1], unc = clamp(sigma, 0.0, 1.0)
    - missing/dropped cells: hgrid = 1.0, unc = 1.0
    """
    cfg = MapSynthesisCfg(
        dog_sigma_m=0.02,
        bird_sigma_m=0.01,
        cliff_smear_width_m=0.0,
        cliff_smear_bias_m=0.0,
        cliff_smear_std_m=0.0,
        hole_rate_near=0.25,
        hole_rate_landing=0.25,
        min_training_hole_rate=0.25,
        var_floor=0.0001,
        var_ceil=0.0009,
        freeze_pose_xy_std_m=0.0,
        freeze_pose_z_std_m=0.0,
        freeze_pose_yaw_std_rad=0.0,
    )
    n, rays = 64, 275
    distances = torch.full((n, rays), 0.32, dtype=torch.float32)
    distances[:, :10] = 5.5  # out of range -> missing
    ray_x = torch.linspace(2.0, 4.5, rays).unsqueeze(0).expand(n, -1)
    near_x = torch.full((n,), 3.0)
    far_x = torch.full((n,), 3.5)

    gen = torch.Generator().manual_seed(0)
    hgrid, unc = apply_fused_map_synthesis(
        distances, ray_x, near_x, far_x, cfg, max_distance=5.0, generator=gen
    )
    assert hgrid.shape == (n, rays)
    assert unc.shape == (n, rays)
    assert torch.all((hgrid >= 0.0) & (hgrid <= 1.0))
    assert torch.all((unc >= 0.0) & (unc <= 1.0))

    # Out-of-range rays must be (1.0, 1.0).
    assert torch.all(hgrid[:, :10] == 1.0)
    assert torch.all(unc[:, :10] == 1.0)

    # Dropped holes must also be (1.0, 1.0); valid cells must have unc in [sqrt(var_floor), 1.0).
    missing = unc >= 0.999
    assert missing.float().mean().item() > 0.15
    assert torch.all(hgrid[missing] == 1.0)
    valid = ~missing
    assert torch.all(unc[valid] >= 0.009)
    assert torch.all(unc[valid] < 0.5)


def test_calibrated_synthesis_matches_real_map_stats():
    cfg = load_map_synthesis_cfg(DEFAULT_CALIBRATION_PATH)
    n, rays = 256, 275
    distances = torch.full((n, rays), 0.45, dtype=torch.float32)
    ray_x = torch.linspace(2.2, 4.6, rays).unsqueeze(0).expand(n, -1)
    near_x = torch.full((n,), 3.0)
    far_x = torch.full((n,), 3.5)

    gen = torch.Generator().manual_seed(7)
    hgrid, unc = apply_fused_map_synthesis(
        distances, ray_x, near_x, far_x, cfg, max_distance=5.0, generator=gen
    )
    # Landing interior (x >= 3.70, valid cells): residual RMSE should be near bird_sigma + freeze_z_std.
    land_interior = (ray_x >= 3.70) & (unc < 0.999)
    err_m = (hgrid[land_interior] * 5.0) - 0.45
    rmse = float(torch.sqrt(torch.mean(err_m ** 2)).item())
    expected = (cfg.bird_sigma_m ** 2 + cfg.freeze_pose_z_std_m ** 2) ** 0.5
    assert 0.5 * expected <= rmse <= 2.0 * expected

    # Cliff band (|x - far_x| <= cliff_smear_width_m): downward elevation smear increases ray distance.
    cliff = (torch.abs(ray_x - far_x.unsqueeze(-1)) <= cfg.cliff_smear_width_m) & (unc < 0.999)
    mean_cliff_shift = float(((hgrid[cliff] * 5.0) - 0.45).mean().item())
    assert mean_cliff_shift > 0.03  # positive distance shift = downward elevation smear


def test_rough_task_obs_shape_and_symmetry():
    cfg = stand_jump_rough_env_cfg(play=False)
    assert ROUGH_TASK_ID == "DogBird-GO2-StandJump-Rough"
    assert ROUGH_SOFT_TASK_ID == "DogBird-GO2-StandJump-Rough-Soft"
    assert "height_grid" in cfg.observations["actor"].terms
    assert "height_uncertainty" in cfg.observations["actor"].terms
    # Full gap x drop grid (no short-gap drop cap).
    subs = cfg.scene.terrain.terrain_generator.sub_terrains
    assert all(sub.random_drop_max_by_difficulty is None for sub in subs.values())
    assert any(sub.far_lip_height > 0.0 for sub in subs.values())
    assert any(sub.roughness_range[1] >= 0.05 for sub in subs.values())

    # Mirror symmetry must stay an involution on 596-float obs with non-zero uncertainty.
    x = torch.randn(4, 596)
    x[:, 321:596] = torch.rand(4, 275)
    assert torch.allclose(mirror_actor_obs(mirror_actor_obs(x)), x, atol=1e-6)


def test_edge_shift_dr_preserves_abi_and_bounds():
    """±10 cm longitudinal edge-shift DR shifts the 11x25 height grid along x while keeping exact ABI and [0, 1] bounds."""
    cfg = MapSynthesisCfg(
        dog_sigma_m=0.0,
        bird_sigma_m=0.0,
        cliff_smear_width_m=0.0,
        cliff_smear_bias_m=0.0,
        cliff_smear_std_m=0.0,
        hole_rate_near=0.0,
        hole_rate_landing=0.0,
        min_training_hole_rate=0.0,
        gap_hole_rate=0.0,
        freeze_pose_z_std_m=0.0,
        edge_shift_x_range=(-0.10, 0.10),
    )
    # Build a clean step cliff on the 11 (y) x 25 (x) grid at 0.10 m spacing: cols 0..12 = 0.32 m, cols 13..24 = 2.32 m (pit)
    n = 2
    xs = torch.linspace(-1.2, 1.2, 25)
    grid_x = xs.repeat(11).unsqueeze(0).expand(n, -1)  # (2, 275)
    dist = torch.where(grid_x <= 0.05, 0.32, 2.32).to(torch.float32)
    near_x = torch.zeros(n)
    far_x = torch.full((n,), 0.9)

    # +0.10 m shift (+1 cell) vs -0.10 m shift (-1 cell)
    shift = torch.tensor([0.10, -0.10], dtype=torch.float32)
    hg_shifted, unc_shifted = apply_fused_map_synthesis(
        dist, grid_x, near_x, far_x, cfg, max_distance=5.0, edge_shift_x_m=shift
    )
    assert hg_shifted.shape == (n, 275)
    assert unc_shifted.shape == (n, 275)
    assert torch.all((hg_shifted >= 0.0) & (hg_shifted <= 1.0))
    assert torch.all((unc_shifted >= 0.0) & (unc_shifted <= 1.0))

    # Inspect row 0 across the 25 x-columns: column 12 was near (0.32/5=0.064), column 13 was pit (2.32/5=0.464)
    row_plus = hg_shifted[0].view(11, 25)[0]
    row_minus = hg_shifted[1].view(11, 25)[0]
    # Shifting +0.10 m pulls col 13 (pit) into col 12; shifting -0.10 m pulls col 12 (near) into col 13
    assert row_plus[12].item() > 0.40
    assert row_minus[13].item() < 0.10


def test_runup_parkour_edge_shift_and_spawn_before_edge():
    from dogbird_training.tasks.runup_parkour import runup_parkour_env_cfg

    train_cfg = runup_parkour_env_cfg(play=False)
    play_cfg = runup_parkour_env_cfg(play=True)
    assert train_cfg.commands["jump"].spawn_before_edge == pytest.approx(2.2, abs=1e-6)
    assert train_cfg.commands["jump"].takeoff_length == pytest.approx(4.0, abs=1e-6)
    assert train_cfg.observations["actor"].terms["height_grid"].params["edge_shift_x_range"] == (-0.10, 0.10)
    assert "edge_shift_x_range" not in play_cfg.observations["actor"].terms["height_grid"].params
    subs = train_cfg.scene.terrain.terrain_generator.sub_terrains
    assert all(sub.takeoff_roughness_range[1] >= 0.015 for sub in subs.values())

