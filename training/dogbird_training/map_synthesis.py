"""Calibrated fused-map observation synthesizer for Plan 5 rough-landing training.

Matches C++ PolicyRunner::sample_height_grid's exact 596-float ABI:
- hgrid: (sz - elev) / max_distance in [0, 1]; 1.0 for missing/out-of-range cells
- unc:   clamp(sqrt(var), 0.0, 1.0) for valid cells; 1.0 for missing/out-of-range cells
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import yaml

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parents[2] / "config" / "map_synthesis_calibration.yaml"


@dataclass
class MapSynthesisCfg:
    dog_sigma_m: float = 0.025
    bird_sigma_m: float = 0.015
    cliff_smear_width_m: float = 0.10
    cliff_smear_bias_m: float = -0.12
    cliff_smear_std_m: float = 0.20
    hole_rate_near: float = 0.02
    hole_rate_landing: float = 0.03
    min_training_hole_rate: float = 0.01
    gap_hole_rate: float = 0.10
    var_floor: float = 0.0001
    var_ceil: float = 0.0005
    freeze_pose_xy_std_m: float = 0.03
    freeze_pose_z_std_m: float = 0.015
    freeze_pose_yaw_std_rad: float = 0.03


def load_map_synthesis_cfg(path: Path | str | None = None) -> MapSynthesisCfg:
    p = Path(path) if path is not None else DEFAULT_CALIBRATION_PATH
    if not p.is_file():
        return MapSynthesisCfg()
    raw = yaml.safe_load(p.read_text()) or {}
    cfg = MapSynthesisCfg()
    for field_name in cfg.__dataclass_fields__:
        if field_name in raw and raw[field_name] is not None:
            setattr(cfg, field_name, float(raw[field_name]))
    return cfg


def apply_fused_map_synthesis(
    distances: torch.Tensor,
    ray_world_x: torch.Tensor,
    near_edge_x: torch.Tensor,
    far_edge_x: torch.Tensor,
    cfg: MapSynthesisCfg,
    max_distance: float = 5.0,
    freeze_dz: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthesize noisy, cliff-smeared, partially occluded fused height grid + uncertainty.

    Args:
        distances: (N, R) raw downward ray distances in metres (<0 or >=max_distance means miss).
        ray_world_x: (N, R) world x-coordinates of each ray.
        near_edge_x: (N,) world x of near cliff edge.
        far_edge_x: (N,) world x of far cliff edge.
        cfg: calibrated noise/smear/hole parameters.
        max_distance: ray-cast max distance (5.0 m).
        freeze_dz: optional (N,) per-episode vertical map-freeze offset (m).
        generator: optional torch.Generator for deterministic testing.

    Returns:
        (hgrid, unc) each of shape (N, R), float32, in [0.0, 1.0].
    """
    dev = distances.device
    dtype = torch.float32
    dist = distances.to(dtype=dtype)
    rx = ray_world_x.to(device=dev, dtype=dtype)
    nx = near_edge_x.to(device=dev, dtype=dtype).unsqueeze(-1)
    fx = far_edge_x.to(device=dev, dtype=dtype).unsqueeze(-1)
    shape = dist.shape
    n = shape[0]

    def _randn(s):
        return torch.randn(s, device=dev, dtype=dtype, generator=generator)

    def _rand(s):
        return torch.rand(s, device=dev, dtype=dtype, generator=generator)

    raw_missing = (dist < 0.0) | (dist >= max_distance) | (~torch.isfinite(dist))

    is_near = rx <= (nx + 0.05)
    is_far = rx >= (fx - 0.05)
    in_gap = (~is_near) & (~is_far)

    # Cap interior Dog sigma at 0.035 m so near-edge cliff outliers don't double-count with cliff_smear.
    dog_sig = min(cfg.dog_sigma_m, 0.035)
    bird_sig = cfg.bird_sigma_m
    base_sigma = torch.where(is_near, dog_sig, torch.where(is_far, bird_sig, max(dog_sig, bird_sig)))

    # Per-cell elevation noise (m).
    elev_noise = _randn(shape) * base_sigma

    # Per-episode vertical freeze offset (m).
    if freeze_dz is None:
        dz = _randn((n, 1)) * cfg.freeze_pose_z_std_m
    else:
        dz = freeze_dz.to(device=dev, dtype=dtype).reshape(n, 1)
    elev_noise = elev_noise + dz

    # Cliff-wall boundary smearing (both near and far cliff edges).
    if cfg.cliff_smear_width_m > 0.0:
        cliff_mask = (torch.abs(rx - nx) <= cfg.cliff_smear_width_m) | (
            torch.abs(rx - fx) <= cfg.cliff_smear_width_m
        )
        smear = cfg.cliff_smear_bias_m + _randn(shape) * cfg.cliff_smear_std_m
        # Smearing pulls cliff-edge elevation downward (rarely upward by more than 2 cm).
        smear = smear.clamp(min=-0.65, max=0.02)
        elev_noise = torch.where(cliff_mask, elev_noise + smear, elev_noise)
    else:
        cliff_mask = torch.zeros(shape, dtype=torch.bool, device=dev)

    # dist = sz - elev -> adding elev_noise to elev subtracts elev_noise from dist.
    # Match C++ PolicyRunner::sample_height_grid: out-of-range (< 0 or > max_distance) -> hgrid = 1.0.
    dist_noisy = dist - elev_noise
    out_of_range = (dist_noisy < 0.0) | (dist_noisy > max_distance)
    hgrid = torch.where(out_of_range, torch.ones_like(dist_noisy), dist_noisy / max_distance)

    # Reported per-cell uncertainty matching PolicyRunner: clamp(sqrt(var), 0.0, 1.0).
    sig_lo = math.sqrt(max(1e-6, cfg.var_floor))
    sig_hi = math.sqrt(max(cfg.var_floor, cfg.var_ceil))
    unc = sig_lo + _rand(shape) * max(0.0, sig_hi - sig_lo)
    unc = torch.where(cliff_mask, (unc * 2.5).clamp(0.0, 0.5), unc)

    # Random dropout holes (matching real occluded/missing cells -> hgrid=1.0, unc=1.0).
    p_near = max(cfg.hole_rate_near, cfg.min_training_hole_rate)
    p_land = max(cfg.hole_rate_landing, cfg.min_training_hole_rate)
    p_hole = torch.where(is_near, p_near, torch.where(is_far, p_land, cfg.gap_hole_rate))
    hole_mask = raw_missing | (_rand(shape) < p_hole)

    hgrid = torch.where(hole_mask, torch.ones_like(hgrid), hgrid).clamp(0.0, 1.0)
    unc = torch.where(hole_mask, torch.ones_like(unc), unc).clamp(0.0, 1.0)
    return hgrid, unc


def make_cpu_map_noise_fn(
    cfg: MapSynthesisCfg,
    near_edge_x: float,
    far_edge_x: float,
    seed: int = 0,
    max_distance: float = 5.0,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Create a CpuJumpRunner map_noise_fn applying calibrated synthesis on CPU."""
    gen = torch.Generator().manual_seed(seed)
    nx_t = torch.tensor([near_edge_x], dtype=torch.float32)
    fx_t = torch.tensor([far_edge_x], dtype=torch.float32)
    dz_t = torch.randn((1,), dtype=torch.float32, generator=gen) * cfg.freeze_pose_z_std_m

    def _fn(hgrid_norm: np.ndarray, world_x: np.ndarray, world_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        del world_y
        dist = torch.from_numpy(hgrid_norm.astype(np.float32) * max_distance).unsqueeze(0)
        rx = torch.from_numpy(world_x.astype(np.float32)).unsqueeze(0)
        hg, unc = apply_fused_map_synthesis(
            dist, rx, nx_t, fx_t, cfg, max_distance=max_distance, freeze_dz=dz_t, generator=gen
        )
        return hg[0].numpy(), unc[0].numpy()

    return _fn
