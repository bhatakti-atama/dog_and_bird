"""Gap-and-drop sub-terrain: take-off platform, pit, and a lower, uneven landing.

Geometry contract (local sub-terrain frame, x along the jump direction):
- take-off top at z = 0 for x in [0, takeoff_length];
- gap for x in (takeoff_length, takeoff_length + w), floor at z = -pit_depth;
- landing from x = takeoff_length + w to size[0], made of foothold_cell boxes whose tops
  lie in [-drop - r, -drop + r] and which reach down to -pit_depth (no holes underneath);
- optional lip: the landing's first column is one box whose top is -drop + far_lip_height,
  which must stay below the take-off top (drop-down landings only);
- a flat landing (roughness 0, no lip) is one box, since geom count drives GPU memory;
- flat_patches["far_edge"] is the point (x_land, size_y / 2, -drop): mjlab's generator turns
  it into world coordinates per sub-terrain, as terrain.flat_patches["far_edge"][row, col, 0].

All geometry is box geoms, so MuJoCo Warp and CPU MuJoCo collide with it identically.
All randomness comes from the rng argument, so the same seed gives the same terrain.
"""

from __future__ import annotations

import math
import struct
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import (
    FlatPatchSamplingCfg,
    SubTerrainCfg,
    TerrainGeometry,
    TerrainOutput,
)

_TAKEOFF_RGBA = (0.55, 0.55, 0.55, 1.0)
_PIT_RGBA = (0.15, 0.15, 0.15, 1.0)
_LIP_RGBA = (0.80, 0.45, 0.25, 1.0)
_PIT_FLOOR_THICKNESS = 0.1


def _lerp(lo_hi: tuple[float, float], t: float) -> float:
    lo, hi = lo_hi
    return lo + t * (hi - lo)


def _landing_rgba(t: float) -> tuple[float, float, float, float]:
    """Blue ramp by relative landing height, t in [0, 1] (low to high)."""
    t = min(max(t, 0.0), 1.0)
    return (0.20 + 0.3 * t, 0.45 + 0.3 * t, 0.95, 1.0)


def _takeoff_rgba(t: float) -> tuple[float, float, float, float]:
    """Warm sandstone ramp for rough takeoff cells, t in [0, 1]."""
    t = min(max(t, 0.0), 1.0)
    return (0.46 + 0.14 * t, 0.43 + 0.13 * t, 0.39 + 0.11 * t, 1.0)


def _step_up_rgba(t: float) -> tuple[float, float, float, float]:
    """Terracotta/amber ramp for elevated step-up ledge cells, t in [0, 1]."""
    t = min(max(t, 0.0), 1.0)
    return (0.68 + 0.20 * t, 0.42 + 0.16 * t, 0.24 + 0.10 * t, 1.0)


def _add_box_geom(
    body,
    geoms: list[TerrainGeometry],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_top: float,
    z_bottom: float,
    rgba: tuple[float, float, float, float],
) -> None:
    g = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[(x1 - x0) / 2, (y1 - y0) / 2, (z_top - z_bottom) / 2],
        pos=[(x0 + x1) / 2, (y0 + y1) / 2, (z_top + z_bottom) / 2],
        rgba=rgba,
    )
    geoms.append(TerrainGeometry(geom=g, color=rgba))


def _add_takeoff_platform(
    body,
    geoms: list[TerrainGeometry],
    takeoff_length: float,
    size_y: float,
    pit_depth: float,
    takeoff_r: float,
    cell: float,
    patch_size: tuple[float, float] | None,
    rng: np.random.Generator,
) -> None:
    """Add flat or rough take-off platform covering x in [0, takeoff_length], y in [0, size_y]."""
    if takeoff_r <= 0.0:
        _add_box_geom(body, geoms, 0.0, takeoff_length, 0.0, size_y, 0.0, -pit_depth, _TAKEOFF_RGBA)
        return

    eps = 1e-6
    if patch_size is not None:
        rx, ry = patch_size
        x_r0 = max(0.0, takeoff_length - rx)
        y_r0 = max(0.0, 0.5 * size_y - 0.5 * ry)
        y_r1 = min(size_y, 0.5 * size_y + 0.5 * ry)
    else:
        x_r0, y_r0, y_r1 = 0.0, 0.0, size_y

    # Outer flat apron boxes around the rough takeoff patch.
    if x_r0 > 1e-6:
        _add_box_geom(body, geoms, 0.0, x_r0 + eps, 0.0, size_y, 0.0, -pit_depth, _TAKEOFF_RGBA)
    if y_r0 > 1e-6:
        _add_box_geom(body, geoms, x_r0 - eps, takeoff_length, 0.0, y_r0 + eps, 0.0, -pit_depth, _TAKEOFF_RGBA)
    if y_r1 < size_y - 1e-6:
        _add_box_geom(body, geoms, x_r0 - eps, takeoff_length, y_r1 - eps, size_y, 0.0, -pit_depth, _TAKEOFF_RGBA)

    nx = math.ceil((takeoff_length - x_r0) / cell - 1e-9)
    ny = math.ceil((y_r1 - y_r0) / cell - 1e-9)
    offsets = rng.uniform(-takeoff_r, takeoff_r, size=(nx, ny))
    for ix in range(nx):
        x0 = x_r0 + ix * cell
        x1 = min(x0 + cell, takeoff_length)
        for iy in range(ny):
            y0 = y_r0 + iy * cell
            y1 = min(y0 + cell, y_r1)
            top = float(offsets[ix, iy])
            t = (offsets[ix, iy] + takeoff_r) / (2 * takeoff_r)
            _add_box_geom(body, geoms, x0 - eps, x1 + eps, y0 - eps, y1 + eps, top, -pit_depth, _takeoff_rgba(t))


@dataclass(kw_only=True)
class GapDropTerrainCfg(SubTerrainCfg):
    """A standing-jump gap onto a lower, uneven landing. Lengths in metres.

    Each *_range is interpolated by difficulty from index 0 to index 1.
    """

    size: tuple[float, float] = (8.0, 4.0)
    takeoff_length: float = 3.0
    gap_width_range: tuple[float, float] = (0.10, 0.80)
    drop_range: tuple[float, float] = (0.05, 0.40)
    """How far the landing top sits below the take-off top."""
    roughness_range: tuple[float, float] = (0.0, 0.08)
    """Maximum +/- deviation of landing cell tops."""
    foothold_cell: float = 0.20
    """Edge length of the square landing cells. 20 cm, not 10 cm: 10 cm cells (~11k boxes in a
    6-row strip) capped training at 512 envs and made MuJoCo Warp's ray-cast sensor crash
    intermittently. See training/experiments/gpu_memory/README.md."""
    pit_depth: float = 2.0
    far_lip_height: float = 0.0
    """Height of a lip at the landing's near edge, above the nominal landing top."""
    clamp_far_lip_to_drop: bool = False
    """If True, clamp far_lip_height strictly below drop when drop_mode='random'."""
    clamp_roughness_to_drop: bool = False
    """If True, clamp roughness strictly below drop when drop_mode='random'."""
    rubble_patch_size: tuple[float, float] | None = None
    """Optional (length_x, width_y) active rubble patch starting at x_land, centred on size_y/2.
    When set, only this landing zone is subdivided into foothold_cell boxes and the unused outer
    apron is 3 flat boxes, cutting terrain geom count ~5x for GPU VRAM efficiency."""
    takeoff_roughness_range: tuple[float, float] = (0.0, 0.0)
    """Optional +/- height deviation on the take-off platform (0.0 = flat box)."""
    takeoff_rubble_patch_size: tuple[float, float] | None = None
    """Optional (length_x, width_y) active rough patch ending at takeoff_length, centred on size_y/2."""
    drop_mode: Literal["difficulty", "random"] = "difficulty"
    """"difficulty": drop interpolated by difficulty. "random": drawn uniformly from drop_range
    with rng, so a curriculum over difficulty raises the gap width alone."""
    random_drop_max_by_difficulty: tuple[float, float] | None = None
    """With drop_mode="random": the drop's upper bound, interpolated by difficulty, so the
    curriculum's first levels have small drops too. None: the upper bound is drop_range[1]."""
    min_landing_length: float = 3.0
    """Least landing length past the far edge; robots must never reach the next patch."""
    flat_patch_sampling: dict[str, FlatPatchSamplingCfg] | None = field(
        default_factory=lambda: {"far_edge": FlatPatchSamplingCfg(num_patches=1)}
    )
    """Declares the far_edge marker so mjlab's generator allocates it. Not sampled: the
    function returns the point itself."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        size_x, size_y = self.size
        w = _lerp(self.gap_width_range, difficulty)
        r = _lerp(self.roughness_range, difficulty)
        x_land = self.takeoff_length + w
        if not (w > 0 and x_land < size_x):
            raise ValueError(f"gap width {w} leaves no landing in a {size_x} m terrain")
        if size_x - x_land < self.min_landing_length:
            raise ValueError(
                f"landing length {size_x - x_land:.3f} m is below min_landing_length "
                f"{self.min_landing_length} m"
            )
        if self.drop_mode == "random":
            hi = self.drop_range[1]
            if self.random_drop_max_by_difficulty is not None:
                hi = min(hi, _lerp(self.random_drop_max_by_difficulty, difficulty))
            drop = float(rng.uniform(self.drop_range[0], hi))
        else:
            drop = _lerp(self.drop_range, difficulty)
        if self.clamp_roughness_to_drop and r >= drop:
            r = max(0.0, drop - 0.01)
        lip_h = self.far_lip_height
        if self.clamp_far_lip_to_drop and lip_h >= drop:
            lip_h = max(0.0, drop - 0.02)
        if not (0 < drop - r and drop + r < self.pit_depth):
            raise ValueError(f"landing band [-{drop + r}, -{drop - r}] must lie in (-pit_depth, 0)")
        if lip_h >= drop:
            raise ValueError(
                f"far lip top {-drop + lip_h:+.3f} m must stay below the take-off top"
            )

        geoms: list[TerrainGeometry] = []

        def add_box(x0, x1, y0, y1, z_top, z_bottom, rgba):
            g = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[(x1 - x0) / 2, (y1 - y0) / 2, (z_top - z_bottom) / 2],
                pos=[(x0 + x1) / 2, (y0 + y1) / 2, (z_top + z_bottom) / 2],
                rgba=rgba,
            )
            geoms.append(TerrainGeometry(geom=g, color=rgba))

        # Take-off platform, solid down to the pit floor (flat or rough).
        takeoff_r = _lerp(self.takeoff_roughness_range, difficulty)
        _add_takeoff_platform(
            body,
            geoms,
            self.takeoff_length,
            size_y,
            self.pit_depth,
            takeoff_r,
            self.foothold_cell,
            self.takeoff_rubble_patch_size,
            rng,
        )
        # Pit floor under the gap.
        add_box(self.takeoff_length, x_land, 0.0, size_y,
                -self.pit_depth, -self.pit_depth - _PIT_FLOOR_THICKNESS, _PIT_RGBA)

        origin = np.array([self.takeoff_length - 0.5, size_y / 2, 0.0])
        far_edge = {"far_edge": np.array([[x_land, size_y / 2, -drop]])}

        if r == 0 and lip_h == 0:
            add_box(x_land, size_x, 0.0, size_y, -drop, -self.pit_depth, _landing_rgba(0.5))
            return TerrainOutput(origin=origin, geometries=geoms, flat_patches=far_edge)

        # Landing grid. Optionally restrict fine rubble cells to rubble_patch_size around the landing.
        cell = self.foothold_cell
        eps = 1e-6
        if self.rubble_patch_size is not None:
            rx, ry = self.rubble_patch_size
            x_r1 = min(size_x, x_land + rx)
            y_r0 = max(0.0, 0.5 * size_y - 0.5 * ry)
            y_r1 = min(size_y, 0.5 * size_y + 0.5 * ry)
        else:
            x_r1, y_r0, y_r1 = size_x, 0.0, size_y

        # Outer flat apron boxes (if rubble_patch_size < full landing).
        if x_r1 < size_x - 1e-6:
            add_box(x_r1 - eps, size_x, 0.0, size_y, -drop, -self.pit_depth, _landing_rgba(0.5))
        if y_r0 > 1e-6:
            add_box(x_land, x_r1 + eps, 0.0, y_r0 + eps, -drop, -self.pit_depth, _landing_rgba(0.5))
        if y_r1 < size_y - 1e-6:
            add_box(x_land, x_r1 + eps, y_r1 - eps, size_y, -drop, -self.pit_depth, _landing_rgba(0.5))

        nx = math.ceil((x_r1 - x_land) / cell - 1e-9)
        ny = math.ceil((y_r1 - y_r0) / cell - 1e-9)
        offsets = rng.uniform(-r, r, size=(nx, ny)) if r > 0 else np.zeros((nx, ny))
        first_ix = 0
        if lip_h > 0:
            add_box(x_land, min(x_land + cell, x_r1), y_r0, y_r1,
                    -drop + lip_h, -self.pit_depth, _LIP_RGBA)
            first_ix = 1
        # Overlap neighbouring landing cells by 1e-6 m so vertical Warp rays never slip through seams.
        for ix in range(first_ix, nx):
            x0 = x_land + ix * cell
            x1 = min(x0 + cell, x_r1)
            for iy in range(ny):
                y0 = y_r0 + iy * cell
                y1 = min(y0 + cell, y_r1)
                top = -drop + float(offsets[ix, iy])
                t = 0.5 if r == 0 else (offsets[ix, iy] + r) / (2 * r)
                add_box(x0 - eps, x1 + eps, y0 - eps, y1 + eps, top, -self.pit_depth, _landing_rgba(t))

        return TerrainOutput(origin=origin, geometries=geoms, flat_patches=far_edge)


@dataclass(kw_only=True)
class FlatJumpTerrainCfg(SubTerrainCfg):
    """Flat ground for learning to jump before any gap exists (Plan 2 Revision 1).

    One box, top at z = 0, with the gap terrain's spawn origin. Its far_edge marker sits where a
    gap of `virtual_gap_range` (interpolated by difficulty) would end, so the distance stage can
    reuse the gap stage's target and landing logic with nothing to fall into.
    """

    size: tuple[float, float] = (8.0, 4.0)
    takeoff_length: float = 3.0
    virtual_gap_range: tuple[float, float] = (0.0, 1.5)
    thickness: float = 1.0
    flat_patch_sampling: dict[str, FlatPatchSamplingCfg] | None = field(
        default_factory=lambda: {"far_edge": FlatPatchSamplingCfg(num_patches=1)}
    )

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del rng
        size_x, size_y = self.size
        w = _lerp(self.virtual_gap_range, difficulty)
        if not (0 <= w and self.takeoff_length + w < size_x):
            raise ValueError(f"virtual gap {w} must lie on the {size_x} m terrain")
        rgba = _TAKEOFF_RGBA
        g = spec.body("terrain").add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[size_x / 2, size_y / 2, self.thickness / 2],
            pos=[size_x / 2, size_y / 2, -self.thickness / 2],
            rgba=rgba,
        )
        return TerrainOutput(
            origin=np.array([self.takeoff_length - 0.5, size_y / 2, 0.0]),
            geometries=[TerrainGeometry(geom=g, color=rgba)],
            flat_patches={"far_edge": np.array([[self.takeoff_length + w, size_y / 2, 0.0]])},
        )


@dataclass(kw_only=True)
class StepUpLedgeTerrainCfg(SubTerrainCfg):
    """A standing step-up ledge (optional narrow gap + upward riser onto a rough elevated terrace).

    Geometry contract (local sub-terrain frame, x along jump direction):
    - take-off platform for x in [0, takeoff_length] around z = 0 (flat or rough);
    - optional narrow pit for x in (takeoff_length, takeoff_length + w) if w > 0;
    - elevated landing for x in [takeoff_length + w, size_x] at z = +rise +/- roughness,
      solid down to -pit_depth (so no hollow underside);
    - flat_patches["far_edge"] is (takeoff_length + w, size_y / 2, +rise).
    """

    size: tuple[float, float] = (8.0, 4.0)
    takeoff_length: float = 3.0
    gap_width_range: tuple[float, float] = (0.0, 0.0)
    rise_range: tuple[float, float] = (0.15, 0.30)
    rise_mode: Literal["difficulty", "random"] = "difficulty"
    roughness_range: tuple[float, float] = (0.0, 0.04)
    takeoff_roughness_range: tuple[float, float] = (0.0, 0.02)
    foothold_cell: float = 0.20
    pit_depth: float = 2.0
    rubble_patch_size: tuple[float, float] | None = (1.8, 1.8)
    takeoff_rubble_patch_size: tuple[float, float] | None = (1.8, 1.8)
    min_landing_length: float = 3.0
    flat_patch_sampling: dict[str, FlatPatchSamplingCfg] | None = field(
        default_factory=lambda: {"far_edge": FlatPatchSamplingCfg(num_patches=1)}
    )

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        size_x, size_y = self.size
        w = _lerp(self.gap_width_range, difficulty)
        r = _lerp(self.roughness_range, difficulty)
        takeoff_r = _lerp(self.takeoff_roughness_range, difficulty)
        rise = (
            float(rng.uniform(self.rise_range[0], self.rise_range[1]))
            if self.rise_mode == "random"
            else _lerp(self.rise_range, difficulty)
        )
        x_land = self.takeoff_length + w
        if not (w >= 0.0 and x_land < size_x):
            raise ValueError(f"gap width {w} leaves no landing in a {size_x} m terrain")
        if size_x - x_land < self.min_landing_length:
            raise ValueError(
                f"landing length {size_x - x_land:.3f} m is below min_landing_length {self.min_landing_length} m"
            )
        if rise - r <= takeoff_r:
            raise ValueError(
                f"step-up landing band [{rise - r:.3f}, {rise + r:.3f}] must sit strictly above takeoff_r={takeoff_r:.3f}"
            )

        geoms: list[TerrainGeometry] = []
        _add_takeoff_platform(
            body,
            geoms,
            self.takeoff_length,
            size_y,
            self.pit_depth,
            takeoff_r,
            self.foothold_cell,
            self.takeoff_rubble_patch_size,
            rng,
        )
        if w > 1e-6:
            _add_box_geom(
                body,
                geoms,
                self.takeoff_length,
                x_land,
                0.0,
                size_y,
                -self.pit_depth,
                -self.pit_depth - _PIT_FLOOR_THICKNESS,
                _PIT_RGBA,
            )

        origin = np.array([self.takeoff_length - 0.5, size_y / 2, 0.0])
        far_edge = {"far_edge": np.array([[x_land, size_y / 2, rise]])}

        if r <= 0.0:
            _add_box_geom(body, geoms, x_land, size_x, 0.0, size_y, rise, -self.pit_depth, _step_up_rgba(0.5))
            return TerrainOutput(origin=origin, geometries=geoms, flat_patches=far_edge)

        cell = self.foothold_cell
        eps = 1e-6
        if self.rubble_patch_size is not None:
            rx, ry = self.rubble_patch_size
            x_r1 = min(size_x, x_land + rx)
            y_r0 = max(0.0, 0.5 * size_y - 0.5 * ry)
            y_r1 = min(size_y, 0.5 * size_y + 0.5 * ry)
        else:
            x_r1, y_r0, y_r1 = size_x, 0.0, size_y

        if x_r1 < size_x - 1e-6:
            _add_box_geom(body, geoms, x_r1 - eps, size_x, 0.0, size_y, rise, -self.pit_depth, _step_up_rgba(0.5))
        if y_r0 > 1e-6:
            _add_box_geom(body, geoms, x_land, x_r1 + eps, 0.0, y_r0 + eps, rise, -self.pit_depth, _step_up_rgba(0.5))
        if y_r1 < size_y - 1e-6:
            _add_box_geom(body, geoms, x_land, x_r1 + eps, y_r1 - eps, size_y, rise, -self.pit_depth, _step_up_rgba(0.5))

        nx = math.ceil((x_r1 - x_land) / cell - 1e-9)
        ny = math.ceil((y_r1 - y_r0) / cell - 1e-9)
        offsets = rng.uniform(-r, r, size=(nx, ny))
        for ix in range(nx):
            x0 = x_land + ix * cell
            x1 = min(x0 + cell, x_r1)
            for iy in range(ny):
                y0 = y_r0 + iy * cell
                y1 = min(y0 + cell, y_r1)
                top = rise + float(offsets[ix, iy])
                t = (offsets[ix, iy] + r) / (2 * r)
                _add_box_geom(body, geoms, x0 - eps, x1 + eps, y0 - eps, y1 + eps, top, -self.pit_depth, _step_up_rgba(t))

        return TerrainOutput(origin=origin, geometries=geoms, flat_patches=far_edge)



@dataclass(kw_only=True)
class NarrowBeamTerrainCfg(SubTerrainCfg):
    """A narrow elevated beam bridging two platforms over a pit (Plan 9 / Stage 7).

    Geometry contract (local sub-terrain frame, x along travel direction):
    - start platform for x in [0, start_platform_length], full width size_y, z = 0;
    - narrow beam for x in [start_platform_length, x_end], centred on y = size_y / 2,
      width interpolated by beam_width_range (e.g. 0.50 m -> 0.25 m);
    - pit floor under [start_platform_length, x_end] at z = -pit_depth;
    - end platform for x in [x_end, size_x], full width size_y, z = 0;
    - flat_patches["far_edge"] is (x_end, size_y / 2, 0.0).
    """

    size: tuple[float, float] = (10.0, 4.0)
    start_platform_length: float = 2.5
    beam_length_range: tuple[float, float] = (1.5, 3.5)
    beam_width_range: tuple[float, float] = (0.50, 0.25)
    beam_roughness_range: tuple[float, float] = (0.0, 0.02)
    foothold_cell: float = 0.20
    pit_depth: float = 1.5
    min_end_length: float = 2.5
    flat_patch_sampling: dict[str, FlatPatchSamplingCfg] | None = field(
        default_factory=lambda: {"far_edge": FlatPatchSamplingCfg(num_patches=1)}
    )

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        size_x, size_y = self.size
        beam_len = _lerp(self.beam_length_range, difficulty)
        beam_w = _lerp(self.beam_width_range, difficulty)
        r = _lerp(self.beam_roughness_range, difficulty)
        x_start = self.start_platform_length
        x_end = x_start + beam_len
        if beam_len <= 0.0 or beam_w <= 0.05 or x_end >= size_x:
            raise ValueError(f"invalid beam geometry: len={beam_len}, width={beam_w}, size_x={size_x}")
        if size_x - x_end < self.min_end_length:
            raise ValueError(
                f"end platform length {size_x - x_end:.3f} m < min_end_length {self.min_end_length} m"
            )

        geoms: list[TerrainGeometry] = []
        _add_box_geom(body, geoms, 0.0, x_start, 0.0, size_y, 0.0, -self.pit_depth, _TAKEOFF_RGBA)
        _add_box_geom(body, geoms, x_end, size_x, 0.0, size_y, 0.0, -self.pit_depth, _TAKEOFF_RGBA)
        _add_box_geom(
            body,
            geoms,
            x_start,
            x_end,
            0.0,
            size_y,
            -self.pit_depth,
            -self.pit_depth - _PIT_FLOOR_THICKNESS,
            _PIT_RGBA,
        )

        y0 = 0.5 * size_y - 0.5 * beam_w
        y1 = 0.5 * size_y + 0.5 * beam_w
        eps = 1e-6
        if r <= 0.0:
            _add_box_geom(body, geoms, x_start - eps, x_end + eps, y0, y1, 0.0, -self.pit_depth, _step_up_rgba(0.5))
        else:
            nx = math.ceil(beam_len / self.foothold_cell - 1e-9)
            offsets = rng.uniform(-r, r, size=(nx,))
            for ix in range(nx):
                bx0 = x_start + ix * self.foothold_cell
                bx1 = min(bx0 + self.foothold_cell, x_end)
                top = float(offsets[ix])
                t = (top + r) / (2.0 * r)
                _add_box_geom(
                    body,
                    geoms,
                    bx0 - eps,
                    bx1 + eps,
                    y0,
                    y1,
                    top,
                    -self.pit_depth,
                    _step_up_rgba(t),
                )

        origin = np.array([x_start - 1.0, size_y / 2, 0.0])
        far_edge = {"far_edge": np.array([[x_end, size_y / 2, 0.0]])}
        return TerrainOutput(origin=origin, geometries=geoms, flat_patches=far_edge)


@dataclass(kw_only=True)
class RunUpGapTerrainCfg(SubTerrainCfg):
    """Dynamic run-up parkour gap / hurdle / high step-up terrain (Plan 9 / Stage 7).

    Supports:
    - Long approach runway (default 4.0 m) so Go2 can accelerate to 1.5–2.5 m/s before take-off;
    - Wide gaps (0.50–1.20 m) with signed landing elevation delta_z (-0.40 m drop to +0.45 m step-up);
    - Optional far-side occluder hurdle lip (up to +0.14 m above max(0.0, delta_z)) at x_land.
    """

    size: tuple[float, float] = (10.0, 4.0)
    runway_length: float = 4.0
    spawn_before_edge: float = 2.2
    gap_width_range: tuple[float, float] = (0.50, 1.20)
    delta_z_range: tuple[float, float] = (-0.40, 0.45)
    delta_z_mode: Literal["difficulty", "random"] = "random"
    roughness_range: tuple[float, float] = (0.0, 0.04)
    takeoff_roughness_range: tuple[float, float] = (0.0, 0.02)
    far_hurdle_height_range: tuple[float, float] = (0.0, 0.14)
    hurdle_prob: float = 0.5
    foothold_cell: float = 0.20
    pit_depth: float = 2.0
    rubble_patch_size: tuple[float, float] | None = (1.8, 1.8)
    takeoff_rubble_patch_size: tuple[float, float] | None = (2.2, 1.8)
    min_landing_length: float = 3.0
    flat_patch_sampling: dict[str, FlatPatchSamplingCfg] | None = field(
        default_factory=lambda: {"far_edge": FlatPatchSamplingCfg(num_patches=1)}
    )

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        size_x, size_y = self.size
        w = _lerp(self.gap_width_range, difficulty)
        r = _lerp(self.roughness_range, difficulty)
        takeoff_r = _lerp(self.takeoff_roughness_range, difficulty)
        if self.delta_z_mode == "random":
            delta_z = float(rng.uniform(self.delta_z_range[0], self.delta_z_range[1]))
        else:
            delta_z = _lerp(self.delta_z_range, difficulty)

        hurdle_h_max = _lerp(self.far_hurdle_height_range, difficulty)
        if hurdle_h_max > 0.0 and (
            self.far_hurdle_height_range[0] == self.far_hurdle_height_range[1]
            or float(rng.uniform(0.0, 1.0)) < self.hurdle_prob
        ):
            hurdle_h = hurdle_h_max
        else:
            hurdle_h = 0.0

        x_land = self.runway_length + w
        if not (w >= 0.0 and x_land < size_x):
            raise ValueError(f"gap width {w} leaves no landing in a {size_x} m terrain")
        if size_x - x_land < self.min_landing_length:
            raise ValueError(
                f"landing length {size_x - x_land:.3f} m < min_landing_length {self.min_landing_length} m"
            )
        if delta_z - r <= -self.pit_depth:
            raise ValueError(f"landing z={delta_z} - r={r} reaches pit_depth={self.pit_depth}")

        geoms: list[TerrainGeometry] = []
        _add_takeoff_platform(
            body,
            geoms,
            self.runway_length,
            size_y,
            self.pit_depth,
            takeoff_r,
            self.foothold_cell,
            self.takeoff_rubble_patch_size,
            rng,
        )
        if w > 1e-6:
            _add_box_geom(
                body,
                geoms,
                self.runway_length,
                x_land,
                0.0,
                size_y,
                -self.pit_depth,
                -self.pit_depth - _PIT_FLOOR_THICKNESS,
                _PIT_RGBA,
            )

        origin = np.array([self.runway_length - self.spawn_before_edge, size_y / 2, 0.0])
        far_edge = {"far_edge": np.array([[x_land, size_y / 2, delta_z]])}
        rgba_fn = _step_up_rgba if delta_z >= 0.0 else _landing_rgba

        if r <= 0.0 and hurdle_h <= 0.0:
            _add_box_geom(body, geoms, x_land, size_x, 0.0, size_y, delta_z, -self.pit_depth, rgba_fn(0.5))
            return TerrainOutput(origin=origin, geometries=geoms, flat_patches=far_edge)

        cell = self.foothold_cell
        eps = 1e-6
        if self.rubble_patch_size is not None:
            rx, ry = self.rubble_patch_size
            x_r1 = min(size_x, x_land + rx)
            y_r0 = max(0.0, 0.5 * size_y - 0.5 * ry)
            y_r1 = min(size_y, 0.5 * size_y + 0.5 * ry)
        else:
            x_r1, y_r0, y_r1 = size_x, 0.0, size_y

        if x_r1 < size_x - 1e-6:
            _add_box_geom(body, geoms, x_r1 - eps, size_x, 0.0, size_y, delta_z, -self.pit_depth, rgba_fn(0.5))
        if y_r0 > 1e-6:
            _add_box_geom(body, geoms, x_land, x_r1 + eps, 0.0, y_r0 + eps, delta_z, -self.pit_depth, rgba_fn(0.5))
        if y_r1 < size_y - 1e-6:
            _add_box_geom(body, geoms, x_land, x_r1 + eps, y_r1 - eps, size_y, delta_z, -self.pit_depth, rgba_fn(0.5))

        nx = math.ceil((x_r1 - x_land) / cell - 1e-9)
        ny = math.ceil((y_r1 - y_r0) / cell - 1e-9)
        offsets = rng.uniform(-r, r, size=(nx, ny)) if r > 0.0 else np.zeros((nx, ny))

        first_ix = 0
        if hurdle_h > 0.0:
            hurdle_top = max(0.0, delta_z) + hurdle_h
            _add_box_geom(
                body,
                geoms,
                x_land,
                min(x_land + cell, x_r1),
                y_r0,
                y_r1,
                hurdle_top,
                -self.pit_depth,
                _LIP_RGBA,
            )
            first_ix = 1

        for ix in range(first_ix, nx):
            x0 = x_land + ix * cell
            x1 = min(x0 + cell, x_r1)
            for iy in range(ny):
                y0 = y_r0 + iy * cell
                y1 = min(y0 + cell, y_r1)
                top = delta_z + float(offsets[ix, iy])
                t = 0.5 if r == 0.0 else (offsets[ix, iy] + r) / (2.0 * r)
                _add_box_geom(body, geoms, x0 - eps, x1 + eps, y0 - eps, y1 + eps, top, -self.pit_depth, rgba_fn(t))

        return TerrainOutput(origin=origin, geometries=geoms, flat_patches=far_edge)


@dataclass(kw_only=True)
class FallRecoveryTerrainCfg(SubTerrainCfg):
    """Flat-to-rough rubble patch for autonomous self-righting recovery (Plan 9 / Stage 7)."""

    size: tuple[float, float] = (6.0, 6.0)
    roughness_range: tuple[float, float] = (0.0, 0.06)
    foothold_cell: float = 0.20
    rubble_patch_size: tuple[float, float] | None = (2.4, 2.4)
    pit_depth: float = 1.0

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        size_x, size_y = self.size
        r = _lerp(self.roughness_range, difficulty)
        geoms: list[TerrainGeometry] = []
        origin = np.array([size_x / 2, size_y / 2, 0.0])

        if r <= 0.0:
            _add_box_geom(body, geoms, 0.0, size_x, 0.0, size_y, 0.0, -self.pit_depth, _TAKEOFF_RGBA)
            return TerrainOutput(origin=origin, geometries=geoms)

        eps = 1e-6
        cell = self.foothold_cell
        if self.rubble_patch_size is not None:
            rx, ry = self.rubble_patch_size
            x0_p = max(0.0, 0.5 * size_x - 0.5 * rx)
            x1_p = min(size_x, 0.5 * size_x + 0.5 * rx)
            y0_p = max(0.0, 0.5 * size_y - 0.5 * ry)
            y1_p = min(size_y, 0.5 * size_y + 0.5 * ry)
        else:
            x0_p, x1_p, y0_p, y1_p = 0.0, size_x, 0.0, size_y

        if x0_p > 1e-6:
            _add_box_geom(body, geoms, 0.0, x0_p + eps, 0.0, size_y, 0.0, -self.pit_depth, _TAKEOFF_RGBA)
        if x1_p < size_x - 1e-6:
            _add_box_geom(body, geoms, x1_p - eps, size_x, 0.0, size_y, 0.0, -self.pit_depth, _TAKEOFF_RGBA)
        if y0_p > 1e-6:
            _add_box_geom(body, geoms, x0_p - eps, x1_p + eps, 0.0, y0_p + eps, 0.0, -self.pit_depth, _TAKEOFF_RGBA)
        if y1_p < size_y - 1e-6:
            _add_box_geom(body, geoms, x0_p - eps, x1_p + eps, y1_p - eps, size_y, 0.0, -self.pit_depth, _TAKEOFF_RGBA)

        nx = math.ceil((x1_p - x0_p) / cell - 1e-9)
        ny = math.ceil((y1_p - y0_p) / cell - 1e-9)
        offsets = rng.uniform(-r, r, size=(nx, ny))
        for ix in range(nx):
            bx0 = x0_p + ix * cell
            bx1 = min(bx0 + cell, x1_p)
            for iy in range(ny):
                by0 = y0_p + iy * cell
                by1 = min(by0 + cell, y1_p)
                top = float(offsets[ix, iy])
                t = (top + r) / (2.0 * r)
                _add_box_geom(body, geoms, bx0 - eps, bx1 + eps, by0 - eps, by1 + eps, top, -self.pit_depth, _takeoff_rgba(t))

        return TerrainOutput(origin=origin, geometries=geoms)


BIOME_NAMES: tuple[str, ...] = ("desert_canyon", "alpine_scree", "urban_rubble")
BiomeName = Literal["desert_canyon", "alpine_scree", "urban_rubble"]

_BIOME_RGBA: dict[str, tuple[float, float, float, float]] = {
    "desert_canyon": (0.64, 0.48, 0.34, 1.0),
    "alpine_scree": (0.48, 0.51, 0.55, 1.0),
    "urban_rubble": (0.50, 0.50, 0.49, 1.0),
}


def write_hfield_bin(path: Path, normalized_grid: np.ndarray) -> Path:
    """Write a [0, 1] float32 (nrow, ncol) grid in MuJoCo's native binary <hfield> format.

    MuJoCo's custom binary hfield format is little-endian (int32 nrow, int32 ncol, float32[nrow*ncol])
    with row 0 at -Y and col 0 at -X, giving 0.0 mm quantization error (exact bit parity with
    in-memory MjSpec.userdata, unlike 8-bit/16-bit PNGs which MuJoCo downsamples to 8-bit).
    """
    arr = np.ascontiguousarray(normalized_grid, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (nrow, ncol) array, got shape {arr.shape}")
    nrow, ncol = arr.shape
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", int(nrow), int(ncol)))
        f.write(arr.astype("<f4").tobytes())
    return path


def _smooth_noise_2d(
    xs: np.ndarray,
    ys: np.ndarray,
    wavelength: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bilinear smoothstep value noise evaluated on a (nrow, ncol) meshgrid in [-1, 1]."""
    x_span = float(xs[-1] - xs[0])
    y_span = float(ys[-1] - ys[0])
    gx = max(2, int(math.ceil(x_span / wavelength)) + 2)
    gy = max(2, int(math.ceil(y_span / wavelength)) + 2)
    coarse = rng.uniform(-1.0, 1.0, size=(gy, gx))
    u = (xs - xs[0]) / wavelength
    v = (ys - ys[0]) / wavelength
    x0 = np.clip(np.floor(u).astype(int), 0, gx - 2)
    y0 = np.clip(np.floor(v).astype(int), 0, gy - 2)
    fx = u - x0
    fy = v - y0
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    c00 = coarse[np.ix_(y0, x0)]
    c10 = coarse[np.ix_(y0, x0 + 1)]
    c01 = coarse[np.ix_(y0 + 1, x0)]
    c11 = coarse[np.ix_(y0 + 1, x0 + 1)]
    top = c00 * (1.0 - sx[None, :]) + c10 * sx[None, :]
    bot = c01 * (1.0 - sx[None, :]) + c11 * sx[None, :]
    return top * (1.0 - sy[:, None]) + bot * sy[:, None]


def tiered_block_pyramid(
    nrow: int,
    ncol: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 3-tier hierarchical block-averaged height pyramid (4 cm -> 8 cm -> 16 cm).

    Tier 1 (4 cm, 1x1 cells): fine per-cell random offsets in [-1, 1].
    Tier 2 (8 cm, 2x2 cells): average of each 2x2 group of Tier-1 cells + fresh 8 cm block noise.
    Tier 3 (16 cm, 4x4 cells): average of each 2x2 group of Tier-2 blocks + fresh 16 cm block noise.
    All three arrays are upsampled back to `(nrow, ncol)` float32 in roughly [-1, 1].
    """
    # Tier 1: 4 cm cells
    t1 = rng.uniform(-1.0, 1.0, size=(nrow, ncol)).astype(np.float32)

    # Pad to multiples of 4 for exact 2x2 -> 2x2 block averaging
    pr = ((nrow + 3) // 4) * 4
    pc = ((ncol + 3) // 4) * 4
    t1_pad = np.pad(t1, ((0, pr - nrow), (0, pc - ncol)), mode="edge")

    # Tier 2: 8 cm blocks = average of 2x2 4 cm blocks + 8 cm randomness
    t1_avg2 = t1_pad.reshape(pr // 2, 2, pc // 2, 2).mean(axis=(1, 3))
    t2_coarse = 0.5 * t1_avg2 + 0.5 * rng.uniform(-1.0, 1.0, size=t1_avg2.shape).astype(np.float32)
    t2 = np.repeat(np.repeat(t2_coarse, 2, axis=0), 2, axis=1)[:nrow, :ncol]

    # Tier 3: 16 cm blocks = average of 2x2 8 cm blocks + 16 cm randomness
    t2_avg2 = t2_coarse.reshape(pr // 4, 2, pc // 4, 2).mean(axis=(1, 3))
    t3_coarse = 0.5 * t2_avg2 + 0.5 * rng.uniform(-1.0, 1.0, size=t2_avg2.shape).astype(np.float32)
    t3 = np.repeat(np.repeat(t3_coarse, 4, axis=0), 4, axis=1)[:nrow, :ncol]

    return t1, t2.astype(np.float32), t3.astype(np.float32)


def _binomial_bevel_2d(grid: np.ndarray, passes: int = 1) -> np.ndarray:
    """Gentle 1-cell [1, 2, 1]/4 separable bevel keeping block tiers C1-safe for 2.2 cm foot spheres."""
    out = grid.astype(np.float32, copy=True)
    for _ in range(passes):
        p = np.pad(out, ((1, 1), (1, 1)), mode="edge")
        out = 0.25 * p[1:-1, :-2] + 0.50 * p[1:-1, 1:-1] + 0.25 * p[1:-1, 2:]
        p = np.pad(out, ((1, 1), (1, 1)), mode="edge")
        out = 0.25 * p[:-2, 1:-1] + 0.50 * p[1:-1, 1:-1] + 0.25 * p[2:, 1:-1]
    return out


def _biome_relief_field(
    biome: str,
    xs: np.ndarray,
    ys: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a biome-characteristic C1-smooth continuous surface relief field in [-1, 1].

    The 3-tier (4 cm -> 8 cm -> 16 cm) block-averaged pyramid (`tiered_block_pyramid`) is applied
    in `visual_assets.bake_tiered_hfield_texture` so visuals show crisp multi-scale stone/slab
    blocks while the physics <hfield> stays C1-smooth (< 6 BW foot GRF, zero foot pinching).
    """
    if biome == "desert_canyon":
        # Wind-eroded sandstone strata + medium undulating ridges + fine gravel.
        low = _smooth_noise_2d(xs, ys, 1.40, rng)
        mid = _smooth_noise_2d(xs, ys, 0.45, rng)
        fine = _smooth_noise_2d(xs, ys, 0.16, rng)
        yy = ys[:, None] * (2.0 * math.pi / 0.85)
        strata = np.sin(yy + 1.2 * low) * 0.35
        field_2d = 0.45 * low + 0.30 * mid + 0.15 * fine + strata
    elif biome == "alpine_scree":
        # Smooth multi-octave alpine talus waves with diagonal ridge anisotropy.
        low = _smooth_noise_2d(xs, ys, 1.35, rng)
        mid = _smooth_noise_2d(xs, ys, 0.50, rng)
        fine = _smooth_noise_2d(xs, ys, 0.22, rng)
        diag = (xs[None, :] * 0.7 + ys[:, None] * 0.7) * (2.0 * math.pi / 1.15)
        ridges = np.sin(diag + 1.0 * low) * 0.30
        field_2d = 0.45 * low + 0.30 * mid + 0.15 * fine + ridges
    elif biome == "urban_rubble":
        # Smooth orthogonal concrete-slab wave grid + subtle rubble undulations.
        low = _smooth_noise_2d(xs, ys, 1.45, rng)
        mid = _smooth_noise_2d(xs, ys, 0.52, rng)
        fine = _smooth_noise_2d(xs, ys, 0.24, rng)
        grid_wave = (
            np.sin(xs[None, :] * (2.0 * math.pi / 1.20)) * np.cos(ys[:, None] * (2.0 * math.pi / 1.20))
        ) * 0.28
        field_2d = 0.45 * low + 0.30 * mid + 0.15 * fine + grid_wave
    else:
        raise ValueError(f"Unknown biome {biome!r}; expected one of {BIOME_NAMES}")

    peak = float(np.max(np.abs(field_2d)))
    if peak > 1e-6:
        field_2d = field_2d / peak
    return np.clip(field_2d, -1.0, 1.0).astype(np.float32)


def generate_biome_hfield_grid(
    *,
    biome: str,
    size: tuple[float, float],
    resolution_m: float,
    takeoff_length: float,
    gap_width: float,
    delta_z: float,
    roughness: float,
    takeoff_roughness: float,
    far_hurdle_height: float,
    pit_depth: float,
    rng: np.random.Generator,
    hurdle_width_m: float = 0.16,
) -> tuple[np.ndarray, float, float]:
    """Generate a deterministic 4 cm continuous eroded elevation grid (nrow=Y, ncol=X) in metres.

    Returns (elevation_m [nrow, ncol] float32, z_min, z_max).
    """
    if biome not in BIOME_NAMES:
        raise ValueError(f"Unknown biome {biome!r}; expected one of {BIOME_NAMES}")
    size_x, size_y = float(size[0]), float(size[1])
    ncol = int(round(size_x / resolution_m)) + 1
    nrow = int(round(size_y / resolution_m)) + 1
    xs = np.linspace(0.0, size_x, ncol, dtype=np.float64)
    ys = np.linspace(0.0, size_y, nrow, dtype=np.float64)

    relief = _biome_relief_field(biome, xs, ys, rng)
    x_land = takeoff_length + gap_width

    elev = np.full((nrow, ncol), -float(pit_depth), dtype=np.float32)
    mask_to = xs <= takeoff_length + 1e-9
    mask_land = xs >= x_land - 1e-9

    if takeoff_roughness > 0.0:
        elev[:, mask_to] = (takeoff_roughness * relief[:, mask_to]).astype(np.float32)
    else:
        elev[:, mask_to] = 0.0

    if roughness > 0.0:
        elev[:, mask_land] = (delta_z + roughness * relief[:, mask_land]).astype(np.float32)
    else:
        elev[:, mask_land] = float(delta_z)

    if far_hurdle_height > 0.0:
        mask_hurdle = (xs >= x_land - 1e-9) & (xs <= x_land + hurdle_width_m + 1e-9)
        hurdle_top = max(0.0, float(delta_z)) + float(far_hurdle_height)
        elev[:, mask_hurdle] = hurdle_top

    z_min = float(np.min(elev))
    z_max = float(np.max(elev))
    return elev, z_min, z_max


@dataclass(kw_only=True)
class ContinuousHfieldBiomeCfg(SubTerrainCfg):
    """Continuous 4 cm eroded MuJoCo <hfield> gap/step-up/hurdle sub-terrain across 3 biomes (Plan 11)."""

    biome: BiomeName = "desert_canyon"
    size: tuple[float, float] = (10.0, 4.0)
    resolution_m: float = 0.04
    takeoff_length: float = 4.0
    spawn_before_edge: float = 0.5
    gap_width_range: tuple[float, float] = (0.40, 0.90)
    delta_z_range: tuple[float, float] = (-0.40, 0.40)
    delta_z_mode: Literal["difficulty", "random"] = "random"
    roughness_range: tuple[float, float] = (0.0, 0.04)
    takeoff_roughness_range: tuple[float, float] = (0.0, 0.02)
    far_hurdle_height_range: tuple[float, float] = (0.0, 0.0)
    hurdle_prob: float = 0.0
    pit_depth: float = 2.0
    min_landing_length: float = 3.0
    flat_patch_sampling: dict[str, FlatPatchSamplingCfg] | None = field(
        default_factory=lambda: {"far_edge": FlatPatchSamplingCfg(num_patches=1)}
    )

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        size_x, size_y = self.size
        w = _lerp(self.gap_width_range, difficulty)
        r = _lerp(self.roughness_range, difficulty)
        takeoff_r = _lerp(self.takeoff_roughness_range, difficulty)
        if self.delta_z_mode == "random":
            delta_z = float(rng.uniform(self.delta_z_range[0], self.delta_z_range[1]))
        else:
            delta_z = _lerp(self.delta_z_range, difficulty)

        hurdle_h_max = _lerp(self.far_hurdle_height_range, difficulty)
        if hurdle_h_max > 0.0 and (
            self.far_hurdle_height_range[0] == self.far_hurdle_height_range[1]
            or float(rng.uniform(0.0, 1.0)) < self.hurdle_prob
        ):
            hurdle_h = hurdle_h_max
        else:
            hurdle_h = 0.0

        x_land = self.takeoff_length + w
        if not (w >= 0.0 and x_land < size_x):
            raise ValueError(f"gap width {w} leaves no landing in a {size_x} m terrain")
        if size_x - x_land < self.min_landing_length:
            raise ValueError(
                f"landing length {size_x - x_land:.3f} m < min_landing_length {self.min_landing_length} m"
            )

        elev, z_min, z_max = generate_biome_hfield_grid(
            biome=self.biome,
            size=self.size,
            resolution_m=self.resolution_m,
            takeoff_length=self.takeoff_length,
            gap_width=w,
            delta_z=delta_z,
            roughness=r,
            takeoff_roughness=takeoff_r,
            far_hurdle_height=hurdle_h,
            pit_depth=self.pit_depth,
            rng=rng,
        )
        z_span = max(z_max - z_min, 1e-3)
        norm = np.clip((elev - z_min) / z_span, 0.0, 1.0).astype(np.float32)
        nrow, ncol = norm.shape

        hf_name = f"hf_{self.biome}_{uuid.uuid4().hex[:10]}"
        hf = spec.add_hfield(
            name=hf_name,
            size=[size_x / 2.0, size_y / 2.0, z_span, 0.15],
            nrow=nrow,
            ncol=ncol,
            userdata=norm.ravel().tolist(),
        )
        rgba = _BIOME_RGBA[self.biome]
        g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=hf_name,
            pos=[size_x / 2.0, size_y / 2.0, z_min],
            rgba=rgba,
            group=0,
        )

        origin = np.array([self.takeoff_length - self.spawn_before_edge, size_y / 2.0, 0.0])
        far_edge = {"far_edge": np.array([[x_land, size_y / 2.0, delta_z]])}
        return TerrainOutput(
            origin=origin,
            geometries=[TerrainGeometry(geom=g, hfield=hf, color=rgba)],
            flat_patches=far_edge,
        )


@dataclass(kw_only=True)
class BankedChainedTerrainCfg(SubTerrainCfg):
    """Plan 12 analytic box terrain: ±15 deg banked landing slabs & chained stepping-stone sequences.

    Uses pure box geoms (nhfield == 0) so MuJoCo Warp and CPU MuJoCo maintain < 2.0 cm parity.
    """

    size: tuple[float, float] = (8.0, 4.0)
    takeoff_length: float = 3.0
    spawn_before_edge: float = 0.5
    gap_width_range: tuple[float, float] = (0.15, 0.60)
    delta_z_range: tuple[float, float] = (-0.30, 0.15)
    bank_roll_deg_range: tuple[float, float] = (-15.0, 15.0)
    num_stones: int = 1
    stone_length_range: tuple[float, float] = (0.95, 1.35)
    second_gap_width_range: tuple[float, float] = (0.35, 0.55)
    pit_depth: float = 2.0
    slab_thickness: float = 0.50
    flat_patch_sampling: dict[str, FlatPatchSamplingCfg] | None = field(
        default_factory=lambda: {"far_edge": FlatPatchSamplingCfg(num_patches=1)}
    )

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        size_x, size_y = self.size
        geoms: list[TerrainGeometry] = []

        w = float(rng.uniform(self.gap_width_range[0], self.gap_width_range[1]))
        delta_z = float(rng.uniform(self.delta_z_range[0], self.delta_z_range[1]))
        roll_deg = float(rng.uniform(self.bank_roll_deg_range[0], self.bank_roll_deg_range[1]))

        # Takeoff platform (flat top at z=0.0)
        _add_box_geom(body, geoms, 0.0, self.takeoff_length, 0.0, size_y, 0.0, -self.pit_depth, _TAKEOFF_RGBA)
        # Pit floor
        _add_box_geom(
            body,
            geoms,
            0.0,
            size_x,
            0.0,
            size_y,
            -self.pit_depth,
            -self.pit_depth - _PIT_FLOOR_THICKNESS,
            _PIT_RGBA,
        )

        far_x = self.takeoff_length + w
        hz = self.slab_thickness / 2.0
        roll = math.radians(roll_deg)
        quat = [math.cos(roll / 2.0), math.sin(roll / 2.0), 0.0, 0.0]
        cy = size_y / 2.0 + hz * math.sin(roll)
        cz = delta_z - hz * math.cos(roll)
        rgba = _step_up_rgba(0.6) if delta_z > 0.0 else _landing_rgba(0.5)

        if self.num_stones <= 1:
            land_len = max(1.0, size_x - far_x)
            g = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[land_len / 2.0, size_y / 2.0, hz],
                pos=[far_x + land_len / 2.0, cy, cz],
                quat=quat,
                rgba=rgba,
                group=0,
            )
            geoms.append(TerrainGeometry(geom=g, color=rgba))
        else:
            stone_len = float(rng.uniform(self.stone_length_range[0], self.stone_length_range[1]))
            w2 = float(rng.uniform(self.second_gap_width_range[0], self.second_gap_width_range[1]))
            stone_len = min(stone_len, max(0.75, size_x - far_x - w2 - 0.8))
            g1 = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[stone_len / 2.0, size_y / 2.0, hz],
                pos=[far_x + stone_len / 2.0, cy, cz],
                quat=quat,
                rgba=rgba,
                group=0,
            )
            geoms.append(TerrainGeometry(geom=g1, color=rgba))

            far_x2 = far_x + stone_len + w2
            rem_len = max(0.6, size_x - far_x2)
            dz2 = delta_z + float(rng.uniform(-0.15, 0.10))
            _add_box_geom(body, geoms, far_x2, far_x2 + rem_len, 0.0, size_y, dz2, -self.pit_depth, _landing_rgba(0.75))

        origin = np.array([self.takeoff_length - self.spawn_before_edge, size_y / 2.0, 0.0])
        far_edge = {"far_edge": np.array([[far_x, size_y / 2.0, delta_z]])}
        return TerrainOutput(origin=origin, geometries=geoms, flat_patches=far_edge)
