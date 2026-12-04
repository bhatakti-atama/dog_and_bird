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
from dataclasses import dataclass, field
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
