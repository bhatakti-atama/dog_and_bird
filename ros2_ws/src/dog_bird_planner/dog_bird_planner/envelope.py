"""Load and query Plan 5's measured 3D Go2 standing-jump envelope (`config/jump_envelope.yaml`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class JumpEnvelope:
    """Measured >=90% strict 0-N Go2 standing-jump envelope over (drop_m, roughness_m) -> max_gap_m."""

    robot: str
    min_success_rate: float
    roughness_bins: tuple[float, ...]
    drop_bins: tuple[float, ...]
    # grid[r_idx][d_idx] = max passing gap width in meters (0.0 if none)
    max_gap_grid: tuple[tuple[float, ...], ...]

    @classmethod
    def from_yaml(cls, path: Path | str) -> JumpEnvelope:
        data: dict[str, Any] = yaml.safe_load(Path(path).read_text())
        table = data.get("max_gap_by_drop_and_roughness")
        if not table:
            # Backward-compatible fallback for flat-only Plan 2 envelope.
            flat = data.get("max_gap_by_drop", {})
            table = {0.0: flat}

        r_bins = tuple(sorted(float(r) for r in table.keys()))
        d_set: set[float] = set()
        for row in table.values():
            for d in row.keys():
                d_set.add(float(d))
        d_bins = tuple(sorted(d_set))

        grid: list[tuple[float, ...]] = []
        for r in r_bins:
            row_map = {float(k): float(v) for k, v in _lookup_float_key(table, r).items()}
            grid.append(tuple(row_map.get(d, 0.0) for d in d_bins))

        return cls(
            robot=str(data.get("robot", "go2_edu")),
            min_success_rate=float(data.get("min_success_rate", 0.9)),
            roughness_bins=r_bins,
            drop_bins=d_bins,
            max_gap_grid=tuple(grid),
        )

    def max_gap_for(self, drop_m: float, roughness_m: float) -> float:
        """Conservative bilinear lookup of max jumpable gap width (m) for (drop_m, roughness_m)."""
        if not self.drop_bins or not self.roughness_bins:
            return 0.0
        # Step-ups (drop < 0.02 m) and excessive drops (> max_drop + 0.05 m) are out of envelope.
        if drop_m < 0.02 or drop_m > self.drop_bins[-1] + 0.05:
            return 0.0
        r = max(0.0, float(roughness_m))
        if r > self.roughness_bins[-1]:
            return 0.0

        d = max(self.drop_bins[0], min(self.drop_bins[-1], float(drop_m)))
        ri0, ri1, rt = _bracket(self.roughness_bins, r)
        di0, di1, dt = _bracket(self.drop_bins, d)

        v00 = self.max_gap_grid[ri0][di0]
        v01 = self.max_gap_grid[ri0][di1]
        v10 = self.max_gap_grid[ri1][di0]
        v11 = self.max_gap_grid[ri1][di1]

        # Interpolate conservatively along drop and roughness.
        v0 = (1.0 - dt) * v00 + dt * v01
        v1 = (1.0 - dt) * v10 + dt * v11
        val = (1.0 - rt) * v0 + rt * v1
        # If the higher-roughness bracket is completely unjumpable (0.0) and we are more than halfway
        # past the lower bin, refuse conservatively.
        if v1 <= 0.0 and rt > 0.5:
            return 0.0
        return max(0.0, val)

    def is_jumpable(
        self,
        width_m: float,
        drop_m: float,
        roughness_m: float,
        width_margin_m: float = 0.0,
    ) -> tuple[bool, str]:
        """Check whether (width_m, drop_m, roughness_m) lies inside the measured jump envelope."""
        if drop_m < 0.02:
            return False, f"Step-up or level drop ({drop_m:.2f} m < 0.02 m) outside drop-down envelope"
        if drop_m > self.drop_bins[-1] + 0.05:
            return False, f"Drop {drop_m:.2f} m exceeds max measured drop {self.drop_bins[-1]:.2f} m"
        if roughness_m > self.roughness_bins[-1]:
            return False, f"Roughness {roughness_m:.3f} m exceeds max measured {self.roughness_bins[-1]:.3f} m"

        allowed = self.max_gap_for(drop_m, roughness_m) - width_margin_m
        if allowed <= 0.0:
            return (
                False,
                f"Landing too rough/steep (drop={drop_m:.2f} m, rough={roughness_m:.3f} m -> max_gap=0.00 m)",
            )
        if width_m > allowed + 1e-6:
            return (
                False,
                f"Gap width {width_m:.2f} m > envelope max {allowed:.2f} m "
                f"(drop={drop_m:.2f} m, rough={roughness_m:.3f} m)",
            )
        return (
            True,
            f"Within envelope (width={width_m:.2f} m <= {allowed:.2f} m, "
            f"drop={drop_m:.2f} m, rough={roughness_m:.3f} m)",
        )


def _lookup_float_key(mapping: dict[Any, Any], target: float) -> Any:
    for k, v in mapping.items():
        if abs(float(k) - target) < 1e-9:
            return v
    raise KeyError(target)


def _bracket(bins: tuple[float, ...], x: float) -> tuple[int, int, float]:
    if len(bins) == 1 or x <= bins[0]:
        return 0, 0, 0.0
    if x >= bins[-1]:
        last = len(bins) - 1
        return last, last, 0.0
    for i in range(len(bins) - 1):
        if bins[i] <= x <= bins[i + 1]:
            span = bins[i + 1] - bins[i]
            t = (x - bins[i]) / span if span > 1e-9 else 0.0
            return i, i + 1, t
    last = len(bins) - 1
    return last, last, 0.0
