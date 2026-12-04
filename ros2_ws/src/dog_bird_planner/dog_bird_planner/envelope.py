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

    def _step_up_indices(self) -> list[int]:
        return [i for i, d in enumerate(self.drop_bins) if d < 0.0]

    def _drop_down_indices(self) -> list[int]:
        return [i for i, d in enumerate(self.drop_bins) if d >= 0.0]

    def _interp_grid(self, col_indices: list[int], drop_m: float, roughness_m: float, *, fail_val: float) -> float:
        sub_bins = tuple(self.drop_bins[i] for i in col_indices)
        r = max(0.0, float(roughness_m))
        d = max(sub_bins[0], min(sub_bins[-1], float(drop_m)))
        ri0, ri1, rt = _bracket(self.roughness_bins, r)
        s0, s1, dt = _bracket(sub_bins, d)
        di0, di1 = col_indices[s0], col_indices[s1]

        v00 = self.max_gap_grid[ri0][di0]
        v01 = self.max_gap_grid[ri0][di1]
        v10 = self.max_gap_grid[ri1][di0]
        v11 = self.max_gap_grid[ri1][di1]

        # If any active corner is unjumpable (< 0 for step-up, <= 0 for drop-down) and we're past midpoint, refuse.
        def _is_bad(v: float) -> bool:
            return (v < 0.0) if fail_val < 0.0 else (v <= 0.0)

        if _is_bad(v00) and (1.0 - dt) > 0.5 and (1.0 - rt) > 0.5:
            return fail_val
        if _is_bad(v01) and dt > 0.5 and (1.0 - rt) > 0.5:
            return fail_val
        if _is_bad(v10) and (1.0 - dt) > 0.5 and rt > 0.5:
            return fail_val
        if _is_bad(v11) and dt > 0.5 and rt > 0.5:
            return fail_val
        if fail_val < 0.0 and (_is_bad(v00) or _is_bad(v01) or _is_bad(v10) or _is_bad(v11)):
            # Conservative: clamp failing corners to 0 before checking if dominant bracket failed.
            if (_is_bad(v00) and _is_bad(v01)) or (rt > 0.5 and _is_bad(v10) and _is_bad(v11)):
                return fail_val
            v00, v01, v10, v11 = (max(0.0, v) for v in (v00, v01, v10, v11))

        v0 = (1.0 - dt) * v00 + dt * v01
        v1 = (1.0 - dt) * v10 + dt * v11
        val = (1.0 - rt) * v0 + rt * v1
        if fail_val >= 0.0 and v1 <= 0.0 and rt > 0.5:
            return 0.0
        return max(0.0, val)

    def max_gap_for(self, drop_m: float, roughness_m: float) -> float:
        """Conservative bilinear lookup of max jumpable gap width (m) for (drop_m, roughness_m).

        For step-ups (drop_m < -0.05), returns >= 0.0 when jumpable (0.0 = flush step-up) and -1.0 when refused.
        For drop-downs (drop_m >= 0.02), returns > 0.0 when jumpable and 0.0 when refused.
        """
        if not self.drop_bins or not self.roughness_bins:
            return 0.0
        r = max(0.0, float(roughness_m))
        if r > self.roughness_bins[-1]:
            return -1.0 if drop_m < -0.05 else 0.0

        if drop_m < -0.05:
            su = self._step_up_indices()
            if not su:
                return -1.0
            max_rise_drop = self.drop_bins[su[0]]  # most negative = highest measured rise
            if drop_m < max_rise_drop - 0.03:
                return -1.0
            return self._interp_grid(su, drop_m, r, fail_val=-1.0)

        dd = self._drop_down_indices()
        if not dd or drop_m < 0.02 or drop_m > self.drop_bins[dd[-1]] + 0.05:
            return 0.0
        return self._interp_grid(dd, drop_m, r, fail_val=0.0)

    def is_jumpable(
        self,
        width_m: float,
        drop_m: float,
        roughness_m: float,
        width_margin_m: float = 0.0,
    ) -> tuple[bool, str]:
        """Check whether (width_m, drop_m, roughness_m) lies inside the measured jump envelope."""
        if roughness_m > self.roughness_bins[-1]:
            return False, f"Roughness {roughness_m:.3f} m exceeds max measured {self.roughness_bins[-1]:.3f} m"

        if drop_m < -0.05:
            su = self._step_up_indices()
            if not su:
                return False, f"Step-up ({-drop_m:.2f} m rise) not supported by drop-down-only envelope"
            max_rise_m = -self.drop_bins[su[0]]
            if -drop_m > max_rise_m + 0.03:
                return False, f"Step-up rise {-drop_m:.2f} m exceeds max measured rise {max_rise_m:.2f} m"
            allowed = self.max_gap_for(drop_m, roughness_m) - width_margin_m
            if allowed < 0.0:
                return (
                    False,
                    f"Step-up landing too rough/high (rise={-drop_m:.2f} m, rough={roughness_m:.3f} m)",
                )
            if width_m > allowed + 1e-6:
                return (
                    False,
                    f"Step-up gap width {width_m:.2f} m > envelope max {allowed:.2f} m "
                    f"(rise={-drop_m:.2f} m, rough={roughness_m:.3f} m)",
                )
            return (
                True,
                f"Within step-up envelope (rise={-drop_m:.2f} m, width={width_m:.2f} m <= {allowed:.2f} m, "
                f"rough={roughness_m:.3f} m)",
            )

        dd = self._drop_down_indices()
        if not dd or drop_m < 0.02:
            return False, f"Step-up or level drop ({drop_m:.2f} m < 0.02 m) outside drop-down envelope"
        if drop_m > self.drop_bins[dd[-1]] + 0.05:
            return False, f"Drop {drop_m:.2f} m exceeds max measured drop {self.drop_bins[dd[-1]]:.2f} m"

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
