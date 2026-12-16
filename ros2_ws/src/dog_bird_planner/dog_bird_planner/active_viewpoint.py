"""Plan 12: Active variance-minimizing Bird viewpoint planner & AprilTag occlusion recovery.

Pure-Python deterministic modules (zero external dependencies beyond stdlib + GridMapAccessor)
so they run at 20 Hz inside `bird_flight` with exact overhang collision avoidance and full unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from grid_map_msgs.msg import GridMap

from dog_bird_planner.gap_analyzer import GridMapAccessor


@dataclass(frozen=True)
class OverhangBox:
    """Axis-aligned bounding box of a canyon overhang, rock arch, or wall."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    def distance_to_point(self, pt: tuple[float, float, float]) -> float:
        """Euclidean distance from point `pt` to this AABB (0.0 if inside)."""
        dx = max(self.x_min - pt[0], 0.0, pt[0] - self.x_max)
        dy = max(self.y_min - pt[1], 0.0, pt[1] - self.y_max)
        dz = max(self.z_min - pt[2], 0.0, pt[2] - self.z_max)
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def blocks_segment(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        margin: float = 0.02,
    ) -> bool:
        """Slab-method ray-AABB intersection test for line-of-sight occlusion."""
        tmin, tmax = 0.0, 1.0
        bounds = (
            (self.x_min - margin, self.x_max + margin),
            (self.y_min - margin, self.y_max + margin),
            (self.z_min - margin, self.z_max + margin),
        )
        for i in range(3):
            d = p1[i] - p0[i]
            lo, hi = bounds[i]
            if abs(d) < 1e-9:
                if p0[i] < lo or p0[i] > hi:
                    return False
            else:
                inv_d = 1.0 / d
                t1 = (lo - p0[i]) * inv_d
                t2 = (hi - p0[i]) * inv_d
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    return False
        return True


@dataclass(frozen=True)
class ViewpointResult:
    """Chosen collision-free Bird scout hover pose."""

    target_xyz: tuple[float, float, float]
    target_yaw: float
    expected_var_reduction: float
    shifted_for_overhang: bool
    converged: bool


class ActiveViewpointPlanner:
    """Receding-horizon variance-minimizing viewpoint selector around canyon overhangs."""

    def __init__(
        self,
        clearance_m: float = 0.60,
        max_mean_var: float = 0.025,
        standoff_candidates: tuple[float, ...] = (0.75, 1.05, 1.40),
        lateral_candidates: tuple[float, ...] = (0.0, 0.95, -0.95, 1.60, -1.60),
        altitude_candidates: tuple[float, ...] = (1.60, 1.90, 2.30),
    ) -> None:
        self.clearance_m = float(clearance_m)
        self.max_mean_var = float(max_mean_var)
        self.standoff_candidates = standoff_candidates
        self.lateral_candidates = lateral_candidates
        self.altitude_candidates = altitude_candidates

    def _landing_roi_stats(
        self,
        acc: GridMapAccessor,
        target_xyz: tuple[float, float, float],
        jump_yaw: float,
    ) -> tuple[float, list[tuple[float, float, float]]]:
        """Return (mean_var, list of high-variance (wx, wy, var) points in landing ROI)."""
        if not acc.valid:
            return 1.0, [(target_xyz[0], target_xyz[1], 1.0)]
        c, s = math.cos(jump_yaw), math.sin(jump_yaw)
        step = max(0.10, acc.res)
        total_v = 0.0
        count = 0
        high_var_pts: list[tuple[float, float, float]] = []
        u = -0.35
        while u <= 0.35 + 1e-6:
            v = -0.35
            while v <= 0.35 + 1e-6:
                wx = target_xyz[0] + c * u - s * v
                wy = target_xyz[1] + s * u + c * v
                ok, _e, var = acc.lookup(wx, wy)
                eff_var = var if ok else 0.15
                total_v += eff_var
                count += 1
                if eff_var > self.max_mean_var:
                    high_var_pts.append((wx, wy, eff_var))
                v += step
            u += step
        mean_var = total_v / max(1, count)
        if not high_var_pts:
            high_var_pts.append((target_xyz[0], target_xyz[1], mean_var))
        return mean_var, high_var_pts

    def select_viewpoint(
        self,
        bird_xyz: tuple[float, float, float],
        target_xyz: tuple[float, float, float],
        jump_yaw: float,
        grid_map: GridMap | None,
        obstacles: Sequence[OverhangBox] = (),
    ) -> ViewpointResult:
        """Pick the highest-information collision-free, unoccluded viewpoint over `target_xyz`."""
        acc = GridMapAccessor(grid_map)
        mean_var, high_var_pts = self._landing_roi_stats(acc, target_xyz, jump_yaw)
        converged = mean_var <= self.max_mean_var

        c, s = math.cos(jump_yaw), math.sin(jump_yaw)
        # Nominal fixed scout pose (matches legacy compute_scout_landing_cmd)
        nom_xyz = (
            target_xyz[0] - 0.90 * c,
            target_xyz[1] - 0.90 * s,
            max(1.55, target_xyz[2] + 1.75),
        )
        nom_blocked = any(
            obs.distance_to_point(nom_xyz) < self.clearance_m or obs.blocks_segment(nom_xyz, target_xyz)
            for obs in obstacles
        )

        best_score = -1e18
        best_xyz = nom_xyz
        best_var_red = 0.0

        for standoff in self.standoff_candidates:
            for lat in self.lateral_candidates:
                for alt in self.altitude_candidates:
                    cx = target_xyz[0] - standoff * c - lat * s
                    cy = target_xyz[1] - standoff * s + lat * c
                    cz = max(1.45, target_xyz[2] + alt)
                    cand = (cx, cy, cz)

                    # Enforce >= clearance_m from all overhangs/walls
                    if any(obs.distance_to_point(cand) < self.clearance_m for obs in obstacles):
                        continue

                    # Evaluate unoccluded high-variance coverage
                    vis_var = 0.0
                    for wx, wy, var_v in high_var_pts:
                        pt_l = (wx, wy, target_xyz[2])
                        if not any(obs.blocks_segment(cand, pt_l) for obs in obstacles):
                            # Stereo precision improves with closer range (ideal ~1.8-2.4 m)
                            rng = math.dist(cand, pt_l)
                            vis_var += var_v / max(1.0, 0.45 * rng)

                    if vis_var <= 0.0:
                        continue

                    travel = math.dist(bird_xyz, cand)
                    score = vis_var - 0.03 * travel - 0.01 * abs(lat)
                    if score > best_score:
                        best_score = score
                        best_xyz = cand
                        best_var_red = vis_var / max(1, len(high_var_pts))

        dx_t = target_xyz[0] - best_xyz[0]
        dy_t = target_xyz[1] - best_xyz[1]
        desired_yaw = math.atan2(dy_t, dx_t) if math.hypot(dx_t, dy_t) > 0.15 else jump_yaw
        shifted = nom_blocked or (math.dist(best_xyz, nom_xyz) > 0.35)
        return ViewpointResult(
            target_xyz=best_xyz,
            target_yaw=desired_yaw,
            expected_var_reduction=best_var_red,
            shifted_for_overhang=shifted,
            converged=converged,
        )


@dataclass(frozen=True)
class OcclusionState:
    """State of AprilTag lock and bounded Bird re-acquisition arc."""

    status: str  # "LOCKED", "COASTING", "REACQUIRING", "HALT_DOG"
    lost_duration_s: float
    recovery_target_xyz: tuple[float, float, float] | None
    should_halt_dog: bool


class AprilTagOcclusionTracker:
    """Tracks AprilTag lock loss and drives Bird's bounded ±0.8 m lateral / +0.4 m altitude search arc."""

    def __init__(
        self,
        coast_timeout_s: float = 0.5,
        halt_timeout_s: float = 2.0,
        lateral_amp_m: float = 0.80,
        altitude_boost_m: float = 0.40,
        buddy_offset_xyz: tuple[float, float, float] = (0.5, -0.8, 1.5),
    ) -> None:
        self.coast_timeout_s = float(coast_timeout_s)
        self.halt_timeout_s = float(halt_timeout_s)
        self.lateral_amp_m = float(lateral_amp_m)
        self.altitude_boost_m = float(altitude_boost_m)
        self.buddy_offset_xyz = buddy_offset_xyz
        self._last_seen_s: float | None = None

    def update(
        self,
        now_s: float,
        *,
        tag_seen: bool,
        dog_moving: bool,
        bird_xyz: tuple[float, float, float],
        dog_xyz: tuple[float, float, float],
        dog_yaw: float,
    ) -> OcclusionState:
        _ = bird_xyz
        if tag_seen or self._last_seen_s is None:
            self._last_seen_s = now_s
            return OcclusionState(
                status="LOCKED",
                lost_duration_s=0.0,
                recovery_target_xyz=None,
                should_halt_dog=False,
            )

        lost_s = max(0.0, now_s - self._last_seen_s)
        if not dog_moving or lost_s <= self.coast_timeout_s:
            return OcclusionState(
                status="COASTING",
                lost_duration_s=lost_s,
                recovery_target_xyz=None,
                should_halt_dog=False,
            )

        # Bounded lateral sweep (±0.8 m) + altitude boost (+0.4 m) in Dog's heading frame
        phase = (lost_s - self.coast_timeout_s) * 2.2
        lat_shift = self.lateral_amp_m * math.sin(phase)
        c, s = math.cos(dog_yaw), math.sin(dog_yaw)
        bx, by, bz = self.buddy_offset_xyz
        off_x = bx
        off_y = by + lat_shift
        tx = dog_xyz[0] + c * off_x - s * off_y
        ty = dog_xyz[1] + s * off_x + c * off_y
        tz = max(1.6, dog_xyz[2] + bz + self.altitude_boost_m)

        should_halt = lost_s > self.halt_timeout_s
        return OcclusionState(
            status="HALT_DOG" if should_halt else "REACQUIRING",
            lost_duration_s=lost_s,
            recovery_target_xyz=(tx, ty, tz),
            should_halt_dog=should_halt,
        )
