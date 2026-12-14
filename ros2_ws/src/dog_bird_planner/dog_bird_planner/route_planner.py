"""Mission config loader, opening-survey waypoints, coarse route ranker, and gap-ahead detector.

Strictly obeys docs/specs/2026-11-27-bird-guided-blind-jump/09-world-and-knowledge.md:
- Only the target coordinate and candidate route waypoints are authored.
- The coarse map ranks routes by length and obvious tall blockages, and NEVER decides jumpability.
- Gap detection ahead of the Dog is purely map-driven (zero hardcoded gap coordinates).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from grid_map_msgs.msg import GridMap
import yaml

from dog_bird_planner.gap_analyzer import GridMapAccessor


@dataclass(frozen=True)
class CandidateRoute:
    id: str
    waypoints: tuple[tuple[float, float], ...]

    def length_m(self) -> float:
        total = 0.0
        for (x0, y0), (x1, y1) in zip(self.waypoints, self.waypoints[1:]):
            total += math.hypot(x1 - x0, y1 - y0)
        return total


@dataclass(frozen=True)
class MissionConfig:
    mission_id: str
    frame_id: str
    survey_altitude_m: float
    target_xyz_yaw: tuple[float, float, float, float]
    routes: tuple[CandidateRoute, ...]

    @classmethod
    def from_yaml(cls, path: Path | str) -> MissionConfig:
        data: dict[str, Any] = yaml.safe_load(Path(path).read_text())
        tgt = data["target"]
        routes = tuple(
            CandidateRoute(
                id=str(r["id"]),
                waypoints=tuple((float(p[0]), float(p[1])) for p in r["waypoints"]),
            )
            for r in data["routes"]
        )
        return cls(
            mission_id=str(data.get("mission_id", "mission")),
            frame_id=str(data.get("frame_id", "map")),
            survey_altitude_m=float(data.get("survey_altitude_m", 4.8)),
            target_xyz_yaw=(
                float(tgt["x"]),
                float(tgt["y"]),
                float(tgt.get("z", 0.0)),
                float(tgt.get("yaw", 0.0)),
            ),
            routes=routes,
        )


def compute_survey_waypoints(mission: MissionConfig) -> list[tuple[float, float, float, float]]:
    """Generate a compact 3-point overhead hover pattern covering all candidate routes at survey altitude."""
    xs = [p[0] for r in mission.routes for p in r.waypoints] + [mission.target_xyz_yaw[0]]
    ys = [p[1] for r in mission.routes for p in r.waypoints] + [mission.target_xyz_yaw[1]]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_mid = 0.5 * (x_min + x_max)
    y_mid = 0.5 * (y_min + y_max)
    z = max(4.0, min(5.5, mission.survey_altitude_m))

    # 3 hover points covering the route envelope; orient yaw along the general start -> target travel heading.
    x_cam = max(x_min, x_mid - 1.5)
    y_hi = y_mid + 0.30 * (y_max - y_min)
    y_lo = y_mid - 0.30 * (y_max - y_min)
    start_xy = mission.routes[0].waypoints[0] if (mission.routes and mission.routes[0].waypoints) else (x_min, y_mid)
    dx_m = mission.target_xyz_yaw[0] - start_xy[0]
    dy_m = mission.target_xyz_yaw[1] - start_xy[1]
    survey_yaw = math.atan2(dy_m, dx_m) if math.hypot(dx_m, dy_m) > 1e-3 else 0.0
    return [
        (x_cam, y_hi, z, survey_yaw),
        (x_mid, y_lo, z, survey_yaw),
        (x_cam, y_lo, z, survey_yaw),
    ]


def estimate_route_energy_j(
    route: CandidateRoute,
    coarse_map: GridMap | None,
    *,
    payload_kg: float = 0.0,
    walk_j_per_m: float = 95.0,
    climb_efficiency: float = 0.35,
    wall_height_threshold_m: float = 0.45,
) -> tuple[float, bool]:
    """Estimate mechanical energy (J) along a candidate route on the coarse map.

    Returns ``(energy_j, has_wall_blockage)``. Never decides jumpability of gaps/drops.
    """
    mass_kg = 15.0 + max(0.0, float(payload_kg))
    m_scale = mass_kg / 15.0
    walk_energy = route.length_m() * walk_j_per_m * m_scale
    if coarse_map is None or not route.waypoints:
        return walk_energy, False

    acc = GridMapAccessor(coarse_map)
    if not acc.valid:
        return walk_energy, False

    ok0, z_start, _ = acc.lookup(*route.waypoints[0])
    if not ok0:
        z_start = 0.0

    has_wall = False
    climb_m = 0.0
    prev_z = z_start
    for (x0, y0), (x1, y1) in zip(route.waypoints, route.waypoints[1:]):
        seg_len = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(math.ceil(seg_len / 0.25)))
        for i in range(steps + 1):
            t = i / steps
            ok, z, _ = acc.lookup(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            if not ok:
                continue
            if z > z_start + wall_height_threshold_m:
                has_wall = True
            # Ignore sub-z_start pit rebounds (0.0 -> -1.0 -> -0.25 is a drop-down gap, not an uphill climb).
            eff_z = max(z, z_start)
            if eff_z > prev_z + 0.02:
                climb_m += eff_z - prev_z
            prev_z = eff_z

    climb_energy = (mass_kg * 9.81 * climb_m) / max(0.05, climb_efficiency)
    # Also add an expected step-up jump energy premium when coarse map shows significant net climb (> 0.12 m).
    if climb_m >= 0.12:
        climb_energy += 420.0 * m_scale
    return float(walk_energy + climb_energy), has_wall


def rank_routes(
    routes: tuple[CandidateRoute, ...] | list[CandidateRoute],
    coarse_map: GridMap | None,
    refused_ids: set[str],
    *,
    wall_height_threshold_m: float = 0.45,
    wall_penalty_m: float = 100.0,
    payload_kg: float = 0.0,
    energy_aware: bool = False,
    route_energy_overrides_j: dict[str, float] | None = None,
) -> list[CandidateRoute]:
    """Rank non-refused routes by length (or mechanical energy when energy_aware/payload_kg > 0).

    Tall-wall blocked routes ALWAYS sort strictly after all feasible routes so energy weighting
    never picks an infeasible low-energy route over a feasible higher-energy one.
    Drops/gaps are NEVER penalized or refused here — jumpability waits for close-up scouting
    and the fine fused map (09-world-and-knowledge.md).
    """
    remaining = [r for r in routes if r.id not in refused_ids]
    if not remaining:
        return []

    use_energy = energy_aware or (payload_kg > 0.0) or bool(route_energy_overrides_j)
    overrides = route_energy_overrides_j or {}

    if use_energy:
        def _energy_key(route: CandidateRoute) -> tuple[int, float]:
            est_j, has_wall = estimate_route_energy_j(
                route,
                coarse_map,
                payload_kg=payload_kg,
                wall_height_threshold_m=wall_height_threshold_m,
            )
            total_j = float(overrides.get(route.id, est_j))
            return (1 if has_wall else 0, total_j)

        return sorted(remaining, key=_energy_key)

    acc = GridMapAccessor(coarse_map) if coarse_map is not None else None

    def _score(route: CandidateRoute) -> float:
        cost = route.length_m()
        if acc is None or not acc.valid or not route.waypoints:
            return cost
        ok0, z_start, _ = acc.lookup(*route.waypoints[0])
        if not ok0:
            z_start = 0.0
        # Sample along route polyline for obvious tall wall blockages (z > z_start + wall_height_threshold_m).
        for (x0, y0), (x1, y1) in zip(route.waypoints, route.waypoints[1:]):
            seg_len = math.hypot(x1 - x0, y1 - y0)
            steps = max(1, int(math.ceil(seg_len / 0.25)))
            for i in range(steps + 1):
                t = i / steps
                ok, z, _ = acc.lookup(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
                if ok and z > z_start + wall_height_threshold_m:
                    cost += wall_penalty_m
                    break
        return cost

    return sorted(remaining, key=_score)


def detect_gap_ahead(
    grid_map: GridMap | None,
    dog_xy: tuple[float, float],
    route: CandidateRoute,
    wp_idx: int,
    *,
    lookahead_m: float = 1.45,
    drop_threshold_m: float = 0.18,
    step_up_threshold_m: float = 0.16,
    step_m: float = 0.10,
) -> tuple[bool, tuple[float, float], float]:
    """Scan ahead along the active route segment from Dog for a drop-down gap OR step-up ledge.

    Returns (found, approx_obstacle_xy, crossing_yaw).
    """
    if grid_map is None or wp_idx >= len(route.waypoints):
        return False, (0.0, 0.0), 0.0

    acc = GridMapAccessor(grid_map)
    if not acc.valid:
        return False, (0.0, 0.0), 0.0

    gx, gy = route.waypoints[wp_idx]
    dx, dy = gx - dog_xy[0], gy - dog_xy[1]
    seg_dist = math.hypot(dx, dy)
    if seg_dist < 0.25:
        return False, (0.0, 0.0), 0.0
    yaw = math.atan2(dy, dx)
    ux, uy = dx / seg_dist, dy / seg_dist

    # Reference elevation under Dog: combine center with lateral offsets (+/-0.35 m) and take the
    # lower quartile/min so a Bird-only coarse-map hit on Dog's own back (+0.32 m) never fakes a drop.
    ref_zs: list[float] = []
    ok_here, z_center, _ = acc.lookup(dog_xy[0], dog_xy[1])
    if ok_here:
        ref_zs.append(z_center)
    lx, ly = -uy, ux
    for lat in (-0.35, 0.35):
        ok_l, zl, _ = acc.lookup(dog_xy[0] + lat * lx, dog_xy[1] + lat * ly)
        if ok_l:
            ref_zs.append(zl)
    if not ref_zs:
        return False, (0.0, 0.0), yaw
    z_here = min(ref_zs) if len(ref_zs) >= 2 and (max(ref_zs) - min(ref_zs)) > 0.12 else (sum(ref_zs) / len(ref_zs))

    max_d = min(lookahead_m, seg_dist)
    d = 0.25
    drop_streak = 0
    first_drop_d: float | None = None
    rise_streak = 0
    first_rise_d: float | None = None
    while d <= max_d + 1e-6:
        px = dog_xy[0] + d * ux
        py = dog_xy[1] + d * uy
        ok, z, _ = acc.lookup(px, py)
        if ok and z < z_here - drop_threshold_m:
            drop_streak += 1
            if first_drop_d is None:
                first_drop_d = d
            if drop_streak >= 3:
                cx = dog_xy[0] + (first_drop_d + 0.35) * ux
                cy = dog_xy[1] + (first_drop_d + 0.35) * uy
                return True, (cx, cy), yaw
            rise_streak = 0
            first_rise_d = None
        elif ok and z > z_here + step_up_threshold_m:
            rise_streak += 1
            if first_rise_d is None:
                first_rise_d = d
            if rise_streak >= 3:
                # Approximate step-up ledge center ~0.25 m past riser face.
                cx = dog_xy[0] + (first_rise_d + 0.25) * ux
                cy = dog_xy[1] + (first_rise_d + 0.25) * uy
                return True, (cx, cy), yaw
            drop_streak = 0
            first_drop_d = None
        else:
            drop_streak = 0
            first_drop_d = None
            rise_streak = 0
            first_rise_d = None
        d += step_m

    return False, (0.0, 0.0), yaw


def find_safe_detour_index(
    from_xy: tuple[float, float],
    old_route: CandidateRoute | None,
    new_route: CandidateRoute,
) -> int:
    """Choose the safe upstream junction waypoint index on `new_route` when switching off `old_route`."""
    if not new_route.waypoints:
        return 0
    if old_route is not None and old_route.waypoints:
        # Walk the shared prefix from start to find the last common upstream plateau junction
        # (ignoring the shared final target coordinate across the canyon).
        last_prefix = -1
        for i, (wp_old, wp_new) in enumerate(zip(old_route.waypoints, new_route.waypoints)):
            if math.hypot(wp_old[0] - wp_new[0], wp_old[1] - wp_new[1]) <= 0.05:
                last_prefix = i
            else:
                break
        if last_prefix >= 0:
            return last_prefix
    # Fallback: closest waypoint on new_route.
    return min(
        range(len(new_route.waypoints)),
        key=lambda i: math.hypot(new_route.waypoints[i][0] - from_xy[0], new_route.waypoints[i][1] - from_xy[1]),
    )
