"""Unit tests for MissionConfig, coarse route ranker, survey pattern, and gap-ahead detector (Task 5)."""

from __future__ import annotations

import math
from pathlib import Path

from grid_map_msgs.msg import GridMap
from std_msgs.msg import Float32MultiArray, MultiArrayDimension

from dog_bird_planner.route_planner import (
    CandidateRoute,
    MissionConfig,
    compute_survey_waypoints,
    detect_gap_ahead,
    find_safe_detour_index,
    rank_routes,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
MISSION_YAML = REPO_ROOT / "config" / "missions" / "stage4_canyon.yaml"


def _make_coarse_map(*, wall_on_route_a: bool = False) -> GridMap:
    res = 0.25
    lx, ly = 16.0, 14.0
    cx, cy = 4.5, -1.5
    rows = int(round(lx / res))
    cols = int(round(ly / res))
    elev = [float("nan")] * (rows * cols)
    for c in range(cols):
        wy = (cy + 0.5 * ly) - (c + 0.5) * res
        for r in range(rows):
            wx = (cx + 0.5 * lx) - (r + 0.5) * res
            if -1.0 <= wx <= 4.0:
                elev[c * rows + r] = 0.0
            elif 4.0 < wx < 4.80 and -1.2 <= wy <= 1.2:
                elev[c * rows + r] = -1.6  # Gap A (0.80 m)
            elif 4.0 < wx < 4.45 and -4.2 <= wy <= -1.8:
                elev[c * rows + r] = -1.6  # Gap B (0.45 m)
            elif wx >= 4.45:
                elev[c * rows + r] = -0.25
            if wall_on_route_a and 2.8 <= wx <= 3.3 and -0.6 <= wy <= 0.6:
                elev[c * rows + r] = 0.80  # tall wall blockage

    msg = GridMap()
    msg.info.resolution = res
    msg.info.length_x = lx
    msg.info.length_y = ly
    msg.info.pose.position.x = cx
    msg.info.pose.position.y = cy
    msg.layers = ["elevation"]
    arr = Float32MultiArray()
    arr.layout.dim = [
        MultiArrayDimension(label="column_index", size=cols, stride=rows * cols),
        MultiArrayDimension(label="row_index", size=rows, stride=rows),
    ]
    arr.data = elev
    msg.data = [arr]
    return msg


def test_coarse_ranker_never_refuses_wide_gap():
    mission = MissionConfig.from_yaml(MISSION_YAML)
    coarse = _make_coarse_map(wall_on_route_a=False)
    ranked = rank_routes(mission.routes, coarse, refused_ids=set())
    # Shorter route_A is ranked #1 even though Gap A is 0.80 m wide (coarse map never decides jumpability).
    assert [r.id for r in ranked] == ["route_A", "route_B"]


def test_coarse_ranker_demotes_tall_wall_and_skips_refused():
    mission = MissionConfig.from_yaml(MISSION_YAML)
    coarse_wall = _make_coarse_map(wall_on_route_a=True)
    ranked_wall = rank_routes(mission.routes, coarse_wall, refused_ids=set())
    assert ranked_wall[0].id == "route_B"

    coarse_clean = _make_coarse_map(wall_on_route_a=False)
    ranked_after_refuse = rank_routes(mission.routes, coarse_clean, refused_ids={"route_A"})
    assert [r.id for r in ranked_after_refuse] == ["route_B"]

    ranked_infeasible = rank_routes(mission.routes, coarse_clean, refused_ids={"route_A", "route_B"})
    assert ranked_infeasible == []


def test_detect_gap_ahead_triggers_before_drop_without_hardcoding():
    mission = MissionConfig.from_yaml(MISSION_YAML)
    coarse = _make_coarse_map()
    route_a = mission.routes[0]

    # Far from cliff at (1.8, 0.0) heading to (6.5, 0.0) -> no gap within 1.45 m.
    found_far, _, _ = detect_gap_ahead(coarse, (1.8, 0.0), route_a, wp_idx=2, lookahead_m=1.45)
    assert not found_far

    # Approaching cliff at (3.1, 0.0) heading to (6.5, 0.0) -> detects Gap A ahead!
    found_near, gap_xy, yaw = detect_gap_ahead(coarse, (3.1, 0.0), route_a, wp_idx=2, lookahead_m=1.45)
    assert found_near
    assert 4.0 <= gap_xy[0] <= 4.8
    assert abs(gap_xy[1]) < 0.1
    assert abs(yaw) < 1e-6


def test_survey_waypoints_cover_route_bbox_and_safe_detour_junction():
    mission = MissionConfig.from_yaml(MISSION_YAML)
    wps = compute_survey_waypoints(mission)
    assert len(wps) == 3
    for x, y, z, _ in wps:
        assert 4.0 <= z <= 5.5
        assert 1.0 <= x <= 8.5
        assert -3.5 <= y <= 0.5

    # Switching from route_A (at 3.1, 0.0) to route_B picks the shared plateau junction (2.5, 0.0) at index 1.
    idx = find_safe_detour_index((3.1, 0.0), mission.routes[0], mission.routes[1])
    assert idx == 1
    assert mission.routes[1].waypoints[idx] == (2.5, 0.0)
