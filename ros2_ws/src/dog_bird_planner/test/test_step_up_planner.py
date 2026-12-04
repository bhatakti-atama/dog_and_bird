"""Plan 8 Task 3: Unit tests for step-up ledge envelope, coarse detection, fine analysis & multi-jump FSM."""

from __future__ import annotations

import math

import pytest
from dog_bird_interfaces.msg import RouteDecision
from grid_map_msgs.msg import GridMap
from std_msgs.msg import Float32MultiArray, MultiArrayDimension

from dog_bird_planner.envelope import JumpEnvelope
from dog_bird_planner.gap_analyzer import assess_gap_from_grid_map
from dog_bird_planner.mission_manager import MissionState, MissionStateMachine
from dog_bird_planner.route_planner import CandidateRoute, MissionConfig, detect_gap_ahead, rank_routes


def _make_grid_map(
    cx: float,
    cy: float,
    lx: float,
    ly: float,
    res: float,
    fn,
) -> GridMap:
    rows = int(round(lx / res))
    cols = int(round(ly / res))
    elev = [float("nan")] * (rows * cols)
    var = [0.0002] * (rows * cols)
    for c in range(cols):
        wy = (cy + 0.5 * ly) - (c + 0.5) * res
        for r in range(rows):
            wx = (cx + 0.5 * lx) - (r + 0.5) * res
            elev[c * rows + r] = float(fn(wx, wy))
    msg = GridMap()
    msg.info.resolution = res
    msg.info.length_x = lx
    msg.info.length_y = ly
    msg.info.pose.position.x = cx
    msg.info.pose.position.y = cy
    msg.layers = ["elevation", "variance"]
    for arr in (elev, var):
        ma = Float32MultiArray()
        ma.layout.dim = [
            MultiArrayDimension(label="column_index", size=cols, stride=rows * cols),
            MultiArrayDimension(label="row_index", size=rows, stride=rows),
        ]
        ma.data = arr
        msg.data.append(ma)
    return msg


def _sample_unified_envelope() -> JumpEnvelope:
    return JumpEnvelope(
        robot="go2_edu",
        min_success_rate=0.9,
        roughness_bins=(0.0, 0.02, 0.04),
        drop_bins=(-0.25, -0.20, -0.15, 0.05, 0.15, 0.25, 0.40),
        max_gap_grid=(
            (0.0, 0.10, 0.10, 0.40, 0.50, 0.50, 0.40),
            (-1.0, 0.05, 0.10, 0.40, 0.50, 0.50, 0.20),
            (-1.0, -1.0, -1.0, 0.00, 0.20, 0.20, 0.00),
        ),
    )


def test_envelope_accepts_measured_step_up_and_refuses_too_high():
    env = _sample_unified_envelope()
    ok_20, reason_20 = env.is_jumpable(width_m=0.0, drop_m=-0.20, roughness_m=0.02)
    assert ok_20, reason_20

    ok_25, reason_25 = env.is_jumpable(width_m=0.0, drop_m=-0.25, roughness_m=0.0)
    assert ok_25, reason_25

    ok_high, _ = env.is_jumpable(width_m=0.0, drop_m=-0.50, roughness_m=0.0)
    assert not ok_high

    # Drop-down behavior remains intact.
    ok_drop, _ = env.is_jumpable(width_m=0.45, drop_m=0.25, roughness_m=0.02)
    assert ok_drop
    ok_wide, _ = env.is_jumpable(width_m=0.80, drop_m=0.25, roughness_m=0.02)
    assert not ok_wide


def test_coarse_detects_step_up_ledge_without_wall_penalty():
    # Lower terrace at z = -0.25 for x < 8.0, elevated GPS target ledge at z = -0.03 (+0.22 m rise) for x >= 8.0.
    coarse = _make_grid_map(
        cx=5.0,
        cy=0.0,
        lx=12.0,
        ly=6.0,
        res=0.25,
        fn=lambda x, y: -0.03 if x >= 8.0 else -0.25,
    )
    r_direct = CandidateRoute(id="route_A", waypoints=((6.5, 0.0), (8.8, 0.0)))
    r_long = CandidateRoute(id="route_B", waypoints=((6.5, 0.0), (6.5, -2.5), (8.8, -2.5), (8.8, 0.0)))
    ranked = rank_routes([r_direct, r_long], coarse, refused_ids=set())
    # +0.22 m jumpable ledge must NOT trigger the +100 m tall-wall penalty.
    assert ranked[0].id == "route_A"

    found, obs_xy, yaw = detect_gap_ahead(coarse, (7.0, 0.0), r_direct, wp_idx=1, lookahead_m=1.40)
    assert found
    assert 7.7 <= obs_xy[0] <= 8.3
    assert abs(yaw) < 0.05


def test_fine_map_measures_and_decides_step_up():
    env = _sample_unified_envelope()
    # Jumpable +0.20 m step-up at x = 8.0 (from z = -0.25 to z = -0.05).
    fine_ok = _make_grid_map(
        cx=8.0,
        cy=0.0,
        lx=4.0,
        ly=4.0,
        res=0.05,
        fn=lambda x, y: -0.05 if x >= 8.0 else -0.25,
    )
    a_ok = assess_gap_from_grid_map(fine_ok, (7.1, 0.0), 0.0, env)
    assert a_ok.decision == RouteDecision.DECISION_JUMP, a_ok.reason
    assert a_ok.measured_drop_m == pytest.approx(-0.20, abs=0.04)
    assert a_ok.takeoff_pose is not None and a_ok.landing_target is not None
    assert 7.50 <= a_ok.takeoff_pose[0] <= 7.80
    assert 8.30 <= a_ok.landing_target[0] <= 8.60
    assert a_ok.landing_target[2] == pytest.approx(-0.05, abs=0.03)

    # Unjumpable +0.50 m wall at x = 8.0 -> REFUSE.
    fine_wall = _make_grid_map(
        cx=8.0,
        cy=0.0,
        lx=4.0,
        ly=4.0,
        res=0.05,
        fn=lambda x, y: 0.25 if x >= 8.0 else -0.25,
    )
    a_ref = assess_gap_from_grid_map(fine_wall, (7.1, 0.0), 0.0, env)
    assert a_ref.decision == RouteDecision.DECISION_REFUSE


def test_mission_complete_requires_elevated_target_z():
    env = _sample_unified_envelope()
    mission = MissionConfig(
        mission_id="stepup_test",
        frame_id="map",
        survey_altitude_m=4.8,
        target_xyz_yaw=(8.5, 0.0, -0.05, 0.0),
        routes=(CandidateRoute(id="route_B", waypoints=((6.5, 0.0), (8.5, 0.0))),),
    )
    fsm = MissionStateMachine(mission, env)
    fsm.state = MissionState.FOLLOW_ROUTE
    fsm.active_route = mission.routes[0]
    fsm.wp_idx = 1

    # Dog within XY tolerance (8.3, 0.0) but still on lower terrace (z_base = 0.05 -> ground = -0.25, 0.20 m below target).
    out_low = fsm.step(10.0, (8.3, 0.0, 0.05, 0.0), 0.01, (8.0, 0.0, 1.5), None, None)
    assert out_low.state != MissionState.MISSION_COMPLETE

    # Dog on top of elevated terrace (z_base = 0.27 -> ground = -0.05, matches target_z = -0.05).
    out_high = fsm.step(11.0, (8.4, 0.0, 0.27, 0.0), 0.01, (8.0, 0.0, 1.8), None, None)
    assert out_high.state == MissionState.MISSION_COMPLETE


def test_align_map_z_datum_preserves_lower_terrace_takeoff_z():
    from dog_bird_planner.dog_commander import align_map_z_datum

    # Dog stands on lower terrace at z = -0.25 with +0.06 m Bird VIO z-drift (map reads -0.19 on near, +0.01 on +0.20 ledge).
    gm = _make_grid_map(
        cx=8.0,
        cy=0.0,
        lx=4.0,
        ly=4.0,
        res=0.05,
        fn=lambda x, y: 0.01 if x >= 8.0 else -0.19,
    )
    aligned = align_map_z_datum(gm, (7.6, 0.0), jump_yaw=0.0, expected_takeoff_z=-0.25)
    from dog_bird_planner.gap_analyzer import GridMapAccessor

    acc = GridMapAccessor(aligned)
    _, z_near, _ = acc.lookup(7.6, 0.0)
    _, z_ledge, _ = acc.lookup(8.4, 0.0)
    assert z_near == pytest.approx(-0.25, abs=0.01)
    assert z_ledge == pytest.approx(-0.05, abs=0.01)
