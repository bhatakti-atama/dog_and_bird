"""Unit tests for MissionStateMachine (happy path, infeasible path, safe detour) — Plan 6 Task 6."""

from __future__ import annotations

from pathlib import Path

from dog_bird_interfaces.msg import RouteDecision

from dog_bird_planner.envelope import JumpEnvelope
from dog_bird_planner.mission_manager import MissionState, MissionStateMachine
from dog_bird_planner.route_planner import MissionConfig

from test_gap_analyzer import _make_gap_grid_map
from test_route_planner import _make_coarse_map

REPO_ROOT = Path(__file__).resolve().parents[4]
MISSION_YAML = REPO_ROOT / "config" / "missions" / "stage4_canyon.yaml"
ENVELOPE_YAML = REPO_ROOT / "config" / "jump_envelope.yaml"


def _run_survey(fsm: MissionStateMachine, coarse):
    t = 0.0
    # 1. WAIT_FOR_LOCK -> SURVEY
    out = fsm.step(t, (1.5, 0.0, 0.32, 0.0), 0.05, (0.8, 0.0, 1.8), None, None)
    assert out.state == MissionState.SURVEY
    # 2. Fly through all 3 survey waypoints
    for wp in fsm.survey_wps:
        t += 1.0
        out = fsm.step(t, (1.5, 0.0, 0.32, 0.0), 0.05, (wp[0], wp[1], wp[2]), coarse, None)
        t += 2.0
        out = fsm.step(t, (1.5, 0.0, 0.32, 0.0), 0.05, (wp[0], wp[1], wp[2]), coarse, None)
    assert out.state == MissionState.RETURN_FROM_SURVEY
    # 3. Return to BUDDY -> RANK_ROUTES -> FOLLOW_ROUTE (route_A)
    t += 1.0
    out = fsm.step(t, (1.5, 0.0, 0.32, 0.0), 0.05, (1.0, 0.0, 1.8), coarse, None)
    assert out.state == MissionState.RANK_ROUTES
    t += 0.2
    out = fsm.step(t, (1.5, 0.0, 0.32, 0.0), 0.05, (1.0, 0.0, 1.8), coarse, None)
    assert out.state == MissionState.FOLLOW_ROUTE
    assert fsm.active_route is not None and fsm.active_route.id == "route_A"
    return t


def test_mission_happy_path_survey_refuse_detour_jump_target():
    mission = MissionConfig.from_yaml(MISSION_YAML)
    env = JumpEnvelope.from_yaml(ENVELOPE_YAML)
    fsm = MissionStateMachine(mission, env, survey_dwell_s=1.0, scout_dwell_s=2.0)
    coarse = _make_coarse_map()
    decisions = []

    t = _run_survey(fsm, coarse)

    # Pass junction (2.5, 0.0) -> approach Gap A at (3.1, 0.0) -> triggers SCOUT_GAP + anchor_center
    t += 1.0
    out = fsm.step(t, (2.5, 0.0, 0.32, 0.0), 0.05, (2.0, -0.8, 1.8), coarse, None)
    assert out.state == MissionState.FOLLOW_ROUTE
    t += 1.0
    out = fsm.step(t, (3.1, 0.0, 0.32, 0.0), 0.05, (2.6, -0.8, 1.8), coarse, None)
    assert out.state == MissionState.SCOUT_GAP
    assert out.anchor_center is not None

    # Scout Gap A (1.30 m wide > 1.00 m run-up max) -> DECISION_REFUSE -> RANK_ROUTES
    fine_a = _make_gap_grid_map(gap_width=1.30, drop=0.25, roughness=0.02, near_edge_x=4.0, center_y=0.0)
    t += 2.5
    out = fsm.step(t, (3.1, 0.0, 0.32, 0.0), 0.05, (4.3, 0.0, 1.6), coarse, fine_a)
    assert out.route_decision is not None
    decisions.append(out.route_decision)
    assert out.route_decision[0] == "route_A"
    assert out.route_decision[5] == RouteDecision.DECISION_REFUSE
    assert out.state == MissionState.RANK_ROUTES

    # Re-rank -> picks route_B and sets wp_idx to safe plateau junction (2.5, 0.0)!
    t += 0.2
    out = fsm.step(t, (3.1, 0.0, 0.32, 0.0), 0.05, (2.6, -0.8, 1.8), coarse, fine_a)
    assert out.state == MissionState.FOLLOW_ROUTE
    assert fsm.active_route is not None and fsm.active_route.id == "route_B"
    assert fsm.active_route.waypoints[fsm.wp_idx] == (2.5, 0.0)

    # Detour to (2.5, 0.0) -> (2.5, -3.0) -> approach Gap B at (3.1, -3.0)
    t += 1.0
    out = fsm.step(t, (2.5, 0.0, 0.32, -1.57), 0.05, (2.0, 0.0, 1.8), coarse, fine_a)
    assert out.state == MissionState.FOLLOW_ROUTE
    t += 1.0
    out = fsm.step(t, (2.5, -3.0, 0.32, 0.0), 0.05, (2.0, -3.0, 1.8), coarse, fine_a)
    assert out.state == MissionState.FOLLOW_ROUTE
    t += 1.0
    out = fsm.step(t, (3.1, -3.0, 0.32, 0.0), 0.05, (2.6, -3.8, 1.8), coarse, fine_a)
    assert out.state == MissionState.SCOUT_GAP
    assert out.anchor_center is not None

    # Scout Gap B (0.45 m, 0.25 m drop, 0.02 m rough) -> DECISION_JUMP + jump_goal!
    fine_b = _make_gap_grid_map(gap_width=0.45, drop=0.25, roughness=0.02, near_edge_x=4.0, center_y=-3.0)
    t += 2.5
    out = fsm.step(t, (3.1, -3.0, 0.32, 0.0), 0.05, (4.3, -3.0, 1.6), coarse, fine_b)
    assert out.route_decision is not None
    decisions.append(out.route_decision)
    assert out.route_decision[0] == "route_B"
    assert out.route_decision[5] == RouteDecision.DECISION_JUMP
    assert out.jump_goal is not None
    assert out.state == MissionState.EXECUTING_JUMP

    # Jump succeeds -> resumes FOLLOW_ROUTE -> reaches GPS target (8.2, 0.0) -> MISSION_COMPLETE!
    t += 5.0
    out = fsm.step(t, (4.90, -3.0, 0.07, 0.0), 0.05, (4.4, -3.8, 1.8), coarse, fine_b, jump_result=(True, True))
    assert out.state == MissionState.FOLLOW_ROUTE
    t += 5.0
    out = fsm.step(t, (8.10, 0.05, 0.07, 0.0), 0.05, (7.6, -0.8, 1.8), coarse, fine_b)
    assert out.state == MissionState.MISSION_COMPLETE
    assert [d[5] for d in decisions] == [RouteDecision.DECISION_REFUSE, RouteDecision.DECISION_JUMP]


def test_mission_all_routes_refused_ends_infeasible():
    mission = MissionConfig.from_yaml(MISSION_YAML)
    env = JumpEnvelope.from_yaml(ENVELOPE_YAML)
    fsm = MissionStateMachine(mission, env, survey_dwell_s=1.0, scout_dwell_s=2.0)
    coarse = _make_coarse_map()
    t = _run_survey(fsm, coarse)

    # Refuse route_A (1.30 m > 1.00 m run-up max): pass junction (2.5, 0.0) -> approach Gap A at (3.1, 0.0)
    t += 1.0
    fsm.step(t, (2.5, 0.0, 0.32, 0.0), 0.05, (2.0, -0.8, 1.8), coarse, None)
    t += 1.0
    out = fsm.step(t, (3.1, 0.0, 0.32, 0.0), 0.05, (2.6, -0.8, 1.8), coarse, None)
    assert out.state == MissionState.SCOUT_GAP
    fine_a = _make_gap_grid_map(gap_width=1.30, drop=0.25, roughness=0.02, near_edge_x=4.0, center_y=0.0)
    t += 2.5
    out = fsm.step(t, (3.1, 0.0, 0.32, 0.0), 0.05, (4.3, 0.0, 1.6), coarse, fine_a)
    assert out.route_decision is not None and out.route_decision[5] == RouteDecision.DECISION_REFUSE
    assert out.jump_goal is None

    # Switch to route_B, approach Gap B (also 1.30 m!) -> Refuse -> MISSION_INFEASIBLE
    t += 0.2
    fsm.step(t, (3.1, 0.0, 0.32, 0.0), 0.05, (2.6, -0.8, 1.8), coarse, fine_a)
    t += 1.0
    fsm.step(t, (2.5, 0.0, 0.32, -1.57), 0.05, (2.0, 0.0, 1.8), coarse, fine_a)
    t += 1.0
    fsm.step(t, (2.5, -3.0, 0.32, 0.0), 0.05, (2.0, -3.0, 1.8), coarse, fine_a)
    t += 1.0
    out = fsm.step(t, (3.1, -3.0, 0.32, 0.0), 0.05, (2.6, -3.8, 1.8), coarse, fine_a)
    assert out.state == MissionState.SCOUT_GAP

    fine_b_wide = _make_gap_grid_map(gap_width=1.30, drop=0.25, roughness=0.02, near_edge_x=4.0, center_y=-3.0)
    t += 2.5
    out = fsm.step(t, (3.1, -3.0, 0.32, 0.0), 0.05, (4.3, -3.0, 1.6), coarse, fine_b_wide)
    assert out.route_decision is not None and out.route_decision[5] == RouteDecision.DECISION_REFUSE
    assert out.jump_goal is None

    t += 0.2
    out = fsm.step(t, (3.1, -3.0, 0.32, 0.0), 0.05, (2.6, -3.8, 1.8), coarse, fine_b_wide)
    assert out.state == MissionState.MISSION_INFEASIBLE
    assert out.route_decision is not None and out.route_decision[5] == RouteDecision.DECISION_INFEASIBLE
    assert out.jump_goal is None
