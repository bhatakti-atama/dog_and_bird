"""Unit tests for Plan 9 runway analysis, run-up jump dispatch, and standing fallback."""

from __future__ import annotations

import math

from dog_bird_interfaces.msg import RouteDecision
from grid_map_msgs.msg import GridMap
from std_msgs.msg import Float32MultiArray, MultiArrayDimension

from dog_bird_planner.envelope import JumpEnvelope
from dog_bird_planner.gap_analyzer import assess_gap_from_grid_map


def _make_grid_map(
    *,
    cx: float = 4.0,
    cy: float = 2.0,
    lx: float = 8.0,
    ly: float = 3.0,
    res: float = 0.05,
    elev_fn=None,
) -> GridMap:
    rows = int(round(lx / res))
    cols = int(round(ly / res))
    elev = [float("nan")] * (rows * cols)
    var = [0.001] * (rows * cols)
    for c in range(cols):
        wy = (cy + 0.5 * ly) - (c + 0.5) * res
        for r in range(rows):
            wx = (cx + 0.5 * lx) - (r + 0.5) * res
            elev[c * rows + r] = float(elev_fn(wx, wy))
    msg = GridMap()
    msg.info.resolution = res
    msg.info.length_x = lx
    msg.info.length_y = ly
    msg.info.pose.position.x = cx
    msg.info.pose.position.y = cy
    msg.layers = ["elevation", "variance"]
    for data in (elev, var):
        arr = Float32MultiArray()
        arr.layout.dim = [
            MultiArrayDimension(label="column_index", size=cols, stride=rows * cols),
            MultiArrayDimension(label="row_index", size=rows, stride=rows),
        ]
        arr.data = data
        msg.data.append(arr)
    return msg


def _make_envelope() -> JumpEnvelope:
    return JumpEnvelope(
        robot="go2_edu",
        min_success_rate=0.90,
        roughness_bins=(0.0, 0.02, 0.04),
        drop_bins=(-0.20, 0.05, 0.25, 0.40),
        max_gap_grid=(
            (0.05, 0.60, 0.60, 0.50),
            (0.00, 0.50, 0.50, 0.40),
            (-1.0, 0.30, 0.30, 0.00),
        ),
        runup_roughness_bins=(0.0, 0.02, 0.04),
        runup_drop_bins=(-0.40, 0.05, 0.25, 0.40),
        runup_max_gap_grid=(
            (0.35, 1.20, 1.15, 1.00),
            (0.30, 1.10, 1.05, 0.90),
            (0.20, 0.90, 0.85, 0.70),
        ),
        runup_max_hurdle_m=0.14,
        runup_min_runway_m=1.6,
    )


def test_wide_gap_with_long_runway_selects_runup_jump():
    # Near edge at x=4.0, runway from x=1.2..4.0 (2.8 m), 0.90 m gap -> far edge at x=4.90, drop=0.25 m
    gm = _make_grid_map(
        elev_fn=lambda x, y: (
            0.0 if 1.2 <= x <= 4.0 else (-2.0 if 4.0 < x < 4.90 else -0.25)
        )
    )
    res = assess_gap_from_grid_map(gm, dog_xy=(3.5, 2.0), jump_yaw=0.0, envelope=_make_envelope())
    assert res.decision == RouteDecision.DECISION_JUMP
    assert res.use_runup is True
    assert res.runway_length_m >= 2.0
    assert res.takeoff_pose is not None
    # Takeoff pose backs up onto the runway (>= 1.6 m behind near edge x=4.0)
    assert 4.0 - res.takeoff_pose[0] >= 1.55


def test_wide_gap_with_short_runway_is_refused():
    # Runway only 1.0 m long (x=3.0..4.0) -> below 1.6 m min runway -> must refuse 0.90 m gap
    gm = _make_grid_map(
        elev_fn=lambda x, y: (
            -2.0 if x < 3.0 else (0.0 if x <= 4.0 else (-2.0 if x < 4.90 else -0.25))
        )
    )
    res = assess_gap_from_grid_map(gm, dog_xy=(3.5, 2.0), jump_yaw=0.0, envelope=_make_envelope())
    assert res.decision == RouteDecision.DECISION_REFUSE
    assert res.use_runup is False
    assert res.runway_length_m < 1.6


def test_short_gap_prefers_standing_jump_over_runup():
    # 0.45 m gap fits standing envelope -> must NOT trigger run-up unnecessarily
    gm = _make_grid_map(
        elev_fn=lambda x, y: (
            0.0 if 1.2 <= x <= 4.0 else (-2.0 if 4.0 < x < 4.45 else -0.25)
        )
    )
    res = assess_gap_from_grid_map(gm, dog_xy=(3.5, 2.0), jump_yaw=0.0, envelope=_make_envelope())
    assert res.decision == RouteDecision.DECISION_JUMP
    assert res.use_runup is False
    assert res.takeoff_pose is not None
    assert 4.0 - res.takeoff_pose[0] < 0.50


def test_hurdle_lip_014m_forces_runup_when_runway_available():
    # 0.50 m gap with +0.14 m far-side occluder lip -> standing cannot clear (+0.14 m), selects run-up
    def elev_fn(x, y):
        if 1.2 <= x <= 4.0:
            return 0.0
        if 4.0 < x < 4.50:
            return -2.0
        if 4.50 <= x <= 4.65:
            return 0.14  # +0.14 m occluder lip
        return -0.25

    gm = _make_grid_map(elev_fn=elev_fn)
    res = assess_gap_from_grid_map(gm, dog_xy=(3.5, 2.0), jump_yaw=0.0, envelope=_make_envelope())
    assert res.decision == RouteDecision.DECISION_JUMP
    assert res.use_runup is True
    assert math.isclose(res.hurdle_height_m, 0.14, abs_tol=0.02)



def test_backfill_from_coarse_map_fills_runway_nans_without_overwriting_fine():
    from dog_bird_planner.dog_commander import backfill_from_coarse_map
    from dog_bird_planner.gap_analyzer import GridMapAccessor

    fine = _make_grid_map(
        cx=4.0,
        cy=0.0,
        lx=6.0,
        ly=3.0,
        res=0.05,
        elev_fn=lambda x, y: float("nan") if x < 2.5 else (0.02 if x <= 4.0 else -0.25),
    )
    coarse = _make_grid_map(
        cx=4.0,
        cy=0.0,
        lx=12.0,
        ly=6.0,
        res=0.25,
        elev_fn=lambda x, y: 0.0 if x <= 4.0 else -0.24,
    )
    filled = backfill_from_coarse_map(fine, coarse)
    acc = GridMapAccessor(filled)
    ok_runway, z_runway, var_runway = acc.lookup(1.80, 0.0)
    assert ok_runway and math.isclose(z_runway, 0.0, abs_tol=1e-4)
    assert math.isclose(var_runway, 0.000225, abs_tol=1e-6)
    # Fine-map cells that were already finite must NOT be overwritten by coarse values
    ok_fine, z_fine, _ = acc.lookup(3.50, 0.0)
    assert ok_fine and math.isclose(z_fine, 0.02, abs_tol=1e-4)


def test_dynamic_runup_backfill_never_smears_pit():
    from dog_bird_planner.dog_commander import (
        backfill_from_coarse_map,
        compute_runup_backfill_u,
        compute_runup_takeoff_tol,
    )
    from dog_bird_planner.gap_analyzer import GridMapAccessor

    # Verify tight run-up takeoff tolerances: 0.05 m initially, relaxing to 0.08 m after 12 s
    assert math.isclose(compute_runup_takeoff_tol(0.0), 0.05, abs_tol=1e-6)
    assert math.isclose(compute_runup_takeoff_tol(11.9), 0.05, abs_tol=1e-6)
    assert math.isclose(compute_runup_takeoff_tol(12.0), 0.08, abs_tol=1e-6)

    # Case 1: Short runway (1.60 m before cliff at x=4.0 -> takeoff x=2.40, 0.90 m gap -> landing x=5.40, dist=3.00 m)
    # Case 2: Long runway (2.20 m before cliff at x=4.0 -> takeoff x=1.80, 0.90 m gap -> landing x=5.40, dist=3.60 m)
    for runway_m in (1.60, 2.20):
        cliff_x = 4.0
        takeoff_x = cliff_x - runway_m
        landing_x = 5.40
        dist_m = landing_x - takeoff_x
        max_u = compute_runup_backfill_u(dist_m)
        # Must stop strictly before the cliff edge (x = 4.0 -> u = runway_m) so pit cells are never smeared
        assert max_u <= runway_m - 0.10, f"runway={runway_m}, max_u={max_u}"

        # Fine map has NaN on rear approach AND NaN in the chasm pit (4.0 < x < 4.90)
        fine = _make_grid_map(
            cx=4.0,
            cy=0.0,
            lx=8.0,
            ly=3.0,
            res=0.05,
            elev_fn=lambda x, y: (
                float("nan")
                if (x < takeoff_x + 0.80 or (4.0 < x < 4.90))
                else (0.0 if x <= 4.0 else -0.25)
            ),
        )
        # Coarse map smears 0.0 into the chasm pit (common at 0.25 m resolution)
        coarse = _make_grid_map(
            cx=4.0,
            cy=0.0,
            lx=12.0,
            ly=6.0,
            res=0.25,
            elev_fn=lambda x, y: 0.0 if x <= 4.30 else -0.25,
        )
        filled = backfill_from_coarse_map(
            fine,
            coarse,
            takeoff_xy=(takeoff_x, 0.0),
            jump_yaw=0.0,
            max_forward_u=max_u,
        )
        acc = GridMapAccessor(filled)
        # Rear runway NaN must be backfilled
        ok_rear, z_rear, _ = acc.lookup(takeoff_x + 0.10, 0.0)
        assert ok_rear and math.isclose(z_rear, 0.0, abs_tol=1e-4)
        # Chasm pit ahead of cliff edge must remain NaN (never smeared by coarse map)
        ok_pit, _, _ = acc.lookup(4.15, 0.0)
        assert not ok_pit, f"Coarse backfill smeared into chasm pit for runway={runway_m}"


def test_runup_momentum_handoff_u_bounds():
    """Mid-stride momentum handoff must trigger ~0.90 m before cliff edge and never overshoot on short runways."""
    from dog_bird_planner.dog_commander import compute_runup_handoff_u

    # Full 2.20 m runway + 0.95 m gap + 0.55 m landing = 3.70 m -> sprint 1.30 m (handoff 0.90 m before edge)
    assert math.isclose(compute_runup_handoff_u(3.70), 1.30, abs_tol=1e-6)
    # Full 2.20 m runway + 0.20 m step-up + 0.55 m landing = 2.95 m -> sprint 1.30 m (handoff 0.90 m before ledge)
    assert math.isclose(compute_runup_handoff_u(2.95), 1.30, abs_tol=1e-6)
    # Short runway (dist = 2.40 m) -> capped safely before edge
    assert compute_runup_handoff_u(2.40) <= 0.85 + 1e-6

