"""Plan 12 Task 3: Banked landing tolerance and chained stepping-stone sequencing tests."""

from __future__ import annotations

import math

from grid_map_msgs.msg import GridMap
from std_msgs.msg import Float32MultiArray, MultiArrayDimension

from dog_bird_interfaces.msg import RouteDecision
from dog_bird_planner.envelope import JumpEnvelope
from dog_bird_planner.gap_analyzer import assess_gap_from_grid_map


def _make_banked_or_chained_map(
    *,
    near_edge_x: float = 3.0,
    gap_w: float = 0.45,
    landing_z: float = -0.25,
    bank_deg: float = 0.0,
    stone_len: float | None = None,
    second_gap_w: float = 0.45,
    res: float = 0.05,
) -> GridMap:
    cx, cy, lx, ly = 4.0, 2.0, 6.0, 4.0
    rows = int(round(lx / res))
    cols = int(round(ly / res))
    elev = [float("nan")] * (rows * cols)
    var = [0.002] * (rows * cols)
    tan_b = math.tan(math.radians(bank_deg))
    far_x = near_edge_x + gap_w

    for r in range(rows):
        wx = (cx + 0.5 * lx) - (r + 0.5) * res
        for c in range(cols):
            wy = (cy + 0.5 * ly) - (c + 0.5) * res
            idx = c * rows + r
            if wx <= near_edge_x:
                elev[idx] = 0.0
            elif wx < far_x:
                elev[idx] = -2.0
            elif stone_len is not None and wx < far_x + stone_len:
                elev[idx] = landing_z + (wy - cy) * tan_b
            elif stone_len is not None and wx < far_x + stone_len + second_gap_w:
                elev[idx] = -2.0
            else:
                elev[idx] = landing_z + (wy - cy) * tan_b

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
        arr.data = [float(v) for v in data]
        msg.data.append(arr)
    return msg


def _make_test_envelope() -> JumpEnvelope:
    return JumpEnvelope(
        robot="go2_edu",
        min_success_rate=0.90,
        roughness_bins=(0.0, 0.02, 0.04),
        drop_bins=(0.05, 0.15, 0.25, 0.40),
        max_gap_grid=(
            (0.55, 0.55, 0.55, 0.50),
            (0.55, 0.55, 0.55, 0.50),
            (0.50, 0.50, 0.50, 0.45),
        ),
    )


def test_banked_15deg_landing_accepted_without_false_roughness_rejection():
    """A clean +15 deg banked landing is accepted and reports measured_bank_deg ~ +15 deg."""
    env = _make_test_envelope()
    gm = _make_banked_or_chained_map(gap_w=0.45, landing_z=-0.25, bank_deg=15.0)
    res = assess_gap_from_grid_map(gm, dog_xy=(2.5, 2.0), jump_yaw=0.0, envelope=env, allow_runup=False)
    assert res.decision == RouteDecision.DECISION_JUMP, f"Expected JUMP on +15 deg banked slab, got {res.reason}"
    assert 12.0 <= abs(res.measured_bank_deg) <= 17.0
    assert res.measured_roughness_m < 0.03


def test_chained_stepping_stone_sequence():
    """Review Focus #3: Chained stepping stones detect stone bounds and reduce inter-jump settle dwell cleanly."""
    from dog_bird_planner.dog_commander import ChainedParkourSequencer

    env = _make_test_envelope()
    gm = _make_banked_or_chained_map(gap_w=0.40, landing_z=-0.15, stone_len=1.00, second_gap_w=0.45)
    res = assess_gap_from_grid_map(gm, dog_xy=(2.5, 2.0), jump_yaw=0.0, envelope=env, allow_runup=False)
    assert res.decision == RouteDecision.DECISION_JUMP, f"Expected JUMP on stone 1, got {res.reason}"
    assert res.is_chained_stone is True
    assert res.landing_target is not None
    # Landing target must stay centered on the 1.0 m stone (x in [3.40, 4.40])
    assert 3.65 <= res.landing_target[0] <= 4.10

    # Sequencer reduces inter-jump settle dwell (0.8 s vs 2.0 s final hold) and advances cleanly
    seq = ChainedParkourSequencer(inter_jump_dwell_s=0.8, final_hold_s=2.0)
    assert seq.required_settle_dwell_s(is_chained_stone=True) == 0.8
    assert seq.required_settle_dwell_s(is_chained_stone=False) == 2.0
    assert not seq.can_advance(settled_duration_s=0.5, is_chained_stone=True, upright=True, speed_mps=0.10)
    assert seq.can_advance(settled_duration_s=0.85, is_chained_stone=True, upright=True, speed_mps=0.10)
    assert not seq.can_advance(settled_duration_s=0.85, is_chained_stone=False, upright=True, speed_mps=0.10)
    assert seq.can_advance(settled_duration_s=2.05, is_chained_stone=False, upright=True, speed_mps=0.10)
