"""Unit tests for Plan 10b energy-aware route ranking and JumpEnvelope energy estimation."""

from __future__ import annotations

from pathlib import Path

from grid_map_msgs.msg import GridMap
from std_msgs.msg import Float32MultiArray, MultiArrayDimension

from dog_bird_planner.envelope import JumpEnvelope
from dog_bird_planner.route_planner import (
    CandidateRoute,
    estimate_route_energy_j,
    rank_routes,
)


def _make_coarse_map(
    rows: int = 40,
    cols: int = 40,
    res: float = 0.25,
    center_x: float = 5.0,
    center_y: float = 0.0,
    z_fn=None,
) -> GridMap:
    msg = GridMap()
    msg.info.resolution = res
    msg.info.length_x = rows * res
    msg.info.length_y = cols * res
    msg.info.pose.position.x = center_x
    msg.info.pose.position.y = center_y
    msg.layers = ["elevation", "variance"]

    elev = Float32MultiArray()
    elev.layout.dim = [
        MultiArrayDimension(label="column_index", size=cols, stride=cols * rows),
        MultiArrayDimension(label="row_index", size=rows, stride=rows),
    ]
    var = Float32MultiArray()
    var.layout.dim = elev.layout.dim

    elev_data = [0.0] * (rows * cols)
    var_data = [0.001] * (rows * cols)
    for c in range(cols):
        wy = (center_y + 0.5 * msg.info.length_y) - (c + 0.5) * res
        for r in range(rows):
            wx = (center_x + 0.5 * msg.info.length_x) - (r + 0.5) * res
            z = float(z_fn(wx, wy)) if z_fn is not None else 0.0
            elev_data[c * rows + r] = z
    elev.data = elev_data
    var.data = var_data
    msg.data = [elev, var]
    return msg


def test_jump_envelope_energy_scales_with_payload_and_runup() -> None:
    repo = Path(__file__).resolve().parents[4]
    env = JumpEnvelope.from_yaml(repo / "config" / "jump_envelope.yaml")

    e_stand_0 = env.estimate_jump_energy_j(0.45, 0.25, is_runup=False, payload_kg=0.0)
    e_stand_3 = env.estimate_jump_energy_j(0.45, 0.25, is_runup=False, payload_kg=3.0)
    e_runup_0 = env.estimate_jump_energy_j(0.90, 0.25, is_runup=True, payload_kg=0.0)

    assert 400.0 <= e_stand_0 <= 600.0
    assert abs(e_stand_3 / e_stand_0 - 1.2) < 1e-6  # (15 + 3) / 15 = 1.2x
    assert e_runup_0 > 2.0 * e_stand_0


def test_energy_routing_prefers_lower_energy_feasible_route_under_3kg_payload() -> None:
    # Route A is shorter (4.0 m) but climbs a +0.35 m step (high climb + jump energy).
    # Route B is slightly longer (5.5 m) and flat (lower total mechanical energy under 3 kg payload).
    r_steep = CandidateRoute(id="steep_short", waypoints=((1.0, 2.0), (5.0, 2.0)))
    r_flat = CandidateRoute(id="flat_detour", waypoints=((1.0, -2.0), (3.5, -2.0), (6.5, -2.0)))

    coarse = _make_coarse_map(z_fn=lambda wx, wy: 0.35 if (wy > 0.5 and wx > 3.0) else 0.0)
    e_steep, w_steep = estimate_route_energy_j(r_steep, coarse, payload_kg=3.0)
    e_flat, w_flat = estimate_route_energy_j(r_flat, coarse, payload_kg=3.0)
    assert not w_steep and not w_flat
    assert e_flat < e_steep

    ranked = rank_routes([r_steep, r_flat], coarse, set(), payload_kg=3.0, energy_aware=True)
    assert ranked[0].id == "flat_detour"


def test_energy_routing_never_picks_infeasible_low_energy_over_feasible_high_energy() -> None:
    # Route A is super short & low energy EXCEPT it has a 0.90 m tall wall blockage (infeasible).
    # Route B is longer & higher energy, but feasible.
    r_blocked = CandidateRoute(id="blocked_short", waypoints=((1.0, 2.0), (4.0, 2.0)))
    r_feasible = CandidateRoute(id="feasible_long", waypoints=((1.0, -2.0), (8.0, -2.0)))

    coarse = _make_coarse_map(z_fn=lambda wx, wy: 0.90 if (wy > 0.5 and 2.2 <= wx <= 2.8) else 0.0)
    ranked = rank_routes(
        [r_blocked, r_feasible],
        coarse,
        set(),
        payload_kg=3.0,
        energy_aware=True,
        route_energy_overrides_j={"blocked_short": 100.0, "feasible_long": 5000.0},
    )
    assert ranked[0].id == "feasible_long"

    # Refused routes are always excluded regardless of energy.
    ranked_refused = rank_routes(
        [r_blocked, r_feasible],
        coarse,
        {"feasible_long"},
        payload_kg=3.0,
        energy_aware=True,
    )
    assert [r.id for r in ranked_refused] == ["blocked_short"]


def test_pit_rebound_does_not_inflate_climb_energy() -> None:
    r = CandidateRoute(id="drop_route", waypoints=((1.0, 0.0), (5.0, 0.0)))
    flat_map = _make_coarse_map(z_fn=lambda wx, wy: 0.0)
    pit_map = _make_coarse_map(z_fn=lambda wx, wy: -1.0 if 2.5 <= wx <= 3.5 else (-0.25 if wx > 3.5 else 0.0))
    e_flat, _ = estimate_route_energy_j(r, flat_map, payload_kg=0.0)
    e_pit, _ = estimate_route_energy_j(r, pit_map, payload_kg=0.0)
    assert abs(e_pit - e_flat) < 1e-6

