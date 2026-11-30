"""Unit tests for dog_commander and bird_flight control laws."""

import math
from dog_bird_planner.dog_commander import compute_walk_twist
from dog_bird_planner.bird_flight import compute_buddy_cmd


def test_dog_commander_walk_twist_forward_and_clamped():
    vx, vy, wz, dist, yaw_err = compute_walk_twist(0.0, 0.0, 0.0, 2.0, 0.0, 0.0)
    assert math.isclose(dist, 2.0)
    assert math.isclose(yaw_err, 0.0)
    assert math.isclose(vx, 0.8)  # clamped
    assert math.isclose(vy, 0.0)
    assert math.isclose(wz, 0.0)


def test_bird_flight_buddy_offset_and_clamping():
    vx, vy, vz, wz = compute_buddy_cmd((0.0, 0.0, 0.0), 0.0, (2.0, 2.0, 0.3), 0.0)
    assert vx == 0.9
    assert vy == 0.9
    assert vz == 0.6
    assert -0.6 <= wz <= 0.6
