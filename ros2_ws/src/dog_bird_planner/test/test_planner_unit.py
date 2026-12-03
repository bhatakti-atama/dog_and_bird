"""Unit tests for dog_commander and bird_flight control laws and map readiness."""

import math
from grid_map_msgs.msg import GridMap
from std_msgs.msg import Float32MultiArray, MultiArrayDimension

from dog_bird_planner.bird_flight import (
    compute_buddy_cmd,
    compute_jump_vantage_cmd,
    compute_scout_landing_cmd,
    compute_survey_cmd,
)
from dog_bird_planner.dog_commander import check_map_readiness, compute_walk_twist


def _make_grid_map(fill_near: bool, fill_land: bool, var_val: float = 0.001) -> GridMap:
    res = 0.05
    lx, ly = 10.0, 6.0
    cx, cy = 4.5, 2.0
    rows = int(round(lx / res))
    cols = int(round(ly / res))
    elev = [float("nan")] * (rows * cols)
    var = [float("nan")] * (rows * cols)
    for c in range(cols):
        wy = (cy + 0.5 * ly) - (c + 0.5) * res
        for r in range(rows):
            wx = (cx + 0.5 * lx) - (r + 0.5) * res
            if fill_near and 3.0 <= wx <= 4.0 and 1.0 <= wy <= 3.0:
                elev[c * rows + r] = 0.0
                var[c * rows + r] = var_val
            if fill_land and 4.5 <= wx <= 5.5 and 1.0 <= wy <= 3.0:
                elev[c * rows + r] = -0.15
                var[c * rows + r] = var_val

    msg = GridMap()
    msg.info.resolution = res
    msg.info.length_x = lx
    msg.info.length_y = ly
    msg.info.pose.position.x = cx
    msg.info.pose.position.y = cy
    msg.layers = ["elevation", "variance"]

    def _arr(vals):
        a = Float32MultiArray()
        a.layout.dim = [
            MultiArrayDimension(label="column_index", size=cols, stride=rows * cols),
            MultiArrayDimension(label="row_index", size=rows, stride=rows),
        ]
        a.data = vals
        return a

    msg.data = [_arr(elev), _arr(var)]
    return msg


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
    assert -1.0 <= wz <= 1.0


def test_scout_landing_command():
    # Bird starts at (3.5, 1.2, 1.5), landing target at (4.95, 2.0, -0.15) -> hover at (4.05, 2.0, 1.60)
    vx, vy, vz, wz = compute_scout_landing_cmd((3.5, 1.2, 1.5), 0.0, (4.95, 2.0, -0.15))
    assert vx > 0.0
    assert vy > 0.0
    assert vz > 0.0
    assert wz > 0.0  # yaw toward +Y target

    # Once at hover point facing +X, velocity commands are near zero.
    vx0, vy0, vz0, wz0 = compute_scout_landing_cmd((4.05, 2.0, 1.60), 0.0, (4.95, 2.0, -0.15))
    assert abs(vx0) < 1e-6
    assert abs(vy0) < 1e-6
    assert abs(vz0) < 1e-6
    assert abs(wz0) < 1e-6


def test_map_readiness_requires_near_and_landing_coverage():
    # Dog-only map (missing landing) -> NOT ready
    ready_dog_only, st1 = check_map_readiness(_make_grid_map(True, False), (3.70, 2.0), (4.95, 2.0))
    assert not ready_dog_only
    assert st1["near_cov"] >= 0.95
    assert st1["land_cov"] == 0.0

    # Complete map with excessive variance -> NOT ready
    ready_noisy, _ = check_map_readiness(_make_grid_map(True, True, var_val=0.10), (3.70, 2.0), (4.95, 2.0))
    assert not ready_noisy

    # Complete low-variance fused map -> READY
    ready_ok, st_ok = check_map_readiness(_make_grid_map(True, True, var_val=0.002), (3.70, 2.0), (4.95, 2.0))
    assert ready_ok
    assert st_ok["near_cov"] >= 0.95
    assert st_ok["land_cov"] >= 0.95


def test_rotated_jump_heading_roi_and_scout():
    # +90 deg (+Y) jump heading: scout hover sits 0.90 m behind target along -Y facing +Y.
    vx, vy, vz, wz = compute_scout_landing_cmd(
        (2.0, 4.05, 1.60), math.pi / 2, (2.0, 4.95, -0.15), jump_yaw=math.pi / 2
    )
    assert abs(vx) < 1e-6
    assert abs(vy) < 1e-6
    assert abs(vz) < 1e-6
    assert abs(wz) < 1e-6

    # Rotated map readiness for +Y jump: takeoff at (4.5, 1.0), landing at (4.5, 2.25).
    res = 0.05
    lx, ly = 10.0, 6.0
    cx, cy = 4.5, 2.0
    rows, cols = int(round(lx / res)), int(round(ly / res))
    elev = [float("nan")] * (rows * cols)
    var = [float("nan")] * (rows * cols)
    for c in range(cols):
        wy = (cy + 0.5 * ly) - (c + 0.5) * res
        for r in range(rows):
            wx = (cx + 0.5 * lx) - (r + 0.5) * res
            if 4.0 <= wx <= 5.0 and 0.6 <= wy <= 1.4:
                elev[c * rows + r] = 0.0
                var[c * rows + r] = 0.001
            if 4.0 <= wx <= 5.0 and 1.8 <= wy <= 2.7:
                elev[c * rows + r] = -0.15
                var[c * rows + r] = 0.001

    msg = GridMap()
    msg.info.resolution = res
    msg.info.length_x = lx
    msg.info.length_y = ly
    msg.info.pose.position.x = cx
    msg.info.pose.position.y = cy
    msg.layers = ["elevation", "variance"]

    def _arr(vals):
        a = Float32MultiArray()
        a.layout.dim = [
            MultiArrayDimension(label="column_index", size=cols, stride=rows * cols),
            MultiArrayDimension(label="row_index", size=rows, stride=rows),
        ]
        a.data = vals
        return a

    msg.data = [_arr(elev), _arr(var)]
    ready, stats = check_map_readiness(msg, (4.5, 1.0), (4.5, 2.25))
    assert ready, stats
    assert stats["near_cov"] >= 0.95
    assert stats["land_cov"] >= 0.95


def test_survey_cmd_climbs_and_clamps_velocity():
    # Climb from z=1.8 to survey altitude z=4.8 while moving horizontally.
    vx, vy, vz, wz = compute_survey_cmd((0.8, 0.0, 1.8), 0.0, (4.5, -1.5, 4.8), target_yaw=0.0)
    assert math.isclose(vx, 1.2)  # clamped max_xy_speed
    assert vy < 0.0
    assert math.isclose(vz, 0.8)  # clamped max_z_speed
    assert abs(wz) < 1e-6

    # At survey waypoint, all velocity commands settle to zero.
    vx0, vy0, vz0, wz0 = compute_survey_cmd((4.5, -1.5, 4.8), 0.5, (4.5, -1.5, 4.8), target_yaw=0.5)
    assert abs(vx0) < 1e-6
    assert abs(vy0) < 1e-6
    assert abs(vz0) < 1e-6
    assert abs(wz0) < 1e-6


def test_jump_vantage_cmd_sees_takeoff_and_landing():
    # Takeoff at (3.70, -3.0), landing at (4.90, -3.0, -0.25), jump_yaw=0.0:
    # Midpoint is (4.30, -3.0), lateral offset places Bird to the side & above looking at midpoint.
    vx, vy, vz, wz = compute_jump_vantage_cmd(
        (4.30, -3.0, 1.5), 0.0, (3.70, -3.0), (4.90, -3.0, -0.25), jump_yaw=0.0
    )
    assert vy < 0.0  # moves to lateral vantage (-Y side)
    assert vz > 0.0  # climbs slightly for wide FOV covering both takeoff & landing
    assert -1.0 <= vx <= 1.0
    assert -0.8 <= wz <= 0.8
