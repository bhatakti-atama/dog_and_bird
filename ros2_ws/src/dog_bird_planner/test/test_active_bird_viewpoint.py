"""Plan 12 Task 3: Active Bird viewpoint planner & AprilTag occlusion recovery tests."""

from __future__ import annotations

import math

from grid_map_msgs.msg import GridMap
from std_msgs.msg import Float32MultiArray, MultiArrayDimension


def _make_grid_map(
    cx: float = 4.0,
    cy: float = 2.0,
    lx: float = 6.0,
    ly: float = 6.0,
    res: float = 0.10,
    default_elev: float = -0.25,
    default_var: float = 0.08,
) -> GridMap:
    rows = int(round(lx / res))
    cols = int(round(ly / res))
    msg = GridMap()
    msg.info.resolution = res
    msg.info.length_x = lx
    msg.info.length_y = ly
    msg.info.pose.position.x = cx
    msg.info.pose.position.y = cy
    msg.layers = ["elevation", "variance"]
    for val in (default_elev, default_var):
        arr = Float32MultiArray()
        arr.layout.dim = [
            MultiArrayDimension(label="column_index", size=cols, stride=rows * cols),
            MultiArrayDimension(label="row_index", size=rows, stride=rows),
        ]
        arr.data = [float(val)] * (rows * cols)
        msg.data.append(arr)
    return msg


def test_bird_avoids_overhang_and_reduces_variance():
    """Review Focus #1: Active viewpoint avoids canyon overhang (>= 0.6 m clearance) and selects unoccluded low-var vantage."""
    from dog_bird_planner.active_viewpoint import ActiveViewpointPlanner, OverhangBox

    # Place a canyon rock overhang right over the nominal scout hover position (x=3.1, y=2.0, z=1.5..2.5)
    overhang = OverhangBox(x_min=2.4, x_max=3.8, y_min=1.3, y_max=2.7, z_min=1.2, z_max=2.8)
    grid = _make_grid_map(cx=4.0, cy=2.0, default_elev=-0.25, default_var=0.09)

    planner = ActiveViewpointPlanner(clearance_m=0.60)
    res = planner.select_viewpoint(
        bird_xyz=(2.0, 2.0, 1.8),
        target_xyz=(4.0, 2.0, -0.25),
        jump_yaw=0.0,
        grid_map=grid,
        obstacles=(overhang,),
    )
    assert res.shifted_for_overhang, "Expected planner to shift away from occluded nominal scout position"
    # Verify >= 0.60 m clearance from overhang AABB
    assert overhang.distance_to_point(res.target_xyz) >= 0.60 - 1e-6
    # Verify line of sight from chosen viewpoint to landing target is not blocked by the overhang
    assert not overhang.blocks_segment(res.target_xyz, (4.0, 2.0, -0.25))
    assert res.expected_var_reduction > 0.0


def test_apriltag_occlusion_recovery_and_timeout_halt():
    """Review Focus #2: >0.5 s tag loss triggers bounded re-acquisition arc; >2.0 s safely halts Dog."""
    from dog_bird_planner.active_viewpoint import AprilTagOcclusionTracker

    tracker = AprilTagOcclusionTracker(coast_timeout_s=0.5, halt_timeout_s=2.0)
    bird_xyz = (2.5, 1.2, 1.8)
    dog_xyz = (2.0, 2.0, 0.32)

    # t=0.0: Tag visible -> LOCKED
    s0 = tracker.update(0.0, tag_seen=True, dog_moving=True, bird_xyz=bird_xyz, dog_xyz=dog_xyz, dog_yaw=0.0)
    assert s0.status == "LOCKED"
    assert not s0.should_halt_dog

    # t=0.3: Brief occlusion (<= 0.5 s) -> COASTING on leg-odom + IMU
    s1 = tracker.update(0.3, tag_seen=False, dog_moving=True, bird_xyz=bird_xyz, dog_xyz=dog_xyz, dog_yaw=0.0)
    assert s1.status == "COASTING"
    assert not s1.should_halt_dog

    # t=0.8: Occlusion > 0.5 s -> REACQUIRING with bounded lateral (<= 0.8 m) & altitude (+0.4 m) arc
    s2 = tracker.update(0.8, tag_seen=False, dog_moving=True, bird_xyz=bird_xyz, dog_xyz=dog_xyz, dog_yaw=0.0)
    assert s2.status == "REACQUIRING"
    assert not s2.should_halt_dog
    assert s2.recovery_target_xyz is not None
    assert abs(s2.recovery_target_xyz[1] - (dog_xyz[1] - 0.8)) <= 0.85
    assert s2.recovery_target_xyz[2] >= dog_xyz[2] + 1.5 + 0.35

    # t=2.2: Persistent occlusion > 2.0 s -> HALT_DOG
    s3 = tracker.update(2.2, tag_seen=False, dog_moving=True, bird_xyz=bird_xyz, dog_xyz=dog_xyz, dog_yaw=0.0)
    assert s3.status == "HALT_DOG"
    assert s3.should_halt_dog

    # t=2.4: Tag re-acquired -> back to LOCKED and unhalted
    s4 = tracker.update(2.4, tag_seen=True, dog_moving=True, bird_xyz=bird_xyz, dog_xyz=dog_xyz, dog_yaw=0.0)
    assert s4.status == "LOCKED"
    assert not s4.should_halt_dog
