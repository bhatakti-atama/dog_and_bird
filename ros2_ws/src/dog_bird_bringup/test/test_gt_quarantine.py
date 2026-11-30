"""Mechanical ground-truth quarantine guard tests (real mode & oracle mode)."""

import time
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry

from dog_bird_bringup.gt_quarantine_guard import check_gt_violations


def _spin_for(nodes: list[Node], secs: float = 0.4) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        for n in nodes:
            rclpy.spin_once(n, timeout_sec=0.02)


def test_gt_quarantine_blocks_real_mode():
    rclpy.init()
    try:
        guard = Node("gt_quarantine_guard_test")
        oracle_sub = Node("oracle_dog_pose")
        oracle_sub.create_subscription(Odometry, "/ground_truth/dog/odom", lambda _: None, 10)
        _spin_for([guard, oracle_sub])

        # In real mode, even oracle_* nodes are forbidden from subscribing to /ground_truth/*.
        v_real = check_gt_violations(guard, "real")
        assert any("oracle_dog_pose" in s for s in v_real), f"Expected real-mode violation, got {v_real}"

        # In oracle mode, oracle_* nodes are permitted.
        v_oracle = check_gt_violations(guard, "oracle")
        assert v_oracle == [], f"Unexpected oracle-mode violation: {v_oracle}"
    finally:
        guard.destroy_node()
        oracle_sub.destroy_node()
        rclpy.shutdown()


def test_gt_quarantine_blocks_non_oracle_node():
    rclpy.init()
    try:
        guard = Node("gt_quarantine_guard_test2")
        rogue = Node("rogue_planner")
        rogue.create_subscription(Odometry, "/ground_truth/dog/odom", lambda _: None, 10)
        _spin_for([guard, rogue])

        v_oracle = check_gt_violations(guard, "oracle")
        assert any("rogue_planner" in s for s in v_oracle), f"Expected rogue violation, got {v_oracle}"
    finally:
        guard.destroy_node()
        rogue.destroy_node()
        rclpy.shutdown()
