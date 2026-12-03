"""Mechanical ground-truth quarantine guard tests (real mode & oracle mode)."""

import subprocess
import sys
import time
from pathlib import Path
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


def test_e2e_batch_harness_refuses_oracle_mode(tmp_path):
    """Stage 5 E2E batch harness must exit non-zero on --mode oracle without launching ROS."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_stage5_e2e_batch.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "oracle",
            "--num-edu",
            "1",
            "--num-go2x",
            "0",
            "--out-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0, f"Expected non-zero exit for --mode oracle, got 0: {res.stdout}"
    combined = (res.stdout + "\n" + res.stderr).lower()
    assert "oracle" in combined or "real" in combined, f"Expected oracle rejection message, got: {combined}"
