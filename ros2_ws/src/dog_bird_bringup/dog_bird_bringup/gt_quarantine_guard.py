"""Mechanical ground-truth quarantine guard (spec 05-architecture.md & 14-delivery-stages.md).

Inspects active ROS graph subscriptions on every `/ground_truth/*` topic:
  - In `mode:=real`, ZERO runtime nodes may subscribe to `/ground_truth/*`.
  - In `mode:=oracle`, ONLY nodes whose name starts with `oracle_` may subscribe.
Publishes violation status on `/quarantine/violations` and logs fatal error on violation.
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def check_gt_violations(node: Node, mode: str) -> list[str]:
    """Return list of human-readable violation strings for any unauthorized /ground_truth/* subscriber."""
    violations: list[str] = []
    for topic, _types in node.get_topic_names_and_types():
        if not topic.startswith("/ground_truth/"):
            continue
        for sub in node.get_subscriptions_info_by_topic(topic):
            sub_name = sub.node_name
            if sub_name == "_NODE_NAME_UNKNOWN_":
                continue  # transient DDS participant discovery before node name resolves
            if mode == "real":
                violations.append(f"REAL MODE VIOLATION: node '{sub_name}' subscribes to '{topic}'")
            elif mode == "oracle":
                if not sub_name.startswith("oracle_"):
                    violations.append(
                        f"ORACLE MODE VIOLATION: non-oracle node '{sub_name}' subscribes to '{topic}'"
                    )
            else:
                violations.append(f"Unknown mode '{mode}'")
    return violations


class GtQuarantineGuard(Node):
    def __init__(self) -> None:
        super().__init__("gt_quarantine_guard")
        self._mode = self.declare_parameter("mode", "real").get_parameter_value().string_value
        self._abort_on_violation = (
            self.declare_parameter("abort_on_violation", False).get_parameter_value().bool_value
        )
        self._pub = self.create_publisher(String, "/quarantine/violations", 10)
        self.create_timer(0.5, self._on_timer)
        self.get_logger().info(f"gt_quarantine_guard active (mode={self._mode})")

    def _on_timer(self) -> None:
        violations = check_gt_violations(self, self._mode)
        msg = String()
        msg.data = "; ".join(violations)
        self._pub.publish(msg)
        if violations:
            self.get_logger().error(f"GROUND-TRUTH QUARANTINE VIOLATION: {msg.data}")
            if self._abort_on_violation:
                raise RuntimeError(msg.data)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GtQuarantineGuard()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
