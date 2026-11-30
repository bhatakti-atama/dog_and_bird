"""[ORACLE] Stand-in Dog pose & TF publisher (Stage 1 only; replaced in Stage 2 by robot_localization)."""

from __future__ import annotations

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from tf2_ros import TransformBroadcaster


class OracleDogPose(Node):
    def __init__(self) -> None:
        super().__init__("oracle_dog_pose")
        self._odom_pub = self.create_publisher(Odometry, "/dog/odom", 10)
        self._tf = TransformBroadcaster(self)

        self.create_subscription(Odometry, "/ground_truth/dog/odom", self._on_dog_gt, 10)
        self.create_subscription(Odometry, "/bird/odom", self._on_bird_odom, 10)
        self.get_logger().warn("[ORACLE] oracle_dog_pose active — DO NOT USE FOR EVIDENCE")

    def _broadcast_tf(self, msg: Odometry) -> None:
        t = TransformStamped()
        t.header = msg.header
        t.child_frame_id = msg.child_frame_id
        t.transform.translation.x = msg.pose.pose.position.x
        t.transform.translation.y = msg.pose.pose.position.y
        t.transform.translation.z = msg.pose.pose.position.z
        t.transform.rotation = msg.pose.pose.orientation
        self._tf.sendTransform(t)

    def _on_dog_gt(self, msg: Odometry) -> None:
        self._odom_pub.publish(msg)
        self._broadcast_tf(msg)

    def _on_bird_odom(self, msg: Odometry) -> None:
        self._broadcast_tf(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = OracleDogPose()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
