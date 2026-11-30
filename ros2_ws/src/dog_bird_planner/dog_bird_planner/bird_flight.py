"""bird_flight: companion flight controller keeping Skydio X2 in buddy position near the Dog."""

from __future__ import annotations

import math

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String


def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def compute_buddy_cmd(
    bird_xyz: tuple[float, float, float],
    bird_yaw: float,
    dog_xyz: tuple[float, float, float],
    dog_yaw: float,
    offset_xyz: tuple[float, float, float] = (0.5, -0.8, 1.5),
    max_speed: float = 0.9,
) -> tuple[float, float, float, float]:
    """Compute world-frame (vx, vy, vz, yaw_rate) to hold Bird at buddy offset looking at Dog."""
    c, s = math.cos(dog_yaw), math.sin(dog_yaw)
    tx = dog_xyz[0] + c * offset_xyz[0] - s * offset_xyz[1]
    ty = dog_xyz[1] + s * offset_xyz[0] + c * offset_xyz[1]
    tz = max(1.2, dog_xyz[2] + offset_xyz[2])

    vx = max(-max_speed, min(max_speed, 1.2 * (tx - bird_xyz[0])))
    vy = max(-max_speed, min(max_speed, 1.2 * (ty - bird_xyz[1])))
    vz = max(-0.6, min(0.6, 1.2 * (tz - bird_xyz[2])))

    # Point Bird's gimbal toward Dog.
    desired_yaw = math.atan2(dog_xyz[1] - bird_xyz[1], dog_xyz[0] - bird_xyz[0])
    yaw_err = wrap_to_pi(desired_yaw - bird_yaw)
    wz = max(-0.6, min(0.6, 1.0 * yaw_err))
    return vx, vy, vz, wz


class BirdFlight(Node):
    def __init__(self) -> None:
        super().__init__("bird_flight")
        self._dog_odom: Odometry | None = None
        self._bird_odom: Odometry | None = None
        self._mode = "BUDDY"

        self._cmd_pub = self.create_publisher(Twist, "/bird/cmd_vel", 10)
        self.create_subscription(Odometry, "/dog/odom", self._on_dog_odom, 10)
        self.create_subscription(Odometry, "/bird/odom", self._on_bird_odom, 10)
        self.create_subscription(String, "/bird/mode", self._on_mode, 10)
        self.create_timer(0.05, self._on_timer)
        self.get_logger().info("bird_flight companion controller started (mode=BUDDY)")

    def _on_dog_odom(self, msg: Odometry) -> None:
        self._dog_odom = msg

    def _on_bird_odom(self, msg: Odometry) -> None:
        self._bird_odom = msg

    def _on_mode(self, msg: String) -> None:
        self._mode = msg.data.strip().upper()

    def _on_timer(self) -> None:
        if self._dog_odom is None or self._bird_odom is None:
            return
        # In real mode, hover until the Dog pose EKF has converged (pose_cov_xx < 0.25; oracle uses 0.0).
        if self._dog_odom.pose.covariance[0] >= 0.25:
            self._cmd_pub.publish(Twist())
            return
        dp = self._dog_odom.pose.pose.position
        dyaw = yaw_from_quat(self._dog_odom.pose.pose.orientation)
        bp = self._bird_odom.pose.pose.position
        byaw = yaw_from_quat(self._bird_odom.pose.pose.orientation)

        if self._mode == "HOVER":
            self._cmd_pub.publish(Twist())
            return

        offset = (1.2, 0.0, 1.6) if self._mode == "SCOUT" else (0.5, -0.8, 1.5)
        vx, vy, vz, wz = compute_buddy_cmd((bp.x, bp.y, bp.z), byaw, (dp.x, dp.y, dp.z), dyaw, offset)
        tw = Twist()
        tw.linear.x = vx
        tw.linear.y = vy
        tw.linear.z = vz
        tw.angular.z = wz
        self._cmd_pub.publish(tw)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BirdFlight()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
