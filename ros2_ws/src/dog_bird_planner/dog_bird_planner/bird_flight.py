"""bird_flight: companion flight controller (SURVEY, BUDDY escort, SCOUT_LANDING, JUMP_VANTAGE)."""

from __future__ import annotations

import math

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, Twist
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
    wz = max(-1.0, min(1.0, 1.4 * yaw_err))
    return vx, vy, vz, wz


def compute_scout_landing_cmd(
    bird_xyz: tuple[float, float, float],
    bird_yaw: float,
    target_xyz: tuple[float, float, float],
    standoff_x: float = 0.90,
    altitude_above_target: float = 1.75,
    max_speed: float = 1.0,
    jump_yaw: float = 0.0,
) -> tuple[float, float, float, float]:
    """Compute world-frame (vx, vy, vz, yaw_rate) to hover ahead of gap along jump_yaw pointing stereo at landing."""
    tx = target_xyz[0] - standoff_x * math.cos(jump_yaw)
    ty = target_xyz[1] - standoff_x * math.sin(jump_yaw)
    tz = max(1.55, target_xyz[2] + altitude_above_target)

    vx = max(-max_speed, min(max_speed, 1.4 * (tx - bird_xyz[0])))
    vy = max(-max_speed, min(max_speed, 1.4 * (ty - bird_xyz[1])))
    vz = max(-0.6, min(0.6, 1.2 * (tz - bird_xyz[2])))

    dx_t = target_xyz[0] - bird_xyz[0]
    dy_t = target_xyz[1] - bird_xyz[1]
    desired_yaw = math.atan2(dy_t, dx_t) if math.hypot(dx_t, dy_t) > 0.15 else jump_yaw
    yaw_err = wrap_to_pi(desired_yaw - bird_yaw)
    wz = max(-0.8, min(0.8, 1.4 * yaw_err))
    return vx, vy, vz, wz


def compute_survey_cmd(
    bird_xyz: tuple[float, float, float],
    bird_yaw: float,
    target_xyz: tuple[float, float, float],
    target_yaw: float = 0.0,
    max_xy_speed: float = 1.2,
    max_z_speed: float = 0.8,
) -> tuple[float, float, float, float]:
    """Compute world-frame (vx, vy, vz, yaw_rate) to fly to an opening-survey hover waypoint."""
    vx = max(-max_xy_speed, min(max_xy_speed, 1.2 * (target_xyz[0] - bird_xyz[0])))
    vy = max(-max_xy_speed, min(max_xy_speed, 1.2 * (target_xyz[1] - bird_xyz[1])))
    vz = max(-max_z_speed, min(max_z_speed, 1.0 * (target_xyz[2] - bird_xyz[2])))
    yaw_err = wrap_to_pi(target_yaw - bird_yaw)
    wz = max(-0.8, min(0.8, 1.2 * yaw_err))
    return vx, vy, vz, wz


def compute_jump_vantage_cmd(
    bird_xyz: tuple[float, float, float],
    bird_yaw: float,
    takeoff_xy: tuple[float, float],
    landing_xyz: tuple[float, float, float],
    jump_yaw: float = 0.0,
    max_speed: float = 1.0,
) -> tuple[float, float, float, float]:
    """Hold a lateral/elevated vantage viewing both Dog at take-off and the far landing during the jump."""
    mx = 0.5 * (takeoff_xy[0] + landing_xyz[0])
    my = 0.5 * (takeoff_xy[1] + landing_xyz[1])
    c, s = math.cos(jump_yaw), math.sin(jump_yaw)
    # Offset slightly behind midpoint (-0.35 m) and to the right (-1.15 m) at elevated altitude.
    tx = mx + c * (-0.35) - s * (-1.15)
    ty = my + s * (-0.35) + c * (-1.15)
    tz = max(1.85, landing_xyz[2] + 2.10)

    vx = max(-max_speed, min(max_speed, 1.3 * (tx - bird_xyz[0])))
    vy = max(-max_speed, min(max_speed, 1.3 * (ty - bird_xyz[1])))
    vz = max(-0.6, min(0.6, 1.2 * (tz - bird_xyz[2])))
    desired_yaw = math.atan2(my - bird_xyz[1], mx - bird_xyz[0])
    yaw_err = wrap_to_pi(desired_yaw - bird_yaw)
    wz = max(-0.8, min(0.8, 1.4 * yaw_err))
    return vx, vy, vz, wz


class BirdFlight(Node):
    def __init__(self) -> None:
        super().__init__("bird_flight")
        self._dog_odom: Odometry | None = None
        self._bird_odom: Odometry | None = None
        self._scout_target: PoseStamped | None = None
        self._survey_target: PoseStamped | None = None
        self._mode = "BUDDY"
        self._max_buddy_speed = float(self.declare_parameter("max_buddy_speed", 1.8).value)

        self._cmd_pub = self.create_publisher(Twist, "/bird/cmd_vel", 10)
        self.create_subscription(Odometry, "/dog/odom", self._on_dog_odom, 10)
        self.create_subscription(Odometry, "/bird/odom", self._on_bird_odom, 10)
        self.create_subscription(String, "/bird/mode", self._on_mode, 10)
        self.create_subscription(PoseStamped, "/bird/scout_target", self._on_scout_target, 10)
        self.create_subscription(PoseStamped, "/bird/survey_target", self._on_survey_target, 10)
        self.create_timer(0.05, self._on_timer)
        self.get_logger().info("bird_flight companion controller started (mode=BUDDY)")

    def _on_dog_odom(self, msg: Odometry) -> None:
        self._dog_odom = msg

    def _on_bird_odom(self, msg: Odometry) -> None:
        self._bird_odom = msg

    def _on_mode(self, msg: String) -> None:
        new_mode = msg.data.strip().upper()
        if new_mode != self._mode:
            self.get_logger().info(f"bird_flight mode: {self._mode} -> {new_mode}")
            self._mode = new_mode

    def _on_scout_target(self, msg: PoseStamped) -> None:
        self._scout_target = msg

    def _on_survey_target(self, msg: PoseStamped) -> None:
        self._survey_target = msg

    def _on_timer(self) -> None:
        if self._bird_odom is None:
            return

        bp = self._bird_odom.pose.pose.position
        byaw = yaw_from_quat(self._bird_odom.pose.pose.orientation)

        if self._mode == "HOVER":
            self._cmd_pub.publish(Twist())
            return

        if self._mode == "SURVEY" and self._survey_target is not None:
            sp = self._survey_target.pose.position
            syaw = yaw_from_quat(self._survey_target.pose.orientation)
            vx, vy, vz, wz = compute_survey_cmd((bp.x, bp.y, bp.z), byaw, (sp.x, sp.y, sp.z), target_yaw=syaw)
        elif self._mode == "SCOUT_LANDING" and self._scout_target is not None:
            tp = self._scout_target.pose.position
            tyaw = yaw_from_quat(self._scout_target.pose.orientation)
            vx, vy, vz, wz = compute_scout_landing_cmd((bp.x, bp.y, bp.z), byaw, (tp.x, tp.y, tp.z), jump_yaw=tyaw)
        elif self._mode == "JUMP_VANTAGE" and self._scout_target is not None and self._dog_odom is not None:
            tp = self._scout_target.pose.position
            tyaw = yaw_from_quat(self._scout_target.pose.orientation)
            dp = self._dog_odom.pose.pose.position
            vx, vy, vz, wz = compute_jump_vantage_cmd(
                (bp.x, bp.y, bp.z), byaw, (dp.x, dp.y), (tp.x, tp.y, tp.z), jump_yaw=tyaw
            )
        else:
            # In real mode, hover until the Dog pose EKF has converged (pose_cov_xx < 0.25; oracle uses 0.0).
            if self._dog_odom is None or self._dog_odom.pose.covariance[0] >= 0.25:
                self._cmd_pub.publish(Twist())
                return
            dp = self._dog_odom.pose.pose.position
            dyaw = yaw_from_quat(self._dog_odom.pose.pose.orientation)
            offset = (1.2, 0.0, 1.6) if self._mode == "SCOUT" else (0.5, -0.8, 1.5)
            vx, vy, vz, wz = compute_buddy_cmd(
                (bp.x, bp.y, bp.z), byaw, (dp.x, dp.y, dp.z), dyaw, offset, max_speed=self._max_buddy_speed
            )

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
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
