"""dog_commander: Jump action server (walk to take-off -> freeze map -> trigger jump -> hold 2 s)."""

from __future__ import annotations

import math
import time

import rclpy
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from dog_bird_interfaces.action import Jump
from geometry_msgs.msg import PoseStamped, Twist
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import Odometry


def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def compute_walk_twist(
    cur_x: float,
    cur_y: float,
    cur_yaw: float,
    goal_x: float,
    goal_y: float,
    goal_yaw: float,
) -> tuple[float, float, float, float, float]:
    """Body-frame omnidirectional P controller for DogBird-GO2-Walk."""
    dx_w = goal_x - cur_x
    dy_w = goal_y - cur_y
    dist = math.hypot(dx_w, dy_w)
    yaw_err = wrap_to_pi(goal_yaw - cur_yaw)
    c, s = math.cos(cur_yaw), math.sin(cur_yaw)
    dx_b = c * dx_w + s * dy_w
    dy_b = -s * dx_w + c * dy_w
    vx = max(-0.5, min(0.8, 1.2 * dx_b))
    vy = max(-0.4, min(0.4, 1.2 * dy_b))
    wz = max(-0.8, min(0.8, 1.5 * yaw_err))
    return vx, vy, wz, dist, yaw_err


class DogCommander(Node):
    def __init__(self) -> None:
        super().__init__("dog_commander")
        self._cb_group = ReentrantCallbackGroup()
        self._odom: Odometry | None = None
        self._fused_map: GridMap | None = None

        self._cmd_vel_pub = self.create_publisher(Twist, "/dog/cmd_vel", 10)
        self._jump_map_pub = self.create_publisher(GridMap, "/dog/jump_map", 10)
        self._jump_cmd_pub = self.create_publisher(PoseStamped, "/dog/jump_cmd", 10)

        self.create_subscription(Odometry, "/dog/odom", self._on_odom, 10, callback_group=self._cb_group)
        self.create_subscription(GridMap, "/fused_map", self._on_map, 10, callback_group=self._cb_group)

        self._action_server = ActionServer(
            self,
            Jump,
            "/dog/jump",
            execute_callback=self._execute_jump,
            callback_group=self._cb_group,
        )
        self.get_logger().info("dog_commander ready on /dog/jump")

    def _on_odom(self, msg: Odometry) -> None:
        self._odom = msg

    def _on_map(self, msg: GridMap) -> None:
        self._fused_map = msg

    def _sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _publish_zero_vel(self) -> None:
        self._cmd_vel_pub.publish(Twist())

    def _execute_jump(self, goal_handle) -> Jump.Result:
        goal = goal_handle.request
        fb = Jump.Feedback()
        res = Jump.Result()

        # Wait for odom & map.
        t_wait = time.monotonic()
        while (self._odom is None or self._fused_map is None) and time.monotonic() - t_wait < 10.0:
            time.sleep(0.05)
        if self._odom is None or self._fused_map is None:
            res.success = False
            res.final_error_m = float("inf")
            res.reason = "Missing /dog/odom or /fused_map"
            goal_handle.abort()
            return res

        # Phase 1: Walk to take-off pose (<= 0.08 m, <= 0.10 rad).
        gx = goal.takeoff_pose.pose.position.x
        gy = goal.takeoff_pose.pose.position.y
        gyaw = yaw_from_quat(goal.takeoff_pose.pose.orientation)
        t0 = self._sim_now()
        arrived = False
        while self._sim_now() - t0 < 20.0:
            p = self._odom.pose.pose.position
            yaw = yaw_from_quat(self._odom.pose.pose.orientation)
            vx, vy, wz, dist, yaw_err = compute_walk_twist(p.x, p.y, yaw, gx, gy, gyaw)
            fb.phase = Jump.Feedback.PHASE_WALKING_TO_TAKEOFF
            fb.distance_to_takeoff_m = float(dist)
            goal_handle.publish_feedback(fb)
            if dist <= 0.05 and abs(yaw_err) <= 0.08:
                arrived = True
                break
            tw = Twist()
            tw.linear.x = vx
            tw.linear.y = vy
            tw.angular.z = wz
            self._cmd_vel_pub.publish(tw)
            time.sleep(0.02)

        self._publish_zero_vel()
        if not arrived:
            res.success = False
            res.final_error_m = float(dist)
            res.reason = "Timeout walking to take-off pose"
            goal_handle.abort()
            return res

        # Settle at zero velocity for 0.8 s before freezing map and jumping.
        t_settle = self._sim_now()
        while self._sim_now() - t_settle < 0.8:
            self._publish_zero_vel()
            time.sleep(0.02)

        # Phase 2: Freeze /fused_map -> /dog/jump_map and trigger /dog/jump_cmd.
        p_to = self._odom.pose.pose.position
        self.get_logger().info(f"Freezing map and triggering jump from ({p_to.x:.3f}, {p_to.y:.3f}, {p_to.z:.3f})")
        fb.phase = Jump.Feedback.PHASE_FREEZING_MAP
        fb.distance_to_takeoff_m = 0.0
        goal_handle.publish_feedback(fb)
        frozen = self._fused_map
        self._jump_map_pub.publish(frozen)
        time.sleep(0.05)
        self._jump_cmd_pub.publish(goal.landing_target)

        # Phase 3: Monitor jump execution (up to 6.0 s sim time; require 2.0 s stable at target).
        tx = goal.landing_target.pose.position.x
        ty = goal.landing_target.pose.position.y
        t_jump = self._sim_now()
        stable_since: float | None = None
        succeeded = False
        while self._sim_now() - t_jump < 6.0:
            fb.phase = Jump.Feedback.PHASE_JUMPING
            goal_handle.publish_feedback(fb)
            p = self._odom.pose.pose.position
            v = self._odom.twist.twist.linear
            q = self._odom.pose.pose.orientation
            upright = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
            err = math.hypot(p.x - tx, p.y - ty)
            speed = math.hypot(v.x, v.y)
            now = self._sim_now()
            if upright > 0.8 and err <= 0.15 and speed < 0.30 and (now - t_jump) > 1.0:
                if stable_since is None:
                    stable_since = now
                elif now - stable_since >= 2.0:
                    succeeded = True
                    break
            else:
                stable_since = None
            time.sleep(0.02)

        p = self._odom.pose.pose.position
        final_err = math.hypot(p.x - tx, p.y - ty)
        res.final_error_m = float(final_err)
        if succeeded:
            fb.phase = Jump.Feedback.PHASE_LANDED
            goal_handle.publish_feedback(fb)
            res.success = True
            res.reason = "Landed and held stable for 2.0 s"
            goal_handle.succeed()
        else:
            fb.phase = Jump.Feedback.PHASE_FAILED
            goal_handle.publish_feedback(fb)
            res.success = False
            res.reason = f"Did not stabilize within 0.15 m of target (final err={final_err:.3f} m)"
            goal_handle.abort()
        return res


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DogCommander()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
