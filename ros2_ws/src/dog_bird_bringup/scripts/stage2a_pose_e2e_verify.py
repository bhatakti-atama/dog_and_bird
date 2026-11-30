#!/usr/bin/env python3
"""Stage 2a live E2E verification: real Dog pose (apriltag_ros + dog_leg_odom + EKF) + 0.50 m jump."""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from apriltag_msgs.msg import AprilTagDetectionArray
from dog_bird_interfaces.action import Jump
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, Float32


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Stage2aVerifier(Node):
    def __init__(self) -> None:
        super().__init__("oracle_stage2a_e2e_verifier")
        self.sim_time = 0.0
        self.dog_odom: Odometry | None = None
        self.dog_gt: Odometry | None = None
        self.tag_pose: PoseWithCovarianceStamped | None = None
        self.failure_contact = False

        self.tag_det_count = 0
        self.tag_pose_count = 0
        self.tag_delays_ms: list[float] = []
        self.lidar_count = 0
        self.lidar_pts: list[int] = []

        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.create_subscription(Odometry, "/dog/odom", self._on_dog_odom, 10)
        self.create_subscription(Odometry, "/ground_truth/dog/odom", self._on_dog_gt, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/bird/dog_pose_est", self._on_tag_pose, 10)
        self.create_subscription(AprilTagDetectionArray, "/bird/apriltag/detections", self._on_tag_det, 10)
        self.create_subscription(Float32, "/perception/tag_delay_ms", self._on_delay, 10)
        self.create_subscription(PointCloud2, "/dog/lidar/points", self._on_lidar, qos_profile_sensor_data)
        self.create_subscription(Bool, "/ground_truth/failure_contact", self._on_fc, 10)
        self.jump_client = ActionClient(self, Jump, "/dog/jump")

    def _on_clock(self, msg: Clock) -> None:
        self.sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _on_dog_odom(self, msg: Odometry) -> None:
        self.dog_odom = msg

    def _on_dog_gt(self, msg: Odometry) -> None:
        self.dog_gt = msg

    def _on_tag_pose(self, msg: PoseWithCovarianceStamped) -> None:
        self.tag_pose = msg
        self.tag_pose_count += 1

    def _on_tag_det(self, msg: AprilTagDetectionArray) -> None:
        if any(d.id == 0 for d in msg.detections):
            self.tag_det_count += 1

    def _on_delay(self, msg: Float32) -> None:
        self.tag_delays_ms.append(float(msg.data))

    def _on_lidar(self, msg: PointCloud2) -> None:
        self.lidar_count += 1
        self.lidar_pts.append(int(msg.width))

    def _on_fc(self, msg: Bool) -> None:
        # PolicyRunner resets had_failure_contact on trigger_jump(), so latest value tracks jump-phase contact.
        self.failure_contact = bool(msg.data)

    def pose_error_vs_gt(self) -> tuple[float, float]:
        assert self.dog_odom is not None and self.dog_gt is not None
        ep = self.dog_odom.pose.pose.position
        gp = self.dog_gt.pose.pose.position
        ey = yaw_from_quat(self.dog_odom.pose.pose.orientation)
        gy = yaw_from_quat(self.dog_gt.pose.pose.orientation)
        return math.hypot(ep.x - gp.x, ep.y - gp.y), abs(wrap_to_pi(ey - gy))


def main() -> int:
    os.environ["ROS_DOMAIN_ID"] = "43"
    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = "43"

    launch = subprocess.Popen(
        ["ros2", "launch", "dog_bird_bringup", "stage2a_pose.launch.py", "rviz:=false"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        preexec_fn=os.setsid,
    )

    rclpy.init()
    node = Stage2aVerifier()
    try:
        # 1. Wait for real /dog/odom, AprilTag pose, LiDAR, and /dog/jump action server.
        t_start = time.monotonic()
        while time.monotonic() - t_start < 20.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if (
                node.dog_odom is not None
                and node.dog_gt is not None
                and node.tag_pose_count >= 5
                and node.lidar_count >= 5
                and node.jump_client.wait_for_server(timeout_sec=0.05)
            ):
                break

        if node.dog_odom is None or node.tag_pose_count < 5:
            print(
                f"FAIL: startup incomplete (odom={node.dog_odom is not None}, "
                f"tag_det={node.tag_det_count}, tag_pose={node.tag_pose_count}, lidar={node.lidar_count})"
            )
            return 1

        # Let EKF settle for 1.5 s wall time and inspect initial tag + EKF alignment.
        t_settle = time.monotonic()
        while time.monotonic() - t_settle < 1.5:
            rclpy.spin_once(node, timeout_sec=0.02)

        init_xy, init_yaw = node.pose_error_vs_gt()
        tp = node.tag_pose.pose.pose
        gp = node.dog_gt.pose.pose
        tag_xy = math.hypot(tp.position.x - gp.position.x, tp.position.y - gp.position.y)
        tag_yaw = wrap_to_pi(yaw_from_quat(tp.orientation) - yaw_from_quat(gp.orientation))
        print(
            f"[INIT] tag_xy={tag_xy:.3f}m tag_yaw_diff={tag_yaw:.3f}rad | "
            f"ekf_xy={init_xy:.3f}m ekf_yaw={init_yaw:.3f}rad | "
            f"tag_dets={node.tag_det_count} tag_poses={node.tag_pose_count} lidar={node.lidar_count}"
        )

        # Record baseline counters for RTF and rates during approach + jump.
        t_wall0 = time.monotonic()
        t_sim0 = node.sim_time
        det0 = node.tag_det_count
        lidar0 = node.lidar_count

        # 2. Send Jump action goal: walk to (3.70, 2.0), jump to (4.85, 2.0, -0.40).
        goal = Jump.Goal()
        goal.takeoff_pose.header.frame_id = "map"
        goal.takeoff_pose.pose.position.x = 3.70
        goal.takeoff_pose.pose.position.y = 2.00
        goal.takeoff_pose.pose.position.z = 0.32
        goal.takeoff_pose.pose.orientation.w = 1.0
        goal.landing_target.header.frame_id = "map"
        goal.landing_target.pose.position.x = 4.95
        goal.landing_target.pose.position.y = 2.00
        goal.landing_target.pose.position.z = -0.15
        goal.landing_target.pose.orientation.w = 1.0

        takeoff_err_xy = None
        takeoff_err_yaw = None

        def _on_fb(fb_msg):
            nonlocal takeoff_err_xy, takeoff_err_yaw
            if fb_msg.feedback.phase == Jump.Feedback.PHASE_FREEZING_MAP and takeoff_err_xy is None:
                takeoff_err_xy, takeoff_err_yaw = node.pose_error_vs_gt()
                print(f"[TAKEOFF] real EKF err_xy={takeoff_err_xy:.3f}m err_yaw={takeoff_err_yaw:.3f}rad")

        send_fut = node.jump_client.send_goal_async(goal, feedback_callback=_on_fb)
        while not send_fut.done():
            rclpy.spin_once(node, timeout_sec=0.02)
        gh = send_fut.result()
        if not gh.accepted:
            print("FAIL: /dog/jump goal rejected")
            return 1

        res_fut = gh.get_result_async()
        t_goal = time.monotonic()
        while not res_fut.done() and time.monotonic() - t_goal < 45.0:
            rclpy.spin_once(node, timeout_sec=0.02)

        if not res_fut.done():
            print("FAIL: /dog/jump timed out")
            return 1

        res = res_fut.result().result
        dt_wall = max(1e-3, time.monotonic() - t_wall0)
        dt_sim = max(0.0, node.sim_time - t_sim0)
        rtf = dt_sim / dt_wall
        det_hz = (node.tag_det_count - det0) / dt_wall
        lidar_hz = (node.lidar_count - lidar0) / dt_wall
        mean_pts = sum(node.lidar_pts) / max(1, len(node.lidar_pts))
        p50_delay = sorted(node.tag_delays_ms)[len(node.tag_delays_ms) // 2] if node.tag_delays_ms else -1.0

        gt_end = node.dog_gt.pose.pose.position
        gt_err_xy = math.hypot(gt_end.x - 4.95, gt_end.y - 2.00)
        end_ekf_xy, end_ekf_yaw = node.pose_error_vs_gt()

        print(
            f"[RESULT] success={res.success} reason='{res.reason}' "
            f"gt_final=({gt_end.x:.3f},{gt_end.y:.3f},{gt_end.z:.3f}) gt_target_err={gt_err_xy:.3f}m "
            f"failure_contact={node.failure_contact}"
        )
        print(
            f"[METRICS] rtf={rtf:.2f}x tag_hz={det_hz:.1f}Hz tag_delay_p50={p50_delay:.1f}ms "
            f"lidar_hz={lidar_hz:.1f}Hz mean_lidar_pts={mean_pts:.0f} "
            f"takeoff_ekf_xy={takeoff_err_xy} end_ekf_xy={end_ekf_xy:.3f}m"
        )

        # Check quarantine: no non-oracle node subscribes to /ground_truth/*, and gt_quarantine_guard stayed alive.
        gt_bad = []
        guard_alive = any(name == "gt_quarantine_guard" for name, _ in node.get_node_names_and_namespaces())
        for topic, _ in node.get_topic_names_and_types():
            if topic.startswith("/ground_truth/"):
                for info in node.get_subscriptions_info_by_topic(topic):
                    if not info.node_name.startswith("oracle_"):
                        gt_bad.append((info.node_name, topic))
        print(f"[QUARANTINE] guard_alive={guard_alive} unauthorized_gt_subs={gt_bad}")

        passed = (
            res.success
            and not node.failure_contact
            and gt_err_xy <= 0.15
            and takeoff_err_xy is not None
            and takeoff_err_xy <= 0.05
            and det_hz >= 10.0
            and lidar_hz >= 8.0
            and mean_pts >= 400
            and rtf >= 0.90
            and guard_alive
            and len(gt_bad) == 0
        )
        print("STAGE 2A E2E VERDICT:", "PASS" if passed else "FAIL")
        return 0 if passed else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()
        try:
            os.killpg(os.getpgid(launch.pid), signal.SIGINT)
            launch.wait(timeout=5.0)
        except Exception:
            try:
                os.killpg(os.getpgid(launch.pid), signal.SIGKILL)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
