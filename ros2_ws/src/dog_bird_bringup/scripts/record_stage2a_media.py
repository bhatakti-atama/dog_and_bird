#!/usr/bin/env python3
"""Record Stage 2a live verification GIF (< 1 MB):
Left:   Bird gimbal_rgb with live AprilTag tag36h11:0 quad overlay
Middle: Dog front_rgb approaching and jumping the 0.50 m / 0.15 m gap
Right:  Top-down live L1 LiDAR scan + real EKF trajectory vs GT trajectory
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import time

import cv2
import numpy as np
from PIL import Image as PILImage

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from apriltag_msgs.msg import AprilTagDetectionArray
from dog_bird_interfaces.action import Jump
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Bool


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quat_to_rotmat(q) -> np.ndarray:
    w, x, y, z = q.w, q.x, q.y, q.z
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


# Exact dog/base_link -> dog/lidar_l1 static transform from config/robots/go2_edu.yaml.
LIDAR_POS_B = np.array([0.28945, 0.0, -0.046825], dtype=np.float64)
_lq = type("Q", (), {"w": 0.131325, "x": 0.0, "y": 0.991340, "z": 0.0})()
LIDAR_ROT_B = quat_to_rotmat(_lq)


class Stage2aMediaRecorder(Node):
    def __init__(self) -> None:
        super().__init__("oracle_stage2a_media_recorder")
        self.sim_time = 0.0
        self.dog_odom: Odometry | None = None
        self.dog_gt: Odometry | None = None
        self.failure_contact = False

        self.last_bird_rgb: np.ndarray | None = None
        self.last_dog_rgb: np.ndarray | None = None
        self.last_tag_corners: list[tuple[float, float]] | None = None
        self.last_tag_time = -1.0
        self.last_lidar_world: np.ndarray | None = None

        self.ekf_trail: list[tuple[float, float]] = []
        self.gt_trail: list[tuple[float, float]] = []
        self.frames: list[np.ndarray] = []
        self.last_frame_t = -1.0
        self.phase_label = "APPROACH"

        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.create_subscription(Odometry, "/dog/odom", self._on_dog_odom, 10)
        self.create_subscription(Odometry, "/ground_truth/dog/odom", self._on_dog_gt, 10)
        self.create_subscription(Bool, "/ground_truth/failure_contact", self._on_fc, 10)
        self.create_subscription(Image, "/bird/camera/image_raw", self._on_bird_rgb, 5)
        self.create_subscription(Image, "/dog/camera/image_raw", self._on_dog_rgb, 5)
        self.create_subscription(AprilTagDetectionArray, "/bird/apriltag/detections", self._on_det, 10)
        self.create_subscription(PointCloud2, "/dog/lidar/points", self._on_lidar, qos_profile_sensor_data)
        self.jump_client = ActionClient(self, Jump, "/dog/jump")

    def _on_clock(self, msg: Clock) -> None:
        self.sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _on_dog_odom(self, msg: Odometry) -> None:
        self.dog_odom = msg
        p = msg.pose.pose.position
        if not self.ekf_trail or math.hypot(p.x - self.ekf_trail[-1][0], p.y - self.ekf_trail[-1][1]) > 0.03:
            self.ekf_trail.append((p.x, p.y))

    def _on_dog_gt(self, msg: Odometry) -> None:
        self.dog_gt = msg
        p = msg.pose.pose.position
        if not self.gt_trail or math.hypot(p.x - self.gt_trail[-1][0], p.y - self.gt_trail[-1][1]) > 0.03:
            self.gt_trail.append((p.x, p.y))

    def _on_fc(self, msg: Bool) -> None:
        self.failure_contact = bool(msg.data)

    def _on_det(self, msg: AprilTagDetectionArray) -> None:
        for d in msg.detections:
            if d.id == 0:
                self.last_tag_corners = [(c.x, c.y) for c in d.corners]
                self.last_tag_time = self.sim_time
                break

    def _on_lidar(self, msg: PointCloud2) -> None:
        if self.dog_odom is None or msg.width == 0:
            return
        pts = np.frombuffer(msg.data, dtype=np.float32).reshape(-1, 3)[::2]  # downsample 2x for fast draw
        R_wb = quat_to_rotmat(self.dog_odom.pose.pose.orientation)
        p_wb = np.array([
            self.dog_odom.pose.pose.position.x,
            self.dog_odom.pose.pose.position.y,
            self.dog_odom.pose.pose.position.z,
        ])
        pts_b = (pts @ LIDAR_ROT_B.T) + LIDAR_POS_B
        self.last_lidar_world = (pts_b @ R_wb.T) + p_wb

    def _on_dog_rgb(self, msg: Image) -> None:
        self.last_dog_rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()

    def _on_bird_rgb(self, msg: Image) -> None:
        self.last_bird_rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
        if (
            self.last_dog_rgb is not None
            and self.dog_odom is not None
            and self.dog_gt is not None
            and self.sim_time - self.last_frame_t >= 0.14
        ):
            self.last_frame_t = self.sim_time
            self.frames.append(self._compose_frame())

    def _render_topdown(self, w: int, h: int) -> np.ndarray:
        canvas = np.full((h, w, 3), 18, dtype=np.uint8)
        # World bounds: x in [1.8, 5.6], y in [0.4, 3.6]
        x0, x1 = 1.8, 5.6
        y0, y1 = 0.4, 3.6

        def to_px(wx: float, wy: float) -> tuple[int, int]:
            px = int((wx - x0) / (x1 - x0) * (w - 1))
            py = int((y1 - wy) / (y1 - y0) * (h - 1))
            return px, py

        # Takeoff ledge (x <= 4.0) & landing platform (x >= 4.5).
        cv2.rectangle(canvas, to_px(1.8, 3.6), to_px(4.0, 0.4), (38, 44, 52), -1)
        cv2.rectangle(canvas, to_px(4.5, 3.6), to_px(5.6, 0.4), (44, 52, 42), -1)
        # Gap edges
        cv2.line(canvas, to_px(4.0, 3.6), to_px(4.0, 0.4), (210, 120, 60), 2)
        cv2.line(canvas, to_px(4.5, 3.6), to_px(4.5, 0.4), (90, 200, 110), 2)
        cv2.putText(canvas, "0.50m GAP", (to_px(4.02, 0.7)[0], h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 160, 100), 1, cv2.LINE_AA)

        # Live L1 LiDAR points (amber/yellow)
        if self.last_lidar_world is not None:
            for pt in self.last_lidar_world:
                if x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1:
                    px, py = to_px(float(pt[0]), float(pt[1]))
                    canvas[py, px] = (255, 205, 65)

        # GT trail (dashed subtle grey) and Real EKF trail (bright cyan)
        for i in range(1, len(self.gt_trail), 2):
            cv2.line(canvas, to_px(*self.gt_trail[i - 1]), to_px(*self.gt_trail[i]), (150, 150, 150), 1, cv2.LINE_AA)
        for i in range(1, len(self.ekf_trail)):
            cv2.line(canvas, to_px(*self.ekf_trail[i - 1]), to_px(*self.ekf_trail[i]), (40, 235, 255), 2, cv2.LINE_AA)

        # Current EKF Dog marker
        ep = self.dog_odom.pose.pose.position
        eyaw = yaw_from_quat(self.dog_odom.pose.pose.orientation)
        cx, cy = to_px(ep.x, ep.y)
        hx, hy = to_px(ep.x + 0.25 * math.cos(eyaw), ep.y + 0.25 * math.sin(eyaw))
        cv2.circle(canvas, (cx, cy), 5, (40, 235, 255), -1, cv2.LINE_AA)
        cv2.arrowedLine(canvas, (cx, cy), (hx, hy), (40, 235, 255), 2, tipLength=0.35)

        # Legend
        cv2.putText(canvas, "TOP-DOWN: L1 LiDAR + REAL EKF", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 230, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Cyan=EKF  Gold=L1  Grey=GT", (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (170, 210, 220), 1, cv2.LINE_AA)
        return canvas

    def _compose_frame(self) -> np.ndarray:
        pw, ph = 260, 195
        # 1. Bird RGB with AprilTag overlay
        bird = self.last_bird_rgb.copy()
        tag_locked = self.last_tag_corners is not None and (self.sim_time - self.last_tag_time) < 0.25
        if tag_locked:
            pts = np.array(self.last_tag_corners, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(bird, [pts], True, (0, 255, 80), 3, cv2.LINE_AA)
            c = np.mean(self.last_tag_corners, axis=0)
            cv2.putText(bird, "tag36h11:0", (int(c[0]) + 10, int(c[1]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 80), 2, cv2.LINE_AA)
        bird_s = cv2.resize(bird, (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.putText(bird_s, "BIRD RGB + APRILTAG", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # 2. Dog RGB
        dog_s = cv2.resize(self.last_dog_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.putText(dog_s, "DOG FRONT RGB", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # 3. Top-down L1 + EKF
        top_s = self._render_topdown(pw, ph)

        body = np.concatenate([bird_s, dog_s, top_s], axis=1)
        # Header banner (explicitly noting ORACLE MAP per spec!)
        hdr = np.full((26, pw * 3, 3), (30, 55, 95), dtype=np.uint8)
        ep = self.dog_odom.pose.pose.position
        gp = self.dog_gt.pose.pose.position
        err_cm = math.hypot(ep.x - gp.x, ep.y - gp.y) * 100.0
        tag_str = "LOCK" if tag_locked else "LOST"
        banner = (
            f"STAGE 2a: REAL APRILTAG+EKF POSE | ORACLE MAP | "
            f"{self.phase_label} | EKF err: {err_cm:.1f} cm | Tag: {tag_str} | t={self.sim_time:.1f}s"
        )
        cv2.putText(hdr, banner, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (245, 248, 255), 1, cv2.LINE_AA)
        return np.concatenate([hdr, body], axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-gif", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, default=None)
    args = ap.parse_args()

    os.environ["ROS_DOMAIN_ID"] = "44"
    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = "44"

    launch = subprocess.Popen(
        ["ros2", "launch", "dog_bird_bringup", "stage2a_pose.launch.py", "rviz:=false"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        preexec_fn=os.setsid,
    )

    rclpy.init()
    node = Stage2aMediaRecorder()
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 20.0:
            rclpy.spin_once(node, timeout_sec=0.04)
            if (
                node.dog_odom is not None
                and node.dog_gt is not None
                and node.last_bird_rgb is not None
                and node.last_dog_rgb is not None
                and node.last_tag_corners is not None
                and node.jump_client.wait_for_server(timeout_sec=0.05)
            ):
                break

        # Clear startup frames, let EKF lock settle 0.8 s, then start recording the walk + jump.
        t_s = time.monotonic()
        while time.monotonic() - t_s < 0.8:
            rclpy.spin_once(node, timeout_sec=0.02)
        node.frames.clear()
        node.ekf_trail.clear()
        node.gt_trail.clear()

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

        def _on_fb(fb_msg):
            p = fb_msg.feedback.phase
            if p == Jump.Feedback.PHASE_WALKING_TO_TAKEOFF:
                node.phase_label = "WALK (REAL EKF)"
            elif p == Jump.Feedback.PHASE_FREEZING_MAP:
                node.phase_label = "FREEZE MAP"
            elif p == Jump.Feedback.PHASE_JUMPING:
                node.phase_label = "BLIND JUMP"
            elif p == Jump.Feedback.PHASE_LANDED:
                node.phase_label = "LANDED (0-N)"

        send_fut = node.jump_client.send_goal_async(goal, feedback_callback=_on_fb)
        while not send_fut.done():
            rclpy.spin_once(node, timeout_sec=0.02)
        gh = send_fut.result()
        res_fut = gh.get_result_async()
        t_g = time.monotonic()
        while not res_fut.done() and time.monotonic() - t_g < 45.0:
            rclpy.spin_once(node, timeout_sec=0.02)

        res = res_fut.result().result
        print(f"Recorded {len(node.frames)} frames | success={res.success} | failure_contact={node.failure_contact}")
        if not res.success or node.failure_contact or len(node.frames) < 10:
            return 1

        args.out_gif.parent.mkdir(parents=True, exist_ok=True)
        pil_frames = [
            PILImage.fromarray(f).quantize(colors=96, method=PILImage.Quantize.FASTOCTREE, dither=PILImage.Dither.NONE)
            for f in node.frames
        ]
        pil_frames[0].save(
            args.out_gif,
            save_all=True,
            append_images=pil_frames[1:],
            duration=120,
            loop=0,
            optimize=True,
        )
        size_kb = args.out_gif.stat().st_size / 1024.0
        print(f"Saved {args.out_gif} ({size_kb:.1f} KB, {len(pil_frames)} frames)")

        if args.out_png is not None:
            # Save a keyframe right around takeoff/jump (~65% through clip).
            idx = min(len(node.frames) - 1, int(len(node.frames) * 0.65))
            PILImage.fromarray(node.frames[idx]).save(args.out_png)
            print(f"Saved keyframe {args.out_png}")
        return 0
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
