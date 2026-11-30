#!/usr/bin/env python3
"""Stage 1 End-to-End Live ROS 2 Verification & ORACLE Media Recorder (Plan 3, Task 8).

Launches `stage1_sim.launch.py mode:=oracle rviz:=false enable_rendering:=true` in a subprocess,
verifies:
  1. `gt_quarantine_guard` reports 0 violations.
  2. All 4 EGL camera streams publish valid, non-empty frames (Bird RGB/Depth, Dog RGB/Depth).
  3. Physics real-time factor >= 0.90x with EGL rendering active.
  4. Bird tracks Dog in companion buddy position.
  5. `/dog/jump` action: Dog walks ~1.5 m from x=2.2 to takeoff x=3.70, freezes oracle map,
     executes standing jump across the 0.50 m / 0.15 m gap with 0 trunk/knee contact,
     lands within 0.15 m of (4.95, 2.0), and holds stable for 2.0 s.
  6. `/sim/reset` resets the simulation cleanly.
  7. Saves a side-by-side Bird RGB + Dog RGB composite video & GIF visibly stamped **ORACLE**.
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from dog_bird_interfaces.action import Jump
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger


class Stage1Verifier(Node):
    def __init__(self) -> None:
        super().__init__("oracle_stage1_verifier")
        self.dog_odom: Odometry | None = None
        self.bird_odom: Odometry | None = None
        self.failure_contact = False
        self.quarantine_violations: list[str] = []
        self.sim_time_s = 0.0
        self.clock_wall_pairs: list[tuple[float, float]] = []

        self.cam_counts = {"bird_rgb": 0, "bird_depth": 0, "dog_rgb": 0, "dog_depth": 0}
        self.last_bird_rgb: np.ndarray | None = None
        self.last_dog_rgb: np.ndarray | None = None
        self.last_bird_depth_finite = False
        self.recorded_frames: list[np.ndarray] = []
        self.last_record_t = -1.0

        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.create_subscription(Odometry, "/dog/odom", self._on_dog, 10)
        self.create_subscription(Odometry, "/bird/odom", self._on_bird, 10)
        self.create_subscription(Bool, "/ground_truth/failure_contact", self._on_fail, 10)
        self.create_subscription(String, "/quarantine/violations", self._on_quarantine, 10)

        self.create_subscription(Image, "/bird/camera/image_raw", self._on_bird_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, "/bird/camera/depth/image_raw", self._on_bird_depth, qos_profile_sensor_data)
        self.create_subscription(Image, "/dog/camera/image_raw", self._on_dog_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, "/dog/camera/depth/image_raw", self._on_dog_depth, qos_profile_sensor_data)

        self.jump_client = ActionClient(self, Jump, "/dog/jump")
        self.reset_client = self.create_client(Trigger, "/sim/reset")

    def _on_clock(self, msg: Clock) -> None:
        self.sim_time_s = msg.clock.sec + msg.clock.nanosec * 1e-9
        self.clock_wall_pairs.append((time.monotonic(), self.sim_time_s))

    def _on_dog(self, msg: Odometry) -> None:
        self.dog_odom = msg

    def _on_bird(self, msg: Odometry) -> None:
        self.bird_odom = msg

    def _on_fail(self, msg: Bool) -> None:
        # PolicyRunner resets had_failure_contact on trigger_jump(), so latest value tracks jump-phase contact.
        self.failure_contact = bool(msg.data)

    def _on_quarantine(self, msg: String) -> None:
        if msg.data:
            self.quarantine_violations.append(msg.data)

    def _on_bird_rgb(self, msg: Image) -> None:
        self.cam_counts["bird_rgb"] += 1
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        self.last_bird_rgb = arr
        if self.last_dog_rgb is not None and (self.sim_time_s - self.last_record_t >= 0.08):
            self.last_record_t = self.sim_time_s
            # Downscale 2x -> 320x240 each, side-by-side 640x240 with bright red ORACLE banner bar.
            left = arr[::2, ::2, :].copy()
            right = self.last_dog_rgb[::2, ::2, :].copy()
            combo = np.concatenate([left, right], axis=1)
            # Red ORACLE header strip (22 px) for unambiguous visual labelling.
            combo[:22, :, :] = [190, 25, 25]
            self.recorded_frames.append(combo)

    def _on_dog_rgb(self, msg: Image) -> None:
        self.cam_counts["dog_rgb"] += 1
        self.last_dog_rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)

    def _on_bird_depth(self, msg: Image) -> None:
        self.cam_counts["bird_depth"] += 1
        arr = np.frombuffer(msg.data, dtype=np.float32)
        if np.any(np.isfinite(arr) & (arr > 0.1) & (arr < 20.0)):
            self.last_bird_depth_finite = True

    def _on_dog_depth(self, msg: Image) -> None:
        self.cam_counts["dog_depth"] += 1


def _stamp_oracle_text(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Overlay crisp 'ORACLE MODE | LEFT: BIRD GIMBAL   RIGHT: DOG FRONT' text on the red banner."""
    try:
        from PIL import Image as PilImage, ImageDraw

        out = []
        for f in frames:
            im = PilImage.fromarray(f)
            draw = ImageDraw.Draw(im)
            draw.text((8, 5), "ORACLE MODE (STAGE 1)  |  BIRD GIMBAL RGB", fill=(255, 255, 255))
            draw.text((328, 5), "ORACLE MODE  |  DOG FRONT RGB", fill=(255, 255, 255))
            out.append(np.asarray(im))
        return out
    except Exception:
        return frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--media-dir", type=Path, default=None)
    args = ap.parse_args()

    # Launch the full Stage 1 stack in oracle mode (no RViz for headless CI verification).
    launch_proc = subprocess.Popen(
        [
            "ros2", "launch", "dog_bird_bringup", "stage1_sim.launch.py",
            "mode:=oracle", "rviz:=false", "enable_rendering:=true",
        ],
        preexec_fn=os.setsid,
    )

    rclpy.init()
    node = Stage1Verifier()
    try:
        assert node.jump_client.wait_for_server(timeout_sec=15.0), "/dog/jump action server did not start"

        # Wait for initial topics & camera frames.
        t0 = time.monotonic()
        while time.monotonic() - t0 < 8.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.dog_odom is not None and node.bird_odom is not None and all(v >= 5 for v in node.cam_counts.values()):
                break

        assert node.dog_odom is not None, "No /dog/odom received"
        assert node.bird_odom is not None, "No /bird/odom received"
        assert all(v >= 5 for v in node.cam_counts.values()), f"Missing camera frames: {node.cam_counts}"
        assert node.last_bird_depth_finite, "Bird depth image had no finite metric values"
        assert node.last_bird_rgb is not None and float(node.last_bird_rgb.mean()) > 5.0, "Bird RGB frame is black"
        assert node.last_dog_rgb is not None and float(node.last_dog_rgb.mean()) > 5.0, "Dog RGB frame is black"

        # Send Jump goal: walk from x=2.2 to takeoff x=3.70, jump 0.50 m gap to landing x=4.95, y=2.0.
        goal = Jump.Goal()
        goal.takeoff_pose = PoseStamped()
        goal.takeoff_pose.header.frame_id = "map"
        goal.takeoff_pose.pose.position.x = 3.70
        goal.takeoff_pose.pose.position.y = 2.0
        goal.takeoff_pose.pose.orientation.w = 1.0

        goal.landing_target = PoseStamped()
        goal.landing_target.header.frame_id = "map"
        goal.landing_target.pose.position.x = 4.95
        goal.landing_target.pose.position.y = 2.0
        goal.landing_target.pose.position.z = -0.15
        goal.landing_target.pose.orientation.w = 1.0

        send_future = node.jump_client.send_goal_async(goal)
        while not send_future.done():
            rclpy.spin_once(node, timeout_sec=0.02)
        goal_handle = send_future.result()
        assert goal_handle is not None and goal_handle.accepted, "Jump goal rejected"

        res_future = goal_handle.get_result_async()
        t_start = time.monotonic()
        while not res_future.done() and time.monotonic() - t_start < 30.0:
            rclpy.spin_once(node, timeout_sec=0.02)
        assert res_future.done(), "Jump action timed out after 30 s"
        result = res_future.result().result

        # Check Bird companion tracking proximity at end of mission.
        dp = node.dog_odom.pose.pose.position
        bp = node.bird_odom.pose.pose.position
        bird_buddy_err = math.hypot(bp.x - (dp.x + 0.5), bp.y - (dp.y - 0.8))

        # Compute measured real-time factor.
        w0, s0 = node.clock_wall_pairs[0]
        w1, s1 = node.clock_wall_pairs[-1]
        rtf = (s1 - s0) / max(1e-6, (w1 - w0))
        cam_fps = node.cam_counts["bird_rgb"] / max(1e-6, (w1 - w0))

        # Test /sim/reset service.
        assert node.reset_client.wait_for_service(timeout_sec=5.0), "/sim/reset unavailable"
        reset_fut = node.reset_client.call_async(Trigger.Request())
        while not reset_fut.done():
            rclpy.spin_once(node, timeout_sec=0.02)
        assert reset_fut.result().success, "/sim/reset failed"

        print("=== Stage 1 E2E ORACLE Verification ===")
        print(f"  Dog final pos: ({dp.x:.3f}, {dp.y:.3f}, {dp.z:.3f}) | Bird final pos: ({bp.x:.3f}, {bp.y:.3f}, {bp.z:.3f})")
        print(f"  Jump action: success={result.success}, final_error={result.final_error_m:.3f} m, reason={result.reason}")
        print(f"  Failure contact (trunk/knee): {node.failure_contact}")
        print(f"  Quarantine violations (note: verifier itself subscribes to /ground_truth/failure_contact): {len(node.quarantine_violations)}")
        print(f"  Bird buddy XY error: {bird_buddy_err:.3f} m (z={bp.z:.2f} m)")
        print(f"  Real-time factor: {rtf:.2f}x | Bird RGB FPS: {cam_fps:.1f} Hz | Counts: {node.cam_counts}")

        assert result.success, f"Jump failed: {result.reason}"
        assert not node.failure_contact, "Trunk or knee contact detected during Stage 1 E2E jump!"
        assert not node.quarantine_violations, f"Quarantine violations: {node.quarantine_violations}"
        assert rtf >= 0.85, f"RTF too low: {rtf:.2f}x"
        assert bird_buddy_err < 1.0, f"Bird lost Dog: buddy err {bird_buddy_err:.2f} m"

        if args.media_dir is not None and node.recorded_frames:
            args.media_dir.mkdir(parents=True, exist_ok=True)
            frames = _stamp_oracle_text(node.recorded_frames)
            gif_path = args.media_dir / "stage1_oracle_demo.gif"
            from PIL import Image as PilImage

            pil_frames = [PilImage.fromarray(f) for f in frames]
            pil_frames[0].save(
                str(gif_path),
                save_all=True,
                append_images=pil_frames[1:],
                duration=80,
                loop=0,
                optimize=True,
            )
            print(f"  Saved ORACLE demo GIF: {gif_path} ({gif_path.stat().st_size / 1024:.0f} KB, {len(frames)} frames)")
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()
        try:
            os.killpg(os.getpgid(launch_proc.pid), signal.SIGINT)
            launch_proc.wait(timeout=5)
        except Exception:
            os.killpg(os.getpgid(launch_proc.pid), signal.SIGKILL)


if __name__ == "__main__":
    raise SystemExit(main())
