#!/usr/bin/env python3
"""Record Stage 2b live `mode:=real` verification GIF (< 1 MB) using pure Pillow + NumPy:
Left:   Bird gimbal_rgb (AprilTag escort + landing scout)
Middle: Dog front_rgb approaching and jumping the 0.50 m / 0.15 m gap on the real fused map
Right:  Live source-colored `/fused_map` (Green=Dog-only, Blue=Bird-only, Cyan=Both) + Dog/Bird poses
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
from PIL import Image as PILImage, ImageDraw

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from apriltag_msgs.msg import AprilTagDetectionArray
from dog_bird_interfaces.action import Jump
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image


class Stage2bMediaRecorder(Node):
    def __init__(self) -> None:
        super().__init__("stage2b_media_recorder")
        self.sim_time = 0.0
        self.dog_odom: Odometry | None = None
        self.bird_odom: Odometry | None = None
        self.fused_map: GridMap | None = None
        self.last_bird_rgb: np.ndarray | None = None
        self.last_dog_rgb: np.ndarray | None = None
        self.last_tag_corners: list[tuple[float, float]] | None = None
        self.last_tag_time = -1.0
        self.dog_trail: list[tuple[float, float]] = []
        self.frames: list[PILImage.Image] = []
        self.last_frame_t = -1.0
        self.phase_label = "APPROACH"

        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.create_subscription(Odometry, "/dog/odom", self._on_dog_odom, 10)
        self.create_subscription(Odometry, "/bird/odom", self._on_bird_odom, 10)
        self.create_subscription(GridMap, "/fused_map", self._on_map, 10)
        self.create_subscription(Image, "/bird/camera/image_raw", self._on_bird_rgb, 5)
        self.create_subscription(Image, "/dog/camera/image_raw", self._on_dog_rgb, 5)
        self.create_subscription(AprilTagDetectionArray, "/bird/apriltag/detections", self._on_det, 10)
        self.jump_client = ActionClient(self, Jump, "/dog/jump")

    def _on_clock(self, msg: Clock) -> None:
        self.sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _on_dog_odom(self, msg: Odometry) -> None:
        self.dog_odom = msg
        p = msg.pose.pose.position
        if not self.dog_trail or math.hypot(p.x - self.dog_trail[-1][0], p.y - self.dog_trail[-1][1]) > 0.04:
            self.dog_trail.append((p.x, p.y))

    def _on_bird_odom(self, msg: Odometry) -> None:
        self.bird_odom = msg

    def _on_map(self, msg: GridMap) -> None:
        self.fused_map = msg

    def _on_det(self, msg: AprilTagDetectionArray) -> None:
        for d in msg.detections:
            if d.id == 0:
                self.last_tag_corners = [(c.x, c.y) for c in d.corners]
                self.last_tag_time = self.sim_time
                break

    def _on_bird_rgb(self, msg: Image) -> None:
        self.last_bird_rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()

    def _on_dog_rgb(self, msg: Image) -> None:
        self.last_dog_rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()

    def _render_map_panel(self, w: int, h: int) -> PILImage.Image:
        img = PILImage.new("RGB", (w, h), (18, 18, 22))
        draw = ImageDraw.Draw(img)
        x0, x1 = 1.8, 5.8
        y0, y1 = 0.6, 3.4

        def w2p(wx: float, wy: float) -> tuple[int, int]:
            px = int((wx - x0) / (x1 - x0) * (w - 1))
            py = int((1.0 - (wy - y0) / (y1 - y0)) * (h - 1))
            return px, py

        if self.fused_map is not None and "elevation" in self.fused_map.layers and "source" in self.fused_map.layers:
            gm = self.fused_map
            ei = gm.layers.index("elevation")
            si = gm.layers.index("source")
            cols = int(gm.data[ei].layout.dim[0].size)
            rows = int(gm.data[ei].layout.dim[1].size)
            elev = np.asarray(gm.data[ei].data, dtype=np.float32).reshape((rows, cols), order="F")
            src = np.asarray(gm.data[si].data, dtype=np.float32).reshape((rows, cols), order="F")
            res = float(gm.info.resolution)
            cx, cy = float(gm.info.pose.position.x), float(gm.info.pose.position.y)
            lx, ly = float(gm.info.length_x), float(gm.info.length_y)

            for r in range(rows):
                wx = (cx + 0.5 * lx) - (r + 0.5) * res
                if wx < x0 or wx > x1:
                    continue
                for c in range(cols):
                    wy = (cy + 0.5 * ly) - (c + 0.5) * res
                    if wy < y0 or wy > y1:
                        continue
                    e = float(elev[r, c])
                    s = float(src[r, c])
                    if not math.isfinite(e) or not math.isfinite(s):
                        continue
                    shade = max(0.50, min(1.0, 0.85 + 0.8 * e))
                    if s == 1.0:
                        col = (int(40 * shade), int(220 * shade), int(90 * shade))    # Green = Dog-only
                    elif s == 2.0:
                        col = (int(70 * shade), int(150 * shade), int(255 * shade))   # Blue = Bird-only
                    else:
                        col = (int(50 * shade), int(230 * shade), int(235 * shade))   # Cyan = Both
                    px0, py0 = w2p(wx - 0.5 * res, wy + 0.5 * res)
                    px1, py1 = w2p(wx + 0.5 * res, wy - 0.5 * res)
                    draw.rectangle([px0, py0, max(px0 + 1, px1), max(py0 + 1, py1)], fill=col)

        # Gap edge reference lines & target cross.
        draw.line([w2p(4.0, y0), w2p(4.0, y1)], fill=(150, 150, 150), width=1)
        draw.line([w2p(4.5, y0), w2p(4.5, y1)], fill=(150, 150, 150), width=1)
        tx, ty = w2p(4.95, 2.0)
        draw.line([(tx - 5, ty), (tx + 5, ty)], fill=(255, 220, 40), width=2)
        draw.line([(tx, ty - 5), (tx, ty + 5)], fill=(255, 220, 40), width=2)

        if len(self.dog_trail) >= 2:
            draw.line([w2p(x, y) for x, y in self.dog_trail], fill=(255, 255, 255), width=2)
        if self.dog_odom is not None:
            p = self.dog_odom.pose.pose.position
            dx, dy = w2p(p.x, p.y)
            draw.ellipse([dx - 4, dy - 4, dx + 4, dy + 4], fill=(255, 255, 255))
        if self.bird_odom is not None:
            bp = self.bird_odom.pose.pose.position
            bx, by = w2p(bp.x, bp.y)
            draw.ellipse([bx - 4, by - 4, bx + 4, by + 4], fill=(255, 110, 40))

        draw.text((6, 4), "Fused Map (mode:=real)", fill=(240, 240, 240))
        draw.text((6, h - 14), "Dog", fill=(40, 220, 90))
        draw.text((34, h - 14), "Bird", fill=(70, 150, 255))
        draw.text((66, h - 14), "Both", fill=(50, 230, 235))
        draw.text((w - 78, h - 14), self.phase_label, fill=(255, 220, 40))
        return img

    def capture_frame_if_due(self, period_s: float = 0.25) -> None:
        if self.last_bird_rgb is None or self.last_dog_rgb is None:
            return
        if self.last_frame_t >= 0.0 and (self.sim_time - self.last_frame_t) < period_s:
            return
        self.last_frame_t = self.sim_time

        pw, ph = 240, 180
        bird_img = PILImage.fromarray(self.last_bird_rgb)
        if self.last_tag_corners and (self.sim_time - self.last_tag_time) < 0.25:
            bd = ImageDraw.Draw(bird_img)
            pts = list(self.last_tag_corners) + [self.last_tag_corners[0]]
            bd.line(pts, fill=(0, 255, 80), width=4)
        bird_s = bird_img.resize((pw, ph), PILImage.Resampling.BILINEAR)
        dog_s = PILImage.fromarray(self.last_dog_rgb).resize((pw, ph), PILImage.Resampling.BILINEAR)
        map_s = self._render_map_panel(pw, ph)

        ImageDraw.Draw(bird_s).text((6, 4), f"Bird RGB  t={self.sim_time:.1f}s", fill=(255, 255, 255))
        ImageDraw.Draw(dog_s).text((6, 4), "Dog Front RGB", fill=(255, 255, 255))

        panel = PILImage.new("RGB", (pw * 3, ph))
        panel.paste(bird_s, (0, 0))
        panel.paste(dog_s, (pw, 0))
        panel.paste(map_s, (pw * 2, 0))
        self.frames.append(panel)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    os.environ["ROS_DOMAIN_ID"] = "46"
    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = "46"

    launch = subprocess.Popen(
        [
            "ros2", "launch", "dog_bird_bringup", "stage2_real.launch.py",
            "mode:=real", "rviz:=false", "enable_dog_depth:=true", "record_maps:=false",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid,
    )

    rclpy.init()
    node = Stage2bMediaRecorder()
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 20.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if (
                node.dog_odom is not None
                and node.dog_odom.pose.covariance[0] < 0.25
                and node.fused_map is not None
                and node.last_bird_rgb is not None
                and node.jump_client.wait_for_server(timeout_sec=0.05)
            ):
                break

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
                node.phase_label = "APPROACH"
            elif p == Jump.Feedback.PHASE_FREEZING_MAP:
                node.phase_label = "FREEZE"
            elif p == Jump.Feedback.PHASE_JUMPING:
                node.phase_label = "JUMP"
            elif p == Jump.Feedback.PHASE_LANDED:
                node.phase_label = "LANDED"

        send_fut = node.jump_client.send_goal_async(goal, feedback_callback=_on_fb)
        t_send = time.monotonic()
        while not send_fut.done() and time.monotonic() - t_send < 10.0:
            rclpy.spin_once(node, timeout_sec=0.02)
            node.capture_frame_if_due()
        if not send_fut.done():
            print("FAIL: /dog/jump goal send timed out")
            return 1
        gh = send_fut.result()
        if not gh.accepted:
            print("FAIL: /dog/jump goal rejected")
            return 1
        res_fut = gh.get_result_async()
        t_goal = time.monotonic()
        while not res_fut.done() and time.monotonic() - t_goal < 50.0:
            rclpy.spin_once(node, timeout_sec=0.02)
            if node.dog_odom and node.dog_odom.pose.pose.position.x > 3.60 and node.phase_label == "APPROACH":
                node.phase_label = "SCOUT+SCAN"
            node.capture_frame_if_due()

        if not node.frames:
            print("FAIL: no frames captured")
            return 1
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pil_frames = [f.quantize(colors=96, method=PILImage.Quantize.FASTOCTREE) for f in node.frames]
        pil_frames[0].save(
            args.out,
            save_all=True,
            append_images=pil_frames[1:],
            duration=160,
            loop=0,
            optimize=True,
        )
        kb = args.out.stat().st_size / 1024.0
        print(f"Wrote {args.out} ({len(pil_frames)} frames, {kb:.1f} KB)")
        return 0 if kb < 1024.0 else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()
        try:
            os.killpg(os.getpgid(launch.pid), signal.SIGINT)
            launch.wait(timeout=8.0)
        except Exception:
            try:
                os.killpg(os.getpgid(launch.pid), signal.SIGKILL)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
