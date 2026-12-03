#!/usr/bin/env python3
"""Record a compact (< 1 MB) 3-panel Stage 4 live `mode:=real` mission GIF.

Panels:
  1. Bird gimbal RGB (survey, buddy escort, scout Gap A / Gap B, jump vantage)
  2. Dog front RGB (route A approach, detour to route B, blind rough jump, walk to GPS target)
  3. Top-down map (coarse survey map + live source-colored /fused_map + Dog/Bird + target + RouteDecision HUD)
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import rclpy
from rclpy.node import Node

from dog_bird_interfaces.msg import RouteDecision
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import String


class Stage4MediaRecorder(Node):
    def __init__(self) -> None:
        super().__init__("stage4_media_recorder")
        self.sim_time = 0.0
        self.mission_state = "INIT"
        self.last_decision = "Opening survey..."
        self.bird_rgb: np.ndarray | None = None
        self.dog_rgb: np.ndarray | None = None
        self.coarse_map: GridMap | None = None
        self.fused_map: GridMap | None = None
        self.dog_xy: tuple[float, float] | None = None
        self.bird_xy: tuple[float, float] | None = None
        self.frames: list[Image.Image] = []
        self._last_capture_sim = -1.0

        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.create_subscription(String, "/mission/state", self._on_state, 10)
        self.create_subscription(RouteDecision, "/planner/route_decision", self._on_decision, 10)
        self.create_subscription(RosImage, "/bird/camera/image_raw", self._on_bird_rgb, 5)
        self.create_subscription(RosImage, "/dog/camera/image_raw", self._on_dog_rgb, 5)
        self.create_subscription(GridMap, "/bird/coarse_map", self._on_coarse, 5)
        self.create_subscription(GridMap, "/fused_map", self._on_fused, 5)
        self.create_subscription(Odometry, "/dog/odom", self._on_dog_odom, 10)
        self.create_subscription(Odometry, "/bird/odom", self._on_bird_odom, 10)

    def _on_clock(self, msg: Clock) -> None:
        self.sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _on_state(self, msg: String) -> None:
        self.mission_state = msg.data.strip()

    def _on_decision(self, msg: RouteDecision) -> None:
        label = {0: "JUMP", 1: "REFUSE", 2: "INFEASIBLE"}.get(msg.decision, str(msg.decision))
        self.last_decision = f"{label} {msg.route_id}: w={msg.measured_width_m:.2f}m d={msg.measured_drop_m:.2f}m"

    def _on_bird_rgb(self, msg: RosImage) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        self.bird_rgb = arr.copy()

    def _on_dog_rgb(self, msg: RosImage) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        self.dog_rgb = arr.copy()

    def _on_coarse(self, msg: GridMap) -> None:
        self.coarse_map = msg

    def _on_fused(self, msg: GridMap) -> None:
        self.fused_map = msg

    def _on_dog_odom(self, msg: Odometry) -> None:
        self.dog_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def _on_bird_odom(self, msg: Odometry) -> None:
        self.bird_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def _render_map_panel(self, w: int, h: int) -> Image.Image:
        img = Image.new("RGB", (w, h), (22, 24, 30))
        draw = ImageDraw.Draw(img)
        # World bounds: x in [0.0, 9.5], y in [-4.5, 1.8]
        x_min, x_max = 0.0, 9.5
        y_min, y_max = -4.5, 1.8

        def to_px(wx: float, wy: float) -> tuple[int, int]:
            px = int((wx - x_min) / (x_max - x_min) * (w - 1))
            py = int((y_max - wy) / (y_max - y_min) * (h - 1))
            return px, py

        # 1. Draw coarse elevation background.
        if self.coarse_map is not None and "elevation" in self.coarse_map.layers:
            gm = self.coarse_map
            ei = gm.layers.index("elevation")
            arr = gm.data[ei]
            cols, rows = int(arr.layout.dim[0].size), int(arr.layout.dim[1].size)
            res = float(gm.info.resolution)
            cx, cy = float(gm.info.pose.position.x), float(gm.info.pose.position.y)
            lx, ly = float(gm.info.length_x), float(gm.info.length_y)
            data = arr.data
            for c in range(cols):
                wy = (cy + 0.5 * ly) - (c + 0.5) * res
                for r in range(rows):
                    z = data[c * rows + r]
                    if not math.isfinite(z):
                        continue
                    wx = (cx + 0.5 * lx) - (r + 0.5) * res
                    if not (x_min <= wx <= x_max and y_min <= wy <= y_max):
                        continue
                    px, py = to_px(wx, wy)
                    # Height grayscale: pit dark, lower ledge mid, upper plateau bright.
                    v = int(max(30, min(145, (z + 1.6) / 1.8 * 115 + 30)))
                    draw.rectangle([px - 2, py - 2, px + 2, py + 2], fill=(v, v, v + 8))

        # 2. Overlay fine /fused_map colored by source (Dog=green, Bird=blue, Both=cyan).
        if self.fused_map is not None and "source" in self.fused_map.layers:
            gm = self.fused_map
            si = gm.layers.index("source")
            arr = gm.data[si]
            cols, rows = int(arr.layout.dim[0].size), int(arr.layout.dim[1].size)
            res = float(gm.info.resolution)
            cx, cy = float(gm.info.pose.position.x), float(gm.info.pose.position.y)
            lx, ly = float(gm.info.length_x), float(gm.info.length_y)
            data = arr.data
            for c in range(0, cols, 2):
                wy = (cy + 0.5 * ly) - (c + 0.5) * res
                for r in range(0, rows, 2):
                    s = data[c * rows + r]
                    if not math.isfinite(s):
                        continue
                    wx = (cx + 0.5 * lx) - (r + 0.5) * res
                    if not (x_min <= wx <= x_max and y_min <= wy <= y_max):
                        continue
                    px, py = to_px(wx, wy)
                    color = (50, 220, 110) if s < 1.5 else ((70, 150, 255) if s < 2.5 else (60, 230, 230))
                    draw.rectangle([px - 1, py - 1, px + 1, py + 1], fill=color)

        # 3. GPS target marker at (8.2, 0.0).
        tx, ty = to_px(8.2, 0.0)
        draw.ellipse([tx - 6, ty - 6, tx + 6, ty + 6], outline=(60, 255, 110), width=2)

        # 4. Dog & Bird positions.
        if self.dog_xy is not None:
            dx, dy = to_px(*self.dog_xy)
            draw.ellipse([dx - 4, dy - 4, dx + 4, dy + 4], fill=(255, 190, 40))
        if self.bird_xy is not None:
            bx, by = to_px(*self.bird_xy)
            draw.ellipse([bx - 3, by - 3, bx + 3, by + 3], fill=(255, 80, 120))
        return img

    def maybe_capture(self, interval_s: float = 1.2) -> None:
        if self.bird_rgb is None or self.dog_rgb is None:
            return
        # Sample faster during EXECUTING_JUMP so the leap is clearly visible!
        dt = 0.25 if self.mission_state == "EXECUTING_JUMP" else interval_s
        if self.sim_time - self._last_capture_sim < dt:
            return
        self._last_capture_sim = self.sim_time

        pw, ph = 200, 150
        p1 = Image.fromarray(self.bird_rgb).resize((pw, ph), Image.Resampling.BILINEAR)
        p2 = Image.fromarray(self.dog_rgb).resize((pw, ph), Image.Resampling.BILINEAR)
        p3 = self._render_map_panel(pw, ph)

        canvas = Image.new("RGB", (pw * 3, ph + 28), (15, 17, 22))
        canvas.paste(p1, (0, 28))
        canvas.paste(p2, (pw, 28))
        canvas.paste(p3, (pw * 2, 28))
        draw = ImageDraw.Draw(canvas)
        header = f"Stage 4 REAL | t={self.sim_time:4.1f}s | {self.mission_state} | {self.last_decision}"
        draw.text((6, 7), header, fill=(240, 242, 245))
        draw.text((6, 30), "Bird RGB", fill=(255, 220, 80))
        draw.text((pw + 6, 30), "Dog RGB", fill=(100, 240, 140))
        draw.text((pw * 2 + 6, 30), "Coarse+Fused Map", fill=(90, 210, 255))
        self.frames.append(canvas)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timeout-wall-s", type=float, default=140.0)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    env["DOGBIRD_REPO_ROOT"] = str(repo_root)
    proc = subprocess.Popen(
        [
            "ros2",
            "launch",
            "dog_bird_bringup",
            "stage4_mission.launch.py",
            "mode:=real",
            "rviz:=false",
            "enable_dog_depth:=true",
            "record_maps:=false",
        ],
        env=env,
        start_new_session=True,
    )

    rclpy.init()
    node = Stage4MediaRecorder()
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < args.timeout_wall_s:
            rclpy.spin_once(node, timeout_sec=0.05)
            node.maybe_capture()
            if node.mission_state == "MISSION_COMPLETE":
                for _ in range(8):
                    rclpy.spin_once(node, timeout_sec=0.05)
                node.maybe_capture(interval_s=0.0)
                break
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        node.destroy_node()
        rclpy.shutdown()

    if not node.frames:
        print("ERROR: No frames captured")
        return 1

    # Subsample if needed to keep GIF comfortably under 1 MB.
    frames = node.frames
    if len(frames) > 65:
        idx = np.linspace(0, len(frames) - 1, 65).astype(int)
        frames = [frames[i] for i in idx]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pal_frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=96) for f in frames]
    pal_frames[0].save(
        args.out,
        save_all=True,
        append_images=pal_frames[1:],
        duration=160,
        loop=0,
        optimize=True,
    )
    size_kb = args.out.stat().st_size / 1024.0
    print(f"Saved Stage 4 media: {args.out} ({len(pal_frames)} frames, {size_kb:.1f} KB)")
    return 0 if size_kb < 1024.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
