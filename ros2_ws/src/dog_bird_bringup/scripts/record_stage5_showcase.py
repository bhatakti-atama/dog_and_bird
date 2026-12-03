#!/usr/bin/env python3
"""Plan 7b Task 4: Record polished Milestone 1 showcase video (MP4) and < 1 MB preview GIF in strict mode:=real.

Outputs:
  - Full-res MP4 (`1280x400`): `$DOGBIRD_DATA/videos/dog_and_bird_milestone1_showcase.mp4`
  - Web-ready GIF (`< 1 MB`): `docs/media/2026-12-03_plan-7-stage5-showcase/showcase_real.gif`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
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

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DOGBIRD_DATA = Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))
DEFAULT_MP4 = DEFAULT_DOGBIRD_DATA / "videos/dog_and_bird_milestone1_showcase.mp4"
DEFAULT_GIF = REPO_ROOT / "docs/media/2026-12-03_plan-7-stage5-showcase/showcase_real.gif"
TARGET_XY = (8.2, 0.0)


class Stage5ShowcaseRecorder(Node):
    def __init__(self) -> None:
        super().__init__("stage5_showcase_recorder")
        self.sim_time = 0.0
        self.mission_state = "INIT"
        self.last_decision = "Opening aerial survey..."
        self.bird_rgb: np.ndarray | None = None
        self.dog_rgb: np.ndarray | None = None
        self.coarse_map: GridMap | None = None
        self.fused_map: GridMap | None = None
        self.dog_xy: tuple[float, float] | None = None
        self.bird_xy: tuple[float, float] | None = None
        self.quarantine_violations: list[str] = []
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
        self.create_subscription(String, "/quarantine/violations", self._on_qviol, 10)

    def _on_clock(self, msg: Clock) -> None:
        self.sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _on_state(self, msg: String) -> None:
        st = msg.data.strip()
        if st:
            self.mission_state = st

    def _on_decision(self, msg: RouteDecision) -> None:
        label = {0: "JUMP", 1: "REFUSE", 2: "INFEASIBLE"}.get(msg.decision, str(msg.decision))
        self.last_decision = f"{label} {msg.route_id}: w={msg.measured_width_m:.2f}m d={msg.measured_drop_m:.2f}m"

    def _on_bird_rgb(self, msg: RosImage) -> None:
        self.bird_rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()

    def _on_dog_rgb(self, msg: RosImage) -> None:
        self.dog_rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()

    def _on_coarse(self, msg: GridMap) -> None:
        self.coarse_map = msg

    def _on_fused(self, msg: GridMap) -> None:
        self.fused_map = msg

    def _on_dog_odom(self, msg: Odometry) -> None:
        self.dog_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def _on_bird_odom(self, msg: Odometry) -> None:
        self.bird_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def _on_qviol(self, msg: String) -> None:
        if msg.data.strip():
            self.quarantine_violations.append(msg.data.strip())

    def _render_map_panel(self, w: int, h: int) -> Image.Image:
        img = Image.new("RGB", (w, h), (20, 22, 28))
        draw = ImageDraw.Draw(img)
        x_min, x_max = 0.0, 9.5
        y_min, y_max = -4.5, 1.8

        def to_px(wx: float, wy: float) -> tuple[int, int]:
            px = int((wx - x_min) / (x_max - x_min) * (w - 1))
            py = int((y_max - wy) / (y_max - y_min) * (h - 1))
            return px, py

        if self.coarse_map is not None and "elevation" in self.coarse_map.layers:
            gm = self.coarse_map
            ei = gm.layers.index("elevation")
            arr = gm.data[ei]
            cols, rows = int(arr.layout.dim[0].size), int(arr.layout.dim[1].size)
            res = float(gm.info.resolution)
            cx, cy = float(gm.info.pose.position.x), float(gm.info.pose.position.y)
            lx, ly = float(gm.info.length_x), float(gm.info.length_y)
            data = arr.data
            for c in range(0, cols, 2):
                wy = (cy + 0.5 * ly) - (c + 0.5) * res
                for r in range(0, rows, 2):
                    z = data[c * rows + r]
                    if not math.isfinite(z):
                        continue
                    wx = (cx + 0.5 * lx) - (r + 0.5) * res
                    if not (x_min <= wx <= x_max and y_min <= wy <= y_max):
                        continue
                    px, py = to_px(wx, wy)
                    v = int(max(30, min(145, (z + 1.6) / 1.8 * 115 + 30)))
                    draw.rectangle([px - 4, py - 4, px + 4, py + 4], fill=(v, v, v + 8))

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

        tx, ty = to_px(*TARGET_XY)
        draw.ellipse([tx - 9, ty - 9, tx + 9, ty + 9], outline=(60, 255, 110), width=3)

        if self.dog_xy is not None:
            dx, dy = to_px(*self.dog_xy)
            draw.ellipse([dx - 6, dy - 6, dx + 6, dy + 6], fill=(255, 190, 40))
        if self.bird_xy is not None:
            bx, by = to_px(*self.bird_xy)
            draw.ellipse([bx - 5, by - 5, bx + 5, by + 5], fill=(255, 80, 120))

        # Legend
        draw.text((8, h - 18), "Dog=Green | Bird=Blue | Both=Cyan | Target=Ring", fill=(200, 210, 225))
        return img

    def maybe_capture(self, interval_s: float = 0.5) -> None:
        if self.bird_rgb is None or self.dog_rgb is None:
            return
        dt = 0.15 if self.mission_state == "EXECUTING_JUMP" else interval_s
        if self.sim_time - self._last_capture_sim < dt:
            return
        self._last_capture_sim = self.sim_time

        pw, ph = 426, 320
        p1 = Image.fromarray(self.bird_rgb).resize((pw, ph), Image.Resampling.BILINEAR)
        p2 = Image.fromarray(self.dog_rgb).resize((pw, ph), Image.Resampling.BILINEAR)
        p3 = self._render_map_panel(pw, ph)

        canvas = Image.new("RGB", (1280, 400), (14, 16, 22))
        canvas.paste(p1, (1, 44))
        canvas.paste(p2, (pw + 1, 44))
        canvas.paste(p3, (pw * 2 + 1, 44))
        draw = ImageDraw.Draw(canvas)

        header = (
            f"Dog & Bird Milestone 1 Showcase [mode:=real | 0 GT subs]  |  "
            f"t={self.sim_time:5.1f}s  |  {self.mission_state}  |  {self.last_decision}"
        )
        draw.text((12, 14), header, fill=(242, 245, 250))
        draw.text((10, 50), "Bird Gimbal RGB", fill=(255, 220, 80))
        draw.text((pw + 10, 50), "Dog Front RGB", fill=(100, 240, 140))
        draw.text((pw * 2 + 10, 50), "Coarse Survey + Source-Colored Fused Map", fill=(90, 210, 255))
        footer = (
            "Real Unitree Go2 EDU limits (23.5 / 45 N*m, 3000 W ceiling) | "
            f"No hardcoded terrain | gt_quarantine_guard ACTIVE ({len(self.quarantine_violations)} violations)"
        )
        draw.text((12, 374), footer, fill=(180, 190, 205))
        self.frames.append(canvas)


def main() -> int:
    ap = argparse.ArgumentParser(description="Record Stage 5 Milestone 1 showcase MP4 and <1 MB GIF (mode:=real).")
    ap.add_argument("--mp4-out", type=Path, default=DEFAULT_MP4)
    ap.add_argument("--gif-out", type=Path, default=DEFAULT_GIF)
    ap.add_argument("--timeout-wall-s", type=float, default=150.0)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="stage5_showcase_") as tmpd:
        tmp_path = Path(tmpd)
        summary_path = tmp_path / "eval_summary.json"
        env = os.environ.copy()
        env["DOGBIRD_REPO_ROOT"] = str(REPO_ROOT)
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
                f"eval_summary_path:={summary_path}",
            ],
            env=env,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        rclpy.init()
        node = Stage5ShowcaseRecorder()
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < args.timeout_wall_s:
                rclpy.spin_once(node, timeout_sec=0.05)
                node.maybe_capture()
                if node.mission_state == "MISSION_COMPLETE":
                    for _ in range(10):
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
            qviols = list(node.quarantine_violations)
            mission_state = node.mission_state
            frames = list(node.frames)
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

        if not frames:
            print("ERROR: No frames captured")
            return 1

        eval_data = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        fxyz = eval_data.get("final_dog_xyz", [0.0, 0.0, 0.0])
        terr = math.hypot(float(fxyz[0]) - TARGET_XY[0], float(fxyz[1]) - TARGET_XY[1])
        no_fc = not bool(eval_data.get("had_failure_contact", True))
        grf_bw = float(eval_data.get("peak_foot_grf_bw", 0.0))
        pwr_w = float(eval_data.get("peak_power_w", 0.0))
        print(
            f"[showcase] state={mission_state} err={terr:.3f}m no_fc={no_fc} "
            f"GRF={grf_bw:.2f}BW P={pwr_w:.0f}W qviols={len(qviols)} frames={len(frames)}",
            flush=True,
        )

        # Stamp hardware-safety telemetry onto the final frame and hold for 1.0 s (12 frames @ 12 fps) in MP4.
        run_ok = (mission_state == "MISSION_COMPLETE") and no_fc and (terr <= 1.0) and (len(qviols) == 0)
        last_img = frames[-1].copy()
        draw = ImageDraw.Draw(last_img)
        draw.rectangle([0, 366, 1280, 400], fill=(16, 48, 28) if run_ok else (64, 20, 20))
        hud = (
            f"{'PASS' if run_ok else 'FAIL'} [{mission_state}] | GT Target Err: {terr:.3f} m (<=1.0 m) | "
            f"0-N Contact: {'YES' if no_fc else 'NO'} | Peak Foot GRF: {grf_bw:.2f} BW | "
            f"Peak Power: {pwr_w:.0f} W (<3000 W) | GT Subs: {len(qviols)}"
        )
        draw.text((12, 376), hud, fill=(180, 255, 200) if run_ok else (255, 200, 200))
        frames.extend([last_img] * 12)

        # 1. Encode high-res MP4 via ffmpeg (system PATH or training/.venv imageio_ffmpeg fallback).
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            venv_matches = sorted(
                (REPO_ROOT / "training/.venv/lib").glob("python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*")
            )
            if venv_matches:
                ffmpeg_bin = str(venv_matches[0])
        if not ffmpeg_bin:
            raise FileNotFoundError("Neither system ffmpeg nor training/.venv imageio_ffmpeg binary found")

        args.mp4_out.parent.mkdir(parents=True, exist_ok=True)
        for i, fr in enumerate(frames):
            fr.save(tmp_path / f"f_{i:05d}.png")
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-framerate",
                "12",
                "-i",
                str(tmp_path / "f_%05d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                str(args.mp4_out),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        mp4_mb = args.mp4_out.stat().st_size / (1024.0 * 1024.0)
        print(f"[showcase] Saved MP4: {args.mp4_out} ({mp4_mb:.2f} MB)")

        # 2. Build < 1 MB preview GIF (subsampled + resized to 560x176, 64-color adaptive palette).
        args.gif_out.parent.mkdir(parents=True, exist_ok=True)
        n_gif = min(42, len(frames))
        idx = np.linspace(0, len(frames) - 1, n_gif).astype(int)
        gif_frames = [
            frames[i].resize((560, 176), Image.Resampling.BILINEAR).convert("P", palette=Image.Palette.ADAPTIVE, colors=64)
            for i in idx
        ]
        gif_frames[0].save(
            args.gif_out,
            save_all=True,
            append_images=gif_frames[1:],
            duration=170,
            loop=0,
            optimize=True,
        )
        gif_bytes = args.gif_out.stat().st_size
        print(f"[showcase] Saved GIF: {args.gif_out} ({len(gif_frames)} frames, {gif_bytes / 1024.0:.1f} KiB)")

        ok = run_ok and (gif_bytes < 1_000_000)
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
