#!/usr/bin/env python3
"""Record Stage 3 live `mode:=real` rough-landing verification GIF (< 1 MB) using Pillow + NumPy:
Left:   Bird gimbal_rgb (AprilTag escort + landing scout)
Middle: Dog front_rgb approaching and jumping onto uneven 20 cm rubble (0.50 m gap, 0.25 m drop, 0.04 m rough)
Right:  Live source-colored `/fused_map` (Green=Dog-only, Blue=Bird-only, Cyan=Both) + Dog/Bird poses
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from PIL import Image as PILImage
import rclpy
from dog_bird_interfaces.action import Jump

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_stage2b_media import Stage2bMediaRecorder  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    os.environ["ROS_DOMAIN_ID"] = "48"
    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = "48"

    launch = subprocess.Popen(
        [
            "ros2", "launch", "dog_bird_bringup", "stage3_real.launch.py",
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
        goal.landing_target.pose.position.z = -0.25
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
        while not res_fut.done() and time.monotonic() - t_goal < 55.0:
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
