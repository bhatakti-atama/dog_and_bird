#!/usr/bin/env python3
"""Stage 2b live E2E verification in full `mode:=real` (Go2 EDU and Go2 X LiDAR-only).

Subscribes ONLY to real runtime topics (zero `/ground_truth/*` subscriptions) so
`gt_quarantine_guard` enforces the strictest `mode:=real` policy throughout the run.
Reads physics ground-truth landing pose and failure-contact status from `mujoco_sim`'s
post-shutdown `eval_summary_path` JSON, and reads map RMSE/source breakdown from
`frozen_map_recorder`'s `.json` output.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from dog_bird_interfaces.action import Jump
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32, String


class Stage2bRealVerifier(Node):
    def __init__(self) -> None:
        super().__init__("stage2b_real_e2e_verifier")
        self.sim_time = 0.0
        self.dog_odom: Odometry | None = None
        self.bird_odom: Odometry | None = None
        self.fused_map: GridMap | None = None
        self.jump_map_count = 0
        self.lidar_count = 0
        self.bird_pts_count = 0
        self.dog_depth_pts_count = 0
        self.bird_delays_ms: list[float] = []
        self.tag_delays_ms: list[float] = []
        self.quarantine_violations: list[str] = []

        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.create_subscription(Odometry, "/dog/odom", self._on_dog_odom, 10)
        self.create_subscription(Odometry, "/bird/odom", self._on_bird_odom, 10)
        self.create_subscription(GridMap, "/fused_map", self._on_fused_map, 10)
        self.create_subscription(GridMap, "/dog/jump_map", self._on_jump_map, 10)
        self.create_subscription(PointCloud2, "/dog/lidar/points", self._on_lidar, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/bird/depth/points", self._on_bird_pts, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/dog/depth/points", self._on_dog_depth_pts, qos_profile_sensor_data)
        self.create_subscription(Float32, "/fusion/bird_delay_ms", self._on_bird_delay, 10)
        self.create_subscription(Float32, "/perception/tag_delay_ms", self._on_tag_delay, 10)
        self.create_subscription(String, "/quarantine/violations", self._on_qviol, 10)
        self.jump_client = ActionClient(self, Jump, "/dog/jump")

    def _on_clock(self, msg: Clock) -> None:
        self.sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _on_dog_odom(self, msg: Odometry) -> None:
        self.dog_odom = msg

    def _on_bird_odom(self, msg: Odometry) -> None:
        self.bird_odom = msg

    def _on_fused_map(self, msg: GridMap) -> None:
        self.fused_map = msg

    def _on_jump_map(self, _msg: GridMap) -> None:
        self.jump_map_count += 1

    def _on_lidar(self, _msg: PointCloud2) -> None:
        self.lidar_count += 1

    def _on_bird_pts(self, _msg: PointCloud2) -> None:
        self.bird_pts_count += 1

    def _on_dog_depth_pts(self, _msg: PointCloud2) -> None:
        self.dog_depth_pts_count += 1

    def _on_bird_delay(self, msg: Float32) -> None:
        self.bird_delays_ms.append(float(msg.data))

    def _on_tag_delay(self, msg: Float32) -> None:
        self.tag_delays_ms.append(float(msg.data))

    def _on_qviol(self, msg: String) -> None:
        if msg.data.strip():
            self.quarantine_violations.append(msg.data.strip())


def run_trial(variant: str, domain_id: int) -> bool:
    assert variant in ("edu", "go2x")
    enable_dog_depth = "true" if variant == "edu" else "false"

    dogbird_data = Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))
    map_dir = dogbird_data / "real_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    before_jsons = set(map_dir.glob(f"*_{variant}.json"))

    with tempfile.TemporaryDirectory() as tmpd:
        eval_json = Path(tmpd) / f"sim_eval_{variant}.json"
        os.environ["ROS_DOMAIN_ID"] = str(domain_id)
        env = os.environ.copy()
        env["ROS_DOMAIN_ID"] = str(domain_id)

        cmd = [
            "ros2", "launch", "dog_bird_bringup", "stage2_real.launch.py",
            "mode:=real",
            "rviz:=false",
            f"enable_dog_depth:={enable_dog_depth}",
            "record_maps:=true",
            f"record_tag:={variant}",
            f"map_output_dir:={map_dir}",
            f"eval_summary_path:={eval_json}",
        ]
        launch = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid
        )

        rclpy.init()
        node = Stage2bRealVerifier()
        try:
            # 1. Wait for startup: EKF converged (< 0.25 cov), fused_map, lidar, bird depth points, /dog/jump.
            t_start = time.monotonic()
            while time.monotonic() - t_start < 25.0:
                rclpy.spin_once(node, timeout_sec=0.05)
                if (
                    node.dog_odom is not None
                    and node.dog_odom.pose.covariance[0] < 0.25
                    and node.fused_map is not None
                    and node.lidar_count >= 5
                    and node.bird_pts_count >= 5
                    and node.jump_client.wait_for_server(timeout_sec=0.05)
                ):
                    break

            if (
                node.dog_odom is None
                or node.fused_map is None
                or node.bird_pts_count < 5
                or not node.jump_client.server_is_ready()
            ):
                print(
                    f"[{variant.upper()}] FAIL: startup incomplete "
                    f"(odom={node.dog_odom is not None}, map={node.fused_map is not None}, "
                    f"lidar={node.lidar_count}, bird_pts={node.bird_pts_count}, "
                    f"jump_srv={node.jump_client.server_is_ready()})"
                )
                return False

            t_wall0 = time.monotonic()
            t_sim0 = node.sim_time

            # 2. Send Jump action goal: walk to (3.70, 2.00), accumulate + scout, freeze, jump to (4.95, 2.00, -0.15).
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

            send_fut = node.jump_client.send_goal_async(goal)
            t_send = time.monotonic()
            while not send_fut.done() and time.monotonic() - t_send < 10.0:
                rclpy.spin_once(node, timeout_sec=0.02)
            if not send_fut.done():
                print(f"[{variant.upper()}] FAIL: /dog/jump goal send timed out")
                return False
            gh = send_fut.result()
            if not gh.accepted:
                print(f"[{variant.upper()}] FAIL: /dog/jump goal rejected")
                return False

            res_fut = gh.get_result_async()
            t_goal = time.monotonic()
            while not res_fut.done() and time.monotonic() - t_goal < 60.0:
                rclpy.spin_once(node, timeout_sec=0.02)

            if not res_fut.done():
                print(f"[{variant.upper()}] FAIL: /dog/jump timed out")
                return False

            res = res_fut.result().result
            dt_wall = max(1e-3, time.monotonic() - t_wall0)
            dt_sim = max(0.0, node.sim_time - t_sim0)
            rtf = dt_sim / dt_wall

            # Verify strict mode:=real quarantine while stack is still running.
            guard_alive = any(name == "gt_quarantine_guard" for name, _ in node.get_node_names_and_namespaces())
            gt_subs = []
            for topic, _ in node.get_topic_names_and_types():
                if topic.startswith("/ground_truth/"):
                    for info in node.get_subscriptions_info_by_topic(topic):
                        if info.node_name != "_NODE_NAME_UNKNOWN_":
                            gt_subs.append((info.node_name, topic))

            # Give frozen_map_recorder 0.5 s to finish writing disk.
            t_flush = time.monotonic()
            while time.monotonic() - t_flush < 0.5:
                rclpy.spin_once(node, timeout_sec=0.05)

            bird_delay_p50 = (
                sorted(node.bird_delays_ms)[len(node.bird_delays_ms) // 2] if node.bird_delays_ms else -1.0
            )
            tag_delay_p50 = (
                sorted(node.tag_delays_ms)[len(node.tag_delays_ms) // 2] if node.tag_delays_ms else -1.0
            )
            dog_depth_count = node.dog_depth_pts_count
            jump_map_count = node.jump_map_count
            q_viols = list(node.quarantine_violations)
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

        # Read post-shutdown simulator ground-truth physics summary.
        if not eval_json.is_file():
            print(f"[{variant.upper()}] FAIL: missing sim eval summary {eval_json}")
            return False
        sim_eval = json.loads(eval_json.read_text())
        gt_xyz = sim_eval["final_dog_xyz"]
        gt_err_xy = math.hypot(gt_xyz[0] - 4.95, gt_xyz[1] - 2.00)
        had_fc = bool(sim_eval["had_failure_contact"])

        # Read newly recorded frozen map summary.
        after_jsons = sorted(set(map_dir.glob(f"*_{variant}.json")) - before_jsons)
        if not after_jsons:
            print(f"[{variant.upper()}] FAIL: frozen_map_recorder did not save a map JSON in {map_dir}")
            return False
        map_sum = json.loads(after_jsons[-1].read_text())
        near_rmse = float(map_sum["near_edge"]["rmse_m"])
        land_rmse = float(map_sum["landing"]["rmse_m"])
        near_cov = float(map_sum["near_edge"]["coverage"])
        land_cov = float(map_sum["landing"]["coverage"])
        dog_cells = int(map_sum["total_dog_only_cells"]) + int(map_sum["total_both_cells"])
        bird_cells = int(map_sum["total_bird_only_cells"]) + int(map_sum["total_both_cells"])

        print(
            f"[{variant.upper()}] RESULT: success={res.success} reason='{res.reason}' "
            f"gt_final=({gt_xyz[0]:.3f},{gt_xyz[1]:.3f},{gt_xyz[2]:.3f}) gt_err={gt_err_xy:.3f}m "
            f"failure_contact={had_fc}"
        )
        print(
            f"[{variant.upper()}] MAP: near_rmse={near_rmse:.4f}m (cov={near_cov:.2f}) "
            f"land_rmse={land_rmse:.4f}m (cov={land_cov:.2f}) "
            f"dog_cells={dog_cells} bird_cells={bird_cells} saved={after_jsons[-1].name}"
        )
        print(
            f"[{variant.upper()}] METRICS: rtf={rtf:.2f}x bird_delay_p50={bird_delay_p50:.1f}ms "
            f"tag_delay_p50={tag_delay_p50:.1f}ms dog_depth_pts={dog_depth_count} "
            f"guard_alive={guard_alive} gt_subs={gt_subs} q_viols={q_viols}"
        )

        depth_ok = (dog_depth_count > 0) if variant == "edu" else (dog_depth_count == 0)
        passed = (
            res.success
            and not had_fc
            and gt_err_xy <= 0.15
            and jump_map_count >= 1
            and near_cov >= 0.80
            and land_cov >= 0.80
            and math.isfinite(near_rmse) and near_rmse <= 0.04
            and math.isfinite(land_rmse) and land_rmse <= 0.04
            and dog_cells > 50
            and bird_cells > 50
            and depth_ok
            and rtf >= 0.90
            and guard_alive
            and len(gt_subs) == 0
            and len(q_viols) == 0
        )
        print(f"[{variant.upper()}] STAGE 2B REAL E2E VERDICT:", "PASS" if passed else "FAIL")
        return passed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["edu", "go2x", "both"], default="both")
    args = ap.parse_args()

    ok = True
    if args.mode in ("edu", "both"):
        ok = run_trial("edu", domain_id=44) and ok
    if args.mode in ("go2x", "both"):
        ok = run_trial("go2x", domain_id=45) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
