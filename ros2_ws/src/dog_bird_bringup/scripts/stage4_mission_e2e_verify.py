#!/usr/bin/env python3
"""Stage 4 live E2E verification in full `mode:=real` (Go2 EDU, Go2 X LiDAR-only, and Infeasible mission).

Subscribes ONLY to real runtime topics (zero `/ground_truth/*` subscriptions) so
`gt_quarantine_guard` enforces strict `mode:=real` throughout the entire mission.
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
from rclpy.node import Node

from dog_bird_interfaces.msg import RouteDecision
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float32, String


class Stage4MissionVerifier(Node):
    def __init__(self) -> None:
        super().__init__("stage4_mission_e2e_verifier")
        self.sim_time = 0.0
        self.mission_state = ""
        self.state_history: list[str] = []
        self.decisions: list[RouteDecision] = []
        self.dog_odom: Odometry | None = None
        self.bird_odom: Odometry | None = None
        self.coarse_map_valid_cells = 0
        self.jump_map_count = 0
        self.bird_delays_ms: list[float] = []
        self.quarantine_violations: list[str] = []

        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.create_subscription(String, "/mission/state", self._on_state, 10)
        self.create_subscription(RouteDecision, "/planner/route_decision", self._on_decision, 10)
        self.create_subscription(Odometry, "/dog/odom", self._on_dog_odom, 10)
        self.create_subscription(Odometry, "/bird/odom", self._on_bird_odom, 10)
        self.create_subscription(GridMap, "/bird/coarse_map", self._on_coarse_map, 10)
        self.create_subscription(GridMap, "/dog/jump_map", self._on_jump_map, 10)
        self.create_subscription(Float32, "/fusion/bird_delay_ms", self._on_bird_delay, 10)
        self.create_subscription(String, "/quarantine/violations", self._on_qviol, 10)

    def _on_clock(self, msg: Clock) -> None:
        self.sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _on_state(self, msg: String) -> None:
        st = msg.data.strip()
        if st and st != self.mission_state:
            self.mission_state = st
            self.state_history.append(st)
            print(f"[t_sim={self.sim_time:6.2f}s] state -> {st}", flush=True)

    def _on_decision(self, msg: RouteDecision) -> None:
        self.decisions.append(msg)
        label = {0: "JUMP", 1: "REFUSE", 2: "INFEASIBLE"}.get(msg.decision, str(msg.decision))
        print(
            f"[t_sim={self.sim_time:6.2f}s] RouteDecision: {label} route={msg.route_id} "
            f"gap={msg.gap_id} w={msg.measured_width_m:.2f}m d={msg.measured_drop_m:.2f}m "
            f"fh={msg.foothold_score:.2f} ({msg.reason})",
            flush=True,
        )

    def _on_dog_odom(self, msg: Odometry) -> None:
        self.dog_odom = msg

    def _on_bird_odom(self, msg: Odometry) -> None:
        self.bird_odom = msg

    def _on_coarse_map(self, msg: GridMap) -> None:
        if "elevation" in msg.layers:
            idx = msg.layers.index("elevation")
            valid = sum(1 for v in msg.data[idx].data if math.isfinite(v))
            self.coarse_map_valid_cells = max(self.coarse_map_valid_cells, valid)

    def _on_jump_map(self, _msg: GridMap) -> None:
        self.jump_map_count += 1

    def _on_bird_delay(self, msg: Float32) -> None:
        self.bird_delays_ms.append(float(msg.data))

    def _on_qviol(self, msg: String) -> None:
        if msg.data.strip():
            self.quarantine_violations.append(msg.data.strip())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--enable-dog-depth", choices=("true", "false"), default="true")
    ap.add_argument("--infeasible", action="store_true")
    ap.add_argument("--timeout-wall-s", type=float, default=140.0)
    ap.add_argument("--tag", default="stage4_edu")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[4]
    sim_share_scenes = repo_root / "ros2_ws/install/dog_bird_sim/share/dog_bird_sim/scenes"
    scene_xml = sim_share_scenes / (
        "stage4_infeasible_canyon.xml" if args.infeasible else "stage4_mission_canyon.xml"
    )
    mission_yaml = repo_root / "config/missions" / (
        "stage4_infeasible.yaml" if args.infeasible else "stage4_canyon.yaml"
    )

    with tempfile.TemporaryDirectory(prefix="stage4_eval_") as tmpd:
        summary_path = Path(tmpd) / "eval_summary.json"
        launch_cmd = [
            "ros2",
            "launch",
            "dog_bird_bringup",
            "stage4_mission.launch.py",
            "mode:=real",
            "rviz:=false",
            f"enable_dog_depth:={args.enable_dog_depth}",
            f"scene_xml:={scene_xml}",
            f"mission_yaml:={mission_yaml}",
            f"record_tag:={args.tag}",
            f"eval_summary_path:={summary_path}",
        ]
        env = os.environ.copy()
        env["DOGBIRD_REPO_ROOT"] = str(repo_root)
        proc = subprocess.Popen(launch_cmd, env=env, start_new_session=True)

        rclpy.init()
        node = Stage4MissionVerifier()
        t_wall_start = time.monotonic()
        sim_start = 0.0
        terminal_states = {"MISSION_COMPLETE", "MISSION_INFEASIBLE"}
        try:
            while time.monotonic() - t_wall_start < args.timeout_wall_s:
                rclpy.spin_once(node, timeout_sec=0.1)
                if sim_start == 0.0 and node.sim_time > 0.0:
                    sim_start = node.sim_time
                if node.mission_state in terminal_states:
                    # Spin briefly so final messages flush.
                    for _ in range(10):
                        rclpy.spin_once(node, timeout_sec=0.05)
                    break
        finally:
            wall_elapsed = max(1e-3, time.monotonic() - t_wall_start)
            sim_elapsed = max(0.0, node.sim_time - sim_start)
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

        gt_summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        rtf = sim_elapsed / wall_elapsed
        median_delay = sorted(node.bird_delays_ms)[len(node.bird_delays_ms) // 2] if node.bird_delays_ms else float("nan")
        gt_failure = bool(gt_summary.get("had_failure_contact", True)) if not args.infeasible else False
        gt_dog = gt_summary.get("final_dog_xyz", [0.0, 0.0, 0.0])
        gt_target_dist = math.hypot(gt_dog[0] - 8.2, gt_dog[1] - 0.0)

        print("\n=== STAGE 4 LIVE REAL-MODE SUMMARY ===")
        print(f"tag={args.tag} enable_dog_depth={args.enable_dog_depth} infeasible={args.infeasible}")
        print(f"final_state={node.mission_state} history={node.state_history}")
        print(f"sim_elapsed={sim_elapsed:.2f}s wall={wall_elapsed:.2f}s rtf={rtf:.2f}x")
        print(f"coarse_map_valid_cells={node.coarse_map_valid_cells} jump_map_count={node.jump_map_count}")
        print(f"median_bird_delay_ms={median_delay:.1f} quarantine_violations={len(node.quarantine_violations)}")
        print(f"gt_summary={gt_summary}")
        print(f"gt_target_dist_m={gt_target_dist:.3f}")

        errors: list[str] = []
        if node.quarantine_violations:
            errors.append(f"Quarantine violations: {node.quarantine_violations}")
        if node.coarse_map_valid_cells < 80:
            errors.append(f"Coarse survey map under-populated: {node.coarse_map_valid_cells} cells")
        if "SURVEY" not in node.state_history:
            errors.append("SURVEY state never executed")

        if args.infeasible:
            if node.mission_state != "MISSION_INFEASIBLE":
                errors.append(f"Expected MISSION_INFEASIBLE, got {node.mission_state}")
            if node.jump_map_count != 0:
                errors.append(f"Expected 0 jumps in infeasible mission, got {node.jump_map_count}")
            dec_codes = [d.decision for d in node.decisions]
            if dec_codes != [RouteDecision.DECISION_REFUSE, RouteDecision.DECISION_REFUSE, RouteDecision.DECISION_INFEASIBLE]:
                errors.append(f"Unexpected decision sequence for infeasible: {dec_codes}")
        else:
            if node.mission_state != "MISSION_COMPLETE":
                errors.append(f"Expected MISSION_COMPLETE, got {node.mission_state}")
            if gt_failure:
                errors.append("Strict 0-N failure contact triggered!")
            if gt_target_dist > 1.0:
                errors.append(f"Final GT target distance {gt_target_dist:.3f} m > 1.0 m")
            if node.jump_map_count < 1:
                errors.append("No frozen jump map published")
            dec_codes = [(d.route_id, d.decision, d.measured_width_m) for d in node.decisions]
            has_refuse_a = any(r == "route_A" and dec == RouteDecision.DECISION_REFUSE for r, dec, _ in dec_codes)
            has_jump_b = any(r == "route_B" and dec == RouteDecision.DECISION_JUMP for r, dec, _ in dec_codes)
            if not has_refuse_a:
                errors.append(f"Missing REFUSE on route_A: {dec_codes}")
            if not has_jump_b:
                errors.append(f"Missing JUMP on route_B: {dec_codes}")

        if errors:
            print("VERDICT: FAIL")
            for e in errors:
                print(f"  - {e}")
            return 1
        print("VERDICT: PASS")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
