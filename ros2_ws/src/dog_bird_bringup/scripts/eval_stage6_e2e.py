#!/usr/bin/env python3
"""Plan 8 Task 5: Stage 6 live mode:=real E2E gate & N=10 reliability batch.

Runs strictly in `mode:=real` (0 `/ground_truth/*` subscriptions; `gt_quarantine_guard` active).
Supports:
  --suite gate   : 1 Go2 EDU + 1 Go2 X LiDAR-only + 1 Step-Up Refusal (+0.50 m) negative control
  --suite batch  : N=10 randomized all-rough Stage 6 missions (6 Go2 EDU + 4 Go2 X LiDAR-only)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DOGBIRD_DATA = Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))
DEFAULT_OUT_DIR = DEFAULT_DOGBIRD_DATA / "eval/stage6_e2e"
TRAINING_PYTHON = REPO_ROOT / "training/.venv/bin/python"
SCENE_BUILDER = REPO_ROOT / "ros2_ws/src/dog_bird_sim/scripts/build_stage6_canyon.py"
DEFAULT_SCENE = REPO_ROOT / "ros2_ws/src/dog_bird_sim/scenes/stage6_rough_stepup_canyon.xml"
REFUSAL_SCENE = REPO_ROOT / "ros2_ws/src/dog_bird_sim/scenes/stage6_stepup_refusal_canyon.xml"
TARGET_XYZ = (8.95, 0.0, -0.05)


def _stop_launch_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=12.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5.0)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass


def _build_stage6_scene(
    out_xml: Path,
    *,
    gap_b_width: float,
    drop: float,
    finale_rise: float,
    roughness: float,
    seed: int,
) -> Path:
    cmd = [
        str(TRAINING_PYTHON),
        str(SCENE_BUILDER),
        "--out",
        str(out_xml),
        "--gap-b-width",
        f"{gap_b_width:.4f}",
        "--drop",
        f"{drop:.4f}",
        "--finale-rise",
        f"{finale_rise:.4f}",
        "--roughness",
        f"{roughness:.4f}",
        "--seed",
        str(seed),
        "--skip-refusal",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return out_xml


def _run_live_episode(
    *,
    scene_xml: Path,
    enable_dog_depth: bool,
    jump_policy: str,
    timeout_wall_s: float,
    tag: str,
) -> dict:
    import rclpy
    from rclpy.node import Node
    from dog_bird_interfaces.msg import RouteDecision
    from rosgraph_msgs.msg import Clock
    from std_msgs.msg import String

    with tempfile.TemporaryDirectory(prefix=f"stage6_{tag}_") as td:
        summary_path = Path(td) / "eval_summary.json"
        launch_log = Path(td) / "launch.log"
        env = os.environ.copy()
        env["DOGBIRD_REPO_ROOT"] = str(REPO_ROOT)

        launch_cmd = [
            "ros2",
            "launch",
            "dog_bird_bringup",
            "stage6_rough_stepup.launch.py",
            "mode:=real",
            "rviz:=false",
            f"enable_dog_depth:={'true' if enable_dog_depth else 'false'}",
            "record_maps:=false",
            f"scene_xml:={scene_xml}",
            f"eval_summary_path:={summary_path}",
        ]
        if jump_policy:
            launch_cmd.append(f"jump_policy:={jump_policy}")

        log_fh = launch_log.open("w")
        proc = subprocess.Popen(
            launch_cmd,
            env=env,
            start_new_session=True,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )

        class Monitor(Node):
            def __init__(self) -> None:
                super().__init__(f"stage6_eval_monitor_{tag}")
                self.sim_time = 0.0
                self.first_sim_time: float | None = None
                self.first_wall_time: float | None = None
                self.mission_state = "INIT"
                self.states_seen: list[str] = []
                self.decisions: list[dict] = []
                self.quarantine_violations: list[str] = []

                self.create_subscription(Clock, "/clock", self._on_clock, 10)
                self.create_subscription(String, "/mission/state", self._on_state, 10)
                self.create_subscription(RouteDecision, "/planner/route_decision", self._on_decision, 10)
                self.create_subscription(String, "/quarantine/violations", self._on_qviol, 10)

            def _on_clock(self, msg: Clock) -> None:
                t = msg.clock.sec + msg.clock.nanosec * 1e-9
                self.sim_time = t
                if self.first_sim_time is None and t > 0.05:
                    self.first_sim_time = t
                    self.first_wall_time = time.monotonic()

            def _on_state(self, msg: String) -> None:
                st = msg.data.strip()
                if st and st != self.mission_state:
                    self.mission_state = st
                    self.states_seen.append(st)

            def _on_decision(self, msg: RouteDecision) -> None:
                self.decisions.append(
                    {
                        "t": round(self.sim_time, 2),
                        "route_id": msg.route_id,
                        "decision": int(msg.decision),
                        "width_m": round(float(msg.measured_width_m), 3),
                        "drop_m": round(float(msg.measured_drop_m), 3),
                        "roughness_m": round(float(msg.measured_roughness_m), 3),
                        "reason": msg.reason,
                    }
                )

            def _on_qviol(self, msg: String) -> None:
                if msg.data.strip():
                    self.quarantine_violations.append(msg.data.strip())

        rclpy.init()
        node = Monitor()
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < timeout_wall_s:
                rclpy.spin_once(node, timeout_sec=0.05)
                if node.mission_state in ("MISSION_COMPLETE", "MISSION_INFEASIBLE", "MISSION_FAILED"):
                    t_done = time.monotonic()
                    while time.monotonic() - t_done < 1.0:
                        rclpy.spin_once(node, timeout_sec=0.05)
                    break
        finally:
            wall_end = time.monotonic()
            _stop_launch_group(proc)
            log_fh.close()
            sim_dt = (node.sim_time - node.first_sim_time) if node.first_sim_time is not None else 0.0
            wall_dt = (wall_end - node.first_wall_time) if node.first_wall_time is not None else 1.0
            rtf = sim_dt / max(wall_dt, 1e-3)
            result = {
                "tag": tag,
                "robot_mode": "go2_edu" if enable_dog_depth else "go2_x_lidar_only",
                "scene": scene_xml.name,
                "mission_state": node.mission_state,
                "sim_time_s": round(node.sim_time, 2),
                "rtf": round(rtf, 3),
                "quarantine_violations": len(node.quarantine_violations),
                "decisions": node.decisions,
                "n_jump_decisions": sum(1 for d in node.decisions if d["decision"] == 0),
                "n_refuse_decisions": sum(1 for d in node.decisions if d["decision"] == 1),
                "n_infeasible_decisions": sum(1 for d in node.decisions if d["decision"] == 2),
            }
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

        eval_data = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        fxyz = eval_data.get("final_dog_xyz", [0.0, 0.0, 0.0])
        terr_xy = math.hypot(float(fxyz[0]) - TARGET_XYZ[0], float(fxyz[1]) - TARGET_XYZ[1])
        result.update(
            {
                "final_dog_xyz": [round(float(v), 3) for v in fxyz],
                "target_err_xy_m": round(terr_xy, 3),
                "had_failure_contact": bool(eval_data.get("had_failure_contact", True)),
                "peak_foot_grf_bw": round(float(eval_data.get("peak_foot_grf_bw", 0.0)), 2),
                "peak_power_w": round(float(eval_data.get("peak_power_w", 0.0)), 1),
                "peak_torque_pct": round(float(eval_data.get("peak_torque_pct", 0.0)), 1),
            }
        )
        return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 6 live mode:=real E2E gate & reliability batch.")
    ap.add_argument("--suite", choices=("gate", "batch"), default="gate")
    ap.add_argument("--jump-policy", type=str, default="")
    ap.add_argument("--timeout-wall-s", type=float, default=180.0)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    if args.suite == "gate":
        runs = [
            ("edu_stepup", DEFAULT_SCENE, True),
            ("go2x_stepup", DEFAULT_SCENE, False),
            ("stepup_refusal", REFUSAL_SCENE, True),
        ]
        for tag, scene, depth in runs:
            print(f"\n[stage6-gate] Running {tag} ({scene.name}, depth={depth})...", flush=True)
            res = _run_live_episode(
                scene_xml=scene,
                enable_dog_depth=depth,
                jump_policy=args.jump_policy,
                timeout_wall_s=args.timeout_wall_s,
                tag=tag,
            )
            rows.append(res)
            print(
                f"  -> state={res['mission_state']} err_xy={res['target_err_xy_m']:.3f}m "
                f"z={res['final_dog_xyz'][2]:.3f}m fc={res['had_failure_contact']} "
                f"GRF={res['peak_foot_grf_bw']:.2f}BW P={res['peak_power_w']:.0f}W "
                f"RTF={res['rtf']:.2f}x qviols={res['quarantine_violations']} "
                f"decisions={res['decisions']}",
                flush=True,
            )
    else:
        # N=10 randomized all-rough Stage 6 missions: 6 Go2 EDU + 4 Go2 X LiDAR-only.
        configs = [
            (0.45, 0.25, 0.20, 0.02, 101, True),
            (0.40, 0.25, 0.20, 0.02, 102, True),
            (0.45, 0.25, 0.18, 0.02, 103, True),
            (0.42, 0.25, 0.20, 0.018, 104, True),
            (0.45, 0.22, 0.20, 0.02, 105, True),
            (0.45, 0.25, 0.20, 0.02, 106, True),
            (0.45, 0.25, 0.20, 0.02, 201, False),
            (0.42, 0.25, 0.18, 0.02, 202, False),
            (0.45, 0.22, 0.20, 0.018, 203, False),
            (0.45, 0.25, 0.20, 0.02, 204, False),
        ]
        with tempfile.TemporaryDirectory(prefix="stage6_batch_scenes_") as td:
            for i, (w_b, drop, rise, rough, seed, depth) in enumerate(configs):
                scene_xml = _build_stage6_scene(
                    Path(td) / f"stage6_b{i}_s{seed}.xml",
                    gap_b_width=w_b,
                    drop=drop,
                    finale_rise=rise,
                    roughness=rough,
                    seed=seed,
                )
                tag = f"b{i}_{'edu' if depth else 'go2x'}_s{seed}"
                print(
                    f"\n[stage6-batch {i+1}/10] {tag}: w={w_b} drop={drop} rise={rise} rough={rough}...",
                    flush=True,
                )
                res = _run_live_episode(
                    scene_xml=scene_xml,
                    enable_dog_depth=depth,
                    jump_policy=args.jump_policy,
                    timeout_wall_s=args.timeout_wall_s,
                    tag=tag,
                )
                res.update({"gap_b_width": w_b, "drop": drop, "finale_rise": rise, "roughness": rough, "seed": seed})
                rows.append(res)
                print(
                    f"  -> state={res['mission_state']} err_xy={res['target_err_xy_m']:.3f}m "
                    f"z={res['final_dog_xyz'][2]:.3f}m fc={res['had_failure_contact']} "
                    f"GRF={res['peak_foot_grf_bw']:.2f}BW P={res['peak_power_w']:.0f}W "
                    f"RTF={res['rtf']:.2f}x qviols={res['quarantine_violations']}",
                    flush=True,
                )

    out_json = args.out_dir / f"stage6_{args.suite}_results.json"
    out_json.write_text(json.dumps(rows, indent=2) + "\n")
    out_csv = args.out_dir / f"stage6_{args.suite}_results.csv"
    fieldnames = [
        "tag",
        "robot_mode",
        "scene",
        "mission_state",
        "target_err_xy_m",
        "had_failure_contact",
        "peak_foot_grf_bw",
        "peak_power_w",
        "peak_torque_pct",
        "rtf",
        "sim_time_s",
        "quarantine_violations",
        "n_jump_decisions",
        "n_refuse_decisions",
    ]
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out_json} and {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
