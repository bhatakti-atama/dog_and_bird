#!/usr/bin/env python3
"""Plan 12 Task 4: Stage 10 live mode:=real N=30 statistical E2E suite (20 Go2 EDU + 10 Go2 X).

Runs strictly in `mode:=real` (`0` `/ground_truth/*` subscribers; `gt_quarantine_guard` active)
with `sim2real_perturb:=true` (`delay=1` tick = 20 ms, `torque_scale` in [0.95, 1.05], `friction_scale` in [0.85, 1.00])
on `stage10_m2_showcase_canyon.xml` (`4 cm` continuous <hfield> + `1 cm/px` 3-tier baked texture).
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

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT_DIR = REPO_ROOT / ".agents/runs/plan-12-active-bird-sim2real/stage10_e2e"
TARGET_XY = (8.95, 0.0)


def _stop_launch_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5.0)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _run_one_episode(
    *,
    idx: int,
    variant: str,
    enable_dog_depth: bool,
    torque_scale: float,
    friction_scale: float,
    timeout_wall_s: float,
    domain_id: int,
) -> dict:
    import rclpy
    from rclpy.node import Node
    from dog_bird_interfaces.msg import RouteDecision
    from rosgraph_msgs.msg import Clock
    from std_msgs.msg import String

    with tempfile.TemporaryDirectory(prefix=f"stage10_{variant}_{idx:02d}_") as td:
        summary_path = Path(td) / "eval_summary.json"
        launch_log = Path(td) / "launch.log"
        env = os.environ.copy()
        env["DOGBIRD_REPO_ROOT"] = str(REPO_ROOT)
        env["ROS_DOMAIN_ID"] = str(domain_id)

        launch_cmd = [
            "ros2",
            "launch",
            "dog_bird_bringup",
            "stage10_m2_showcase.launch.py",
            "mode:=real",
            "rviz:=false",
            f"enable_dog_depth:={'true' if enable_dog_depth else 'false'}",
            "record_maps:=false",
            "sim2real_perturb:=true",
            "actuator_delay_steps:=1",
            f"torque_scale:={torque_scale:.3f}",
            f"friction_scale:={friction_scale:.3f}",
            f"eval_summary_path:={summary_path}",
        ]

        log_fh = launch_log.open("w")
        t_wall_start = time.monotonic()
        proc = subprocess.Popen(
            launch_cmd,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        mission_state = "UNKNOWN"
        sim_time = 0.0
        qviols: list[str] = []
        refused_a = False
        try:
            os.environ["ROS_DOMAIN_ID"] = str(domain_id)
            rclpy.init()
            node = Node(f"stage10_eval_{idx}")
            node.create_subscription(Clock, "/clock", lambda m: _set_t(m), 10)

            def _set_t(m: Clock) -> None:
                nonlocal sim_time
                sim_time = m.clock.sec + m.clock.nanosec * 1e-9

            def _on_state(m: String) -> None:
                nonlocal mission_state
                if m.data.strip():
                    mission_state = m.data.strip()

            def _on_q(m: String) -> None:
                if m.data.strip():
                    qviols.append(m.data.strip())

            def _on_dec(m: RouteDecision) -> None:
                nonlocal refused_a
                if m.route_id == "route_A" and m.decision == RouteDecision.DECISION_REFUSE:
                    refused_a = True

            node.create_subscription(String, "/mission/state", _on_state, 10)
            node.create_subscription(String, "/gt_quarantine/violation", _on_q, 10)
            node.create_subscription(RouteDecision, "/planner/route_decision", _on_dec, 10)

            while time.monotonic() - t_wall_start < timeout_wall_s:
                rclpy.spin_once(node, timeout_sec=0.1)
                if mission_state in ("MISSION_COMPLETE", "MISSION_INFEASIBLE"):
                    # Wait 1.0 s for clean settlement
                    t_end = time.monotonic()
                    while time.monotonic() - t_end < 1.0:
                        rclpy.spin_once(node, timeout_sec=0.1)
                    break
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        finally:
            wall_s = time.monotonic() - t_wall_start
            _stop_launch_group(proc)
            log_fh.close()

        eval_data = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        fxyz = eval_data.get("final_dog_xyz", [0.0, 0.0, 0.0])
        terr = math.hypot(float(fxyz[0]) - TARGET_XY[0], float(fxyz[1]) - TARGET_XY[1])
        no_fc = not bool(eval_data.get("had_failure_contact", True))
        rtf = sim_time / max(wall_s, 1e-3)
        return {
            "idx": idx,
            "variant": variant,
            "torque_scale": round(torque_scale, 3),
            "friction_scale": round(friction_scale, 3),
            "mission_state": mission_state,
            "success": mission_state == "MISSION_COMPLETE" and terr <= 0.65 and len(qviols) == 0,
            "no_failure_contact": no_fc,
            "refused_route_a": refused_a,
            "target_err_m": round(terr, 4),
            "peak_grf_bw": round(float(eval_data.get("peak_foot_grf_bw", 0.0)), 2),
            "peak_power_w": round(float(eval_data.get("peak_power_w", 0.0)), 1),
            "sim_time_s": round(sim_time, 2),
            "wall_time_s": round(wall_s, 2),
            "rtf": round(rtf, 3),
            "quarantine_violations": len(qviols),
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 10 live mode:=real N=30 E2E batch.")
    ap.add_argument("--n-edu", type=int, default=20)
    ap.add_argument("--n-go2x", type=int, default=10)
    ap.add_argument("--timeout-wall-s", type=float, default=135.0)
    ap.add_argument("--domain-id", type=int, default=77)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []

    schedule = [("go2_edu", True)] * args.n_edu + [("go2_x", False)] * args.n_go2x
    for idx, (variant, depth_on) in enumerate(schedule):
        tq = float(rng.uniform(0.95, 1.05))
        fr = float(rng.uniform(0.85, 1.00))
        row = _run_one_episode(
            idx=idx,
            variant=variant,
            enable_dog_depth=depth_on,
            torque_scale=tq,
            friction_scale=fr,
            timeout_wall_s=args.timeout_wall_s,
            domain_id=args.domain_id,
        )
        rows.append(row)
        print(
            f"[{idx+1:02d}/{len(schedule)}] {variant:7s} tq={tq:.2f} fr={fr:.2f} -> "
            f"{row['mission_state']:18s} ok={row['success']} no_fc={row['no_failure_contact']} "
            f"err={row['target_err_m']:.3f}m P={row['peak_power_w']:.0f}W RTF={row['rtf']:.2f} q={row['quarantine_violations']}",
            flush=True,
        )

    csv_path = args.out_dir / "stage10_e2e_rows.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def _agg(sub: list[dict]) -> dict:
        n = len(sub)
        k = sum(1 for r in sub if r["success"])
        k_nofc = sum(1 for r in sub if r["no_failure_contact"])
        lo, hi = _wilson_ci(k, n)
        return {
            "n": n,
            "success_count": k,
            "success_rate": round(k / max(1, n), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "zero_contact_rate": round(k_nofc / max(1, n), 4),
            "refused_route_a_count": sum(1 for r in sub if r["refused_route_a"]),
            "median_target_err_m": round(float(np.median([r["target_err_m"] for r in sub if r["success"]])) if k else 0.0, 4),
            "max_power_w": round(float(max(r["peak_power_w"] for r in sub)) if n else 0.0, 1),
            "mean_rtf": round(float(np.mean([r["rtf"] for r in sub])) if n else 0.0, 3),
            "total_quarantine_violations": sum(r["quarantine_violations"] for r in sub),
        }

    summary = {
        "overall": _agg(rows),
        "go2_edu": _agg([r for r in rows if r["variant"] == "go2_edu"]),
        "go2_x": _agg([r for r in rows if r["variant"] == "go2_x"]),
    }
    (args.out_dir / "stage10_e2e_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== Stage 10 Live mode:=real Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
