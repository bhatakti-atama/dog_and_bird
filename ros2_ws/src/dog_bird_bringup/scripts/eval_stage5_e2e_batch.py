#!/usr/bin/env python3
"""Plan 7b Task 2: Full-pipeline mode:=real E2E batch (N=30: 20 Go2 EDU + 10 Go2 X) & 6x4 refusal sweep.

Runs strictly in `--mode real` (mechanically refuses `--mode oracle` before importing ROS).
Subscribes ONLY to real runtime topics (zero `/ground_truth/*` subscriptions) so
`gt_quarantine_guard` enforces strict `mode:=real` throughout every run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DOGBIRD_DATA = Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))
DEFAULT_OUT_DIR = DEFAULT_DOGBIRD_DATA / "eval/stage5_e2e"
TRAINING_PYTHON = REPO_ROOT / "training/.venv/bin/python"
SCENE_BUILDER = REPO_ROOT / "ros2_ws/src/dog_bird_sim/scripts/build_stage4_mission_scene.py"
MISSION_YAML = REPO_ROOT / "config/missions/stage4_canyon.yaml"
TARGET_XY = (8.2, 0.0)

REFUSAL_GAP_WIDTHS = (0.20, 0.35, 0.45, 0.50, 0.55, 0.80)
REFUSAL_ROUGHNESSES = (0.00, 0.02, 0.04, 0.06)
REFUSAL_DROP = 0.25


def _build_scene(
    out_xml: Path,
    *,
    gap_a_width: float,
    gap_b_width: float,
    drop: float,
    roughness: float,
    seed: int,
) -> Path:
    cmd = [
        str(TRAINING_PYTHON),
        str(SCENE_BUILDER),
        "--out",
        str(out_xml),
        "--gap-a-width",
        f"{gap_a_width:.4f}",
        "--gap-b-width",
        f"{gap_b_width:.4f}",
        "--drop",
        f"{drop:.4f}",
        "--roughness",
        f"{roughness:.4f}",
        "--seed",
        str(seed),
        "--skip-infeasible",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return out_xml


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


def _run_live_episode(
    *,
    scene_xml: Path,
    enable_dog_depth: bool,
    timeout_wall_s: float,
    stop_on_first_decision: bool,
    tag: str,
) -> dict:
    import rclpy
    from rclpy.node import Node
    from dog_bird_interfaces.msg import RouteDecision
    from grid_map_msgs.msg import GridMap
    from rosgraph_msgs.msg import Clock
    from std_msgs.msg import Float32, String

    class _Monitor(Node):
        def __init__(self) -> None:
            super().__init__(f"stage5_e2e_mon_{tag}")
            self.sim_time = 0.0
            self.mission_state = ""
            self.decisions: list[RouteDecision] = []
            self.bird_delays_ms: list[float] = []
            self.quarantine_violations: list[str] = []
            self.coarse_cells = 0

            self.create_subscription(Clock, "/clock", self._on_clock, 10)
            self.create_subscription(String, "/mission/state", self._on_state, 10)
            self.create_subscription(RouteDecision, "/planner/route_decision", self._on_decision, 10)
            self.create_subscription(Float32, "/fusion/bird_delay_ms", self._on_delay, 10)
            self.create_subscription(String, "/quarantine/violations", self._on_qviol, 10)
            self.create_subscription(GridMap, "/bird/coarse_map", self._on_coarse, 10)

        def _on_clock(self, msg: Clock) -> None:
            self.sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9

        def _on_state(self, msg: String) -> None:
            st = msg.data.strip()
            if st:
                self.mission_state = st

        def _on_decision(self, msg: RouteDecision) -> None:
            self.decisions.append(msg)

        def _on_delay(self, msg: Float32) -> None:
            self.bird_delays_ms.append(float(msg.data))

        def _on_qviol(self, msg: String) -> None:
            if msg.data.strip():
                self.quarantine_violations.append(msg.data.strip())

        def _on_coarse(self, msg: GridMap) -> None:
            if "elevation" in msg.layers:
                idx = msg.layers.index("elevation")
                valid = sum(1 for v in msg.data[idx].data if math.isfinite(v))
                if valid > self.coarse_cells:
                    self.coarse_cells = valid

    with tempfile.TemporaryDirectory(prefix=f"stage5_ep_{tag}_") as tmpd:
        summary_path = Path(tmpd) / "eval_summary.json"
        launch_cmd = [
            "ros2",
            "launch",
            "dog_bird_bringup",
            "stage4_mission.launch.py",
            "mode:=real",
            "rviz:=false",
            f"enable_dog_depth:={'true' if enable_dog_depth else 'false'}",
            "record_maps:=false",
            f"scene_xml:={scene_xml}",
            f"mission_yaml:={MISSION_YAML}",
            f"eval_summary_path:={summary_path}",
        ]
        env = os.environ.copy()
        env["DOGBIRD_REPO_ROOT"] = str(REPO_ROOT)
        # Isolate DDS domain slightly? No, default domain 0 works cleanly since runs are strictly sequential.
        proc = subprocess.Popen(
            launch_cmd,
            env=env,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        rclpy.init()
        node = _Monitor()
        t_wall_start = time.monotonic()
        sim_start = 0.0
        terminal_states = {"MISSION_COMPLETE", "MISSION_INFEASIBLE"}
        try:
            while time.monotonic() - t_wall_start < timeout_wall_s:
                rclpy.spin_once(node, timeout_sec=0.1)
                if sim_start == 0.0 and node.sim_time > 0.0:
                    sim_start = node.sim_time
                if stop_on_first_decision and node.decisions:
                    for _ in range(5):
                        rclpy.spin_once(node, timeout_sec=0.05)
                    break
                if node.mission_state in terminal_states:
                    for _ in range(10):
                        rclpy.spin_once(node, timeout_sec=0.05)
                    break
        finally:
            wall_elapsed = max(1e-3, time.monotonic() - t_wall_start)
            sim_elapsed = max(0.0, node.sim_time - sim_start)
            decisions = list(node.decisions)
            mission_state = node.mission_state
            bird_delays = list(node.bird_delays_ms)
            qviols = list(node.quarantine_violations)
            coarse_cells = node.coarse_cells
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            _stop_launch_group(proc)
            # Brief settle so DDS sockets release cleanly before next sequential episode.
            time.sleep(1.0)

        eval_data = {}
        if summary_path.is_file():
            try:
                eval_data = json.loads(summary_path.read_text())
            except Exception:
                eval_data = {}

        final_xyz = eval_data.get("final_dog_xyz", [0.0, 0.0, 0.0])
        target_err = math.hypot(float(final_xyz[0]) - TARGET_XY[0], float(final_xyz[1]) - TARGET_XY[1])
        return {
            "mission_state": mission_state or "TIMEOUT",
            "decisions": decisions,
            "target_err_m": round(target_err, 4),
            "had_failure_contact": bool(eval_data.get("had_failure_contact", True)),
            "quarantine_violations": len(qviols),
            "bird_delay_ms_mean": round(sum(bird_delays) / len(bird_delays), 2) if bird_delays else 0.0,
            "coarse_cells": coarse_cells,
            "rtf": round(sim_elapsed / wall_elapsed, 3),
            "sim_time_s": round(sim_elapsed, 2),
            "wall_time_s": round(wall_elapsed, 2),
            "peak_foot_grf_n": round(float(eval_data.get("peak_foot_grf_n", 0.0)), 2),
            "peak_foot_grf_bw": round(float(eval_data.get("peak_foot_grf_bw", 0.0)), 3),
            "peak_torque_pct": round(float(eval_data.get("peak_torque_pct", 0.0)), 2),
            "peak_vel_pct": round(float(eval_data.get("peak_vel_pct", 0.0)), 2),
            "peak_power_w": round(float(eval_data.get("peak_power_w", 0.0)), 2),
        }


def _wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _summarize_e2e(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    succ = sum(int(r["mission_success"]) for r in rows)
    no_fc = sum(int(r["no_failure_contact"]) for r in rows)
    q_zero = sum(1 for r in rows if int(r["quarantine_violations"]) == 0)
    grfs = sorted(float(r["peak_foot_grf_bw"]) for r in rows)
    pwrs = sorted(float(r["peak_power_w"]) for r in rows)
    errs = [float(r["target_err_m"]) for r in rows if int(r["mission_success"]) == 1]
    rtfs = [float(r["rtf"]) for r in rows]

    def _pct(arr: list[float], q: float) -> float:
        if not arr:
            return 0.0
        pos = (q / 100.0) * (len(arr) - 1)
        lo = int(math.floor(pos))
        hi = min(len(arr) - 1, lo + 1)
        frac = pos - lo
        return round(arr[lo] * (1.0 - frac) + arr[hi] * frac, 3)

    return {
        "n": n,
        "success_count": succ,
        "success_rate": round(succ / n, 4),
        "success_ci95": _wilson_ci(succ, n),
        "no_failure_contact_rate": round(no_fc / n, 4),
        "zero_quarantine_rate": round(q_zero / n, 4),
        "mean_success_target_err_m": round(sum(errs) / len(errs), 4) if errs else 0.0,
        "mean_rtf": round(sum(rtfs) / len(rtfs), 3),
        "grf_bw_median": _pct(grfs, 50),
        "grf_bw_p95": _pct(grfs, 95),
        "grf_bw_max": round(max(grfs), 3),
        "power_w_median": _pct(pwrs, 50),
        "power_w_p95": _pct(pwrs, 95),
        "power_w_max": round(max(pwrs), 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 5 live mode:=real E2E batch & refusal sweep.")
    ap.add_argument("--mode", type=str, default="real", help="Must be 'real'. Oracle mode is rejected.")
    ap.add_argument("--num-edu", type=int, default=20)
    ap.add_argument("--num-go2x", type=int, default=10)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--timeout-wall-s", type=float, default=150.0)
    ap.add_argument("--refusal-timeout-s", type=float, default=70.0)
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--skip-refusal", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)

    if args.mode.strip().lower() != "real":
        print(
            f"ERROR: Stage 5 E2E batch refuses --mode {args.mode!r}. "
            "Milestone 1 evidence MUST run strictly in --mode real (oracle mode is prohibited).",
            file=sys.stderr,
        )
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    e2e_csv = args.out_dir / "e2e_results.csv"
    refusal_csv = args.out_dir / "refusal_curve.csv"

    e2e_rows: list[dict] = []
    if not args.skip_e2e:
        rng = random.Random(args.seed)
        schedule = [("go2_edu", True)] * args.num_edu + [("go2_x", False)] * args.num_go2x
        e2e_fields = [
            "run_id",
            "variant",
            "gap_a_width",
            "gap_b_width",
            "drop",
            "roughness",
            "seed",
            "mission_state",
            "mission_success",
            "refused_gap_a",
            "jumped_gap_b",
            "target_err_m",
            "no_failure_contact",
            "quarantine_violations",
            "bird_delay_ms_mean",
            "coarse_cells",
            "rtf",
            "sim_time_s",
            "wall_time_s",
            "peak_foot_grf_n",
            "peak_foot_grf_bw",
            "peak_torque_pct",
            "peak_vel_pct",
            "peak_power_w",
        ]
        with e2e_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=e2e_fields)
            writer.writeheader()
            with tempfile.TemporaryDirectory(prefix="stage5_e2e_scenes_") as sc_tmp:
                for run_id, (variant, enable_depth) in enumerate(schedule):
                    gap_b = round(rng.uniform(0.35, 0.48), 3)
                    drop = round(rng.uniform(0.15, 0.25), 3)
                    rough = round(rng.uniform(0.00, 0.02), 3)
                    ep_seed = args.seed + run_id
                    scene_xml = _build_scene(
                        Path(sc_tmp) / f"e2e_{run_id:02d}_{variant}.xml",
                        gap_a_width=0.80,
                        gap_b_width=gap_b,
                        drop=drop,
                        roughness=rough,
                        seed=ep_seed,
                    )
                    res = _run_live_episode(
                        scene_xml=scene_xml,
                        enable_dog_depth=enable_depth,
                        timeout_wall_s=args.timeout_wall_s,
                        stop_on_first_decision=False,
                        tag=f"r{run_id:02d}",
                    )
                    refused_a = any(d.decision == 1 and d.route_id == "route_A" for d in res["decisions"])
                    jumped_b = any(d.decision == 0 and d.route_id == "route_B" for d in res["decisions"])
                    no_fc = not res["had_failure_contact"]
                    success = (
                        res["mission_state"] == "MISSION_COMPLETE"
                        and no_fc
                        and res["target_err_m"] <= 1.0
                        and res["quarantine_violations"] == 0
                    )
                    row = {
                        "run_id": run_id,
                        "variant": variant,
                        "gap_a_width": 0.80,
                        "gap_b_width": gap_b,
                        "drop": drop,
                        "roughness": rough,
                        "seed": ep_seed,
                        "mission_state": res["mission_state"],
                        "mission_success": int(success),
                        "refused_gap_a": int(refused_a),
                        "jumped_gap_b": int(jumped_b),
                        "target_err_m": res["target_err_m"],
                        "no_failure_contact": int(no_fc),
                        "quarantine_violations": res["quarantine_violations"],
                        "bird_delay_ms_mean": res["bird_delay_ms_mean"],
                        "coarse_cells": res["coarse_cells"],
                        "rtf": res["rtf"],
                        "sim_time_s": res["sim_time_s"],
                        "wall_time_s": res["wall_time_s"],
                        "peak_foot_grf_n": res["peak_foot_grf_n"],
                        "peak_foot_grf_bw": res["peak_foot_grf_bw"],
                        "peak_torque_pct": res["peak_torque_pct"],
                        "peak_vel_pct": res["peak_vel_pct"],
                        "peak_power_w": res["peak_power_w"],
                    }
                    e2e_rows.append(row)
                    writer.writerow(row)
                    f.flush()
                    print(
                        f"[E2E {run_id+1:02d}/{len(schedule)} {variant}] gap_b={gap_b:.2f} d={drop:.2f} r={rough:.2f} -> "
                        f"{res['mission_state']} ok={int(success)} err={res['target_err_m']:.3f}m "
                        f"no_fc={int(no_fc)} GRF={res['peak_foot_grf_bw']:.2f}BW P={res['peak_power_w']:.0f}W "
                        f"RTF={res['rtf']:.2f}x",
                        flush=True,
                    )
    elif e2e_csv.is_file():
        with e2e_csv.open("r", newline="") as f:
            e2e_rows = list(csv.DictReader(f))

    refusal_rows: list[dict] = []
    if not args.skip_refusal:
        ref_fields = [
            "cell_id",
            "gap_width",
            "drop",
            "roughness",
            "decision",
            "accepted",
            "measured_width_m",
            "measured_drop_m",
            "foothold_score",
            "reason",
            "quarantine_violations",
            "wall_time_s",
        ]
        label_map = {0: "JUMP", 1: "REFUSE", 2: "INFEASIBLE"}
        with refusal_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ref_fields)
            writer.writeheader()
            with tempfile.TemporaryDirectory(prefix="stage5_refusal_scenes_") as sc_tmp:
                cell_id = 0
                for rough in REFUSAL_ROUGHNESSES:
                    for gw in REFUSAL_GAP_WIDTHS:
                        scene_xml = _build_scene(
                            Path(sc_tmp) / f"ref_{cell_id:02d}_w{gw:.2f}_r{rough:.2f}.xml",
                            gap_a_width=gw,
                            gap_b_width=0.80,
                            drop=REFUSAL_DROP,
                            roughness=rough,
                            seed=500 + cell_id,
                        )
                        res = _run_live_episode(
                            scene_xml=scene_xml,
                            enable_dog_depth=True,
                            timeout_wall_s=args.refusal_timeout_s,
                            stop_on_first_decision=True,
                            tag=f"ref{cell_id:02d}",
                        )
                        if res["decisions"]:
                            d0 = res["decisions"][0]
                            dec_str = label_map.get(d0.decision, str(d0.decision))
                            acc = int(d0.decision == 0)
                            mw = round(float(d0.measured_width_m), 4)
                            md = round(float(d0.measured_drop_m), 4)
                            fh = round(float(d0.foothold_score), 4)
                            rsn = str(d0.reason)
                        else:
                            dec_str = "TIMEOUT"
                            acc = 0
                            mw, md, fh, rsn = 0.0, 0.0, 0.0, "no_decision"
                        row = {
                            "cell_id": cell_id,
                            "gap_width": gw,
                            "drop": REFUSAL_DROP,
                            "roughness": rough,
                            "decision": dec_str,
                            "accepted": acc,
                            "measured_width_m": mw,
                            "measured_drop_m": md,
                            "foothold_score": fh,
                            "reason": rsn,
                            "quarantine_violations": res["quarantine_violations"],
                            "wall_time_s": res["wall_time_s"],
                        }
                        refusal_rows.append(row)
                        writer.writerow(row)
                        f.flush()
                        print(
                            f"[REFUSAL {cell_id+1:02d}/24] w={gw:.2f} d={REFUSAL_DROP:.2f} r={rough:.2f} -> "
                            f"{dec_str} (meas w={mw:.2f}, d={md:.2f}, fh={fh:.2f}, {rsn})",
                            flush=True,
                        )
                        cell_id += 1
    elif refusal_csv.is_file():
        with refusal_csv.open("r", newline="") as f:
            refusal_rows = list(csv.DictReader(f))

    summary = {
        "mode": "real",
        "e2e_combined": _summarize_e2e(e2e_rows),
        "e2e_go2_edu": _summarize_e2e([r for r in e2e_rows if r["variant"] == "go2_edu"]),
        "e2e_go2_x": _summarize_e2e([r for r in e2e_rows if r["variant"] == "go2_x"]),
        "refusal_sweep": {
            "drop_m": REFUSAL_DROP,
            "num_cells": len(refusal_rows),
            "accepted_count": sum(int(r["accepted"]) for r in refusal_rows),
            "refused_count": sum(1 for r in refusal_rows if int(r["accepted"]) == 0),
        },
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[stage5_e2e] Summary written to {summary_path}:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
