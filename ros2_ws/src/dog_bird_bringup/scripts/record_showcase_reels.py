#!/usr/bin/env python3
"""Record a clean mode:=real mission trajectory and render 8 synchronized 720p@30fps labeled showcase reels.

Stage A (this script, ROS 2 Python 3.12):
  - Launches `stage4_mission.launch.py` strictly in `mode:=real` (`0` `/ground_truth/*` subscriptions).
  - Records lightweight 50 Hz real-topic trajectory (`/dog/odom`, `/bird/odom`, `/dog/joint_states`),
    mission state, `RouteDecision`, and `/bird/coarse_map` + `/fused_map` snapshots (zero heavy rendering
    during live physics so RTF stays ~1.0x).
Stage B (`training/scripts/render_showcase_reels.py`, MuJoCo EGL GPU renderer):
  - Replays the recorded real-mode trajectory at exact 30.0 fps and encodes 8 separate 1280x720 MP4s
    with crisp camera labels and live HUD into `$DOGBIRD_DATA/videos/showcase_reels/`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node

from dog_bird_interfaces.msg import RouteDecision
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import String

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DOGBIRD_DATA = Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))
DEFAULT_OUT_DIR = DEFAULT_DOGBIRD_DATA / "videos/showcase_reels"
TRAINING_PYTHON = REPO_ROOT / "training/.venv/bin/python"
RENDER_SCRIPT = REPO_ROOT / "training/scripts/render_showcase_reels.py"
SCENE_XML = REPO_ROOT / "ros2_ws/src/dog_bird_sim/scenes/stage4_mission_canyon.xml"
TARGET_XY = (8.2, 0.0)


def _grid_map_to_dict(msg: GridMap, layer_name: str) -> dict | None:
    if layer_name not in msg.layers:
        return None
    idx = msg.layers.index(layer_name)
    arr = msg.data[idx]
    cols = int(arr.layout.dim[0].size)
    rows = int(arr.layout.dim[1].size)
    return {
        "cols": cols,
        "rows": rows,
        "resolution": float(msg.info.resolution),
        "cx": float(msg.info.pose.position.x),
        "cy": float(msg.info.pose.position.y),
        "lx": float(msg.info.length_x),
        "ly": float(msg.info.length_y),
        "data": np.asarray(arr.data, dtype=np.float32),
    }


class TrajectoryRecorder(Node):
    def __init__(self) -> None:
        super().__init__("stage5_reel_trajectory_recorder")
        self.sim_time = 0.0
        self.mission_state = "INIT"
        self.last_decision = "Opening aerial survey..."
        self.quarantine_violations: list[str] = []

        self._dog_pose: np.ndarray | None = None  # [x, y, z, qw, qx, qy, qz]
        self._bird_pose: np.ndarray | None = None
        self._joint_names: list[str] = []
        self._joint_pos: np.ndarray | None = None

        self.samples_t: list[float] = []
        self.samples_dog: list[np.ndarray] = []
        self.samples_bird: list[np.ndarray] = []
        self.samples_jpos: list[np.ndarray] = []
        self.samples_state: list[str] = []
        self.samples_decision: list[str] = []

        self.coarse_snaps: list[tuple[float, dict]] = []
        self.fused_snaps: list[tuple[float, dict]] = []
        self._last_sample_t = -1.0
        self._last_coarse_t = -1.0
        self._last_fused_t = -1.0

        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.create_subscription(String, "/mission/state", self._on_state, 10)
        self.create_subscription(RouteDecision, "/planner/route_decision", self._on_decision, 10)
        self.create_subscription(Odometry, "/dog/odom", self._on_dog_odom, 20)
        self.create_subscription(Odometry, "/bird/odom", self._on_bird_odom, 20)
        self.create_subscription(JointState, "/dog/joint_states", self._on_joints, 20)
        self.create_subscription(GridMap, "/bird/coarse_map", self._on_coarse, 5)
        self.create_subscription(GridMap, "/fused_map", self._on_fused, 5)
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

    def _on_dog_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._dog_pose = np.array([p.x, p.y, p.z, q.w, q.x, q.y, q.z], dtype=np.float64)

    def _on_bird_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._bird_pose = np.array([p.x, p.y, p.z, q.w, q.x, q.y, q.z], dtype=np.float64)

    def _on_joints(self, msg: JointState) -> None:
        if not self._joint_names and msg.name:
            self._joint_names = list(msg.name)
        if msg.position:
            self._joint_pos = np.asarray(msg.position, dtype=np.float64)

    def _on_coarse(self, msg: GridMap) -> None:
        if self.sim_time - self._last_coarse_t < 0.4:
            return
        d = _grid_map_to_dict(msg, "elevation")
        if d is not None:
            self._last_coarse_t = self.sim_time
            self.coarse_snaps.append((self.sim_time, d))

    def _on_fused(self, msg: GridMap) -> None:
        if self.sim_time - self._last_fused_t < 0.25:
            return
        d = _grid_map_to_dict(msg, "source")
        if d is not None:
            self._last_fused_t = self.sim_time
            self.fused_snaps.append((self.sim_time, d))

    def _on_qviol(self, msg: String) -> None:
        if msg.data.strip():
            self.quarantine_violations.append(msg.data.strip())

    def maybe_record(self) -> None:
        if self._dog_pose is None or self._bird_pose is None or self._joint_pos is None:
            return
        if self.sim_time <= self._last_sample_t + 1e-4:
            return
        self._last_sample_t = self.sim_time
        self.samples_t.append(self.sim_time)
        self.samples_dog.append(self._dog_pose.copy())
        self.samples_bird.append(self._bird_pose.copy())
        self.samples_jpos.append(self._joint_pos.copy())
        self.samples_state.append(self.mission_state)
        self.samples_decision.append(self.last_decision)


def main() -> int:
    ap = argparse.ArgumentParser(description="Record mode:=real trajectory and render 8 separate 720p@30fps reels.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--timeout-wall-s", type=float, default=150.0)
    ap.add_argument("--skip-record", action="store_true", help="Reuse existing trajectory.npz in --out-dir.")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--launch-file", type=str, default="stage4_mission.launch.py")
    ap.add_argument("--scene", type=Path, default=SCENE_XML)
    ap.add_argument("--target-x", type=float, default=TARGET_XY[0])
    ap.add_argument("--target-y", type=float, default=TARGET_XY[1])
    ap.add_argument("--jump-policy", type=str, default="")
    ap.add_argument("--launch-arg", action="append", default=[], help="Extra key:=val launch arg (repeatable).")
    args = ap.parse_args()
    target_xy = (float(args.target_x), float(args.target_y))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    traj_npz = args.out_dir / "trajectory.npz"
    meta_json = args.out_dir / "trajectory_meta.json"
    summary_path = args.out_dir / "eval_summary.json"
    trace_bin_path = args.out_dir / "render_trace.bin"
    maps_npz = args.out_dir / "maps_history.npz"

    if not args.skip_record:
        env = os.environ.copy()
        env["DOGBIRD_REPO_ROOT"] = str(REPO_ROOT)
        launch_cmd = [
            "ros2",
            "launch",
            "dog_bird_bringup",
            args.launch_file,
            "mode:=real",
            "rviz:=false",
            "enable_dog_depth:=true",
            "record_maps:=false",
            f"eval_summary_path:={summary_path}",
            f"render_trace_path:={trace_bin_path}",
        ]
        if args.jump_policy:
            launch_cmd.append(f"jump_policy:={args.jump_policy}")
        for extra_arg in args.launch_arg:
            launch_cmd.append(extra_arg)
        launch_log_fp = (args.out_dir / "ros_launch.log").open("w", encoding="utf-8")
        proc = subprocess.Popen(
            launch_cmd,
            env=env,
            start_new_session=True,
            stdout=launch_log_fp,
            stderr=subprocess.STDOUT,
        )

        rclpy.init()
        node = TrajectoryRecorder()
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < args.timeout_wall_s:
                rclpy.spin_once(node, timeout_sec=0.015)
                node.maybe_record()
                if node.mission_state == "MISSION_COMPLETE":
                    t_done = time.monotonic()
                    while time.monotonic() - t_done < 1.0:
                        rclpy.spin_once(node, timeout_sec=0.015)
                        node.maybe_record()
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
            mission_state = node.mission_state
            qviols = list(node.quarantine_violations)
            joint_names = list(node._joint_names)
            t_arr = np.asarray(node.samples_t, dtype=np.float64)
            dog_arr = np.asarray(node.samples_dog, dtype=np.float64)
            bird_arr = np.asarray(node.samples_bird, dtype=np.float64)
            jpos_arr = np.asarray(node.samples_jpos, dtype=np.float64)
            states = list(node.samples_state)
            decisions = list(node.samples_decision)
            coarse_snaps = list(node.coarse_snaps)
            fused_snaps = list(node.fused_snaps)
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            launch_log_fp.close()

        eval_data = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        fxyz = eval_data.get("final_dog_xyz", [0.0, 0.0, 0.0])
        terr = math.hypot(float(fxyz[0]) - target_xy[0], float(fxyz[1]) - target_xy[1])
        no_fc = not bool(eval_data.get("had_failure_contact", True))
        print(
            f"[reels] Captured {len(t_arr)} samples ({t_arr[-1] - t_arr[0]:.2f}s sim) | "
            f"state={mission_state} err={terr:.3f}m no_fc={no_fc} "
            f"GRF={eval_data.get('peak_foot_grf_bw', 0.0):.2f}BW "
            f"P={eval_data.get('peak_power_w', 0.0):.0f}W qviols={len(qviols)}",
            flush=True,
        )
        if mission_state != "MISSION_COMPLETE" or not no_fc or terr > 1.0 or qviols:
            print("ERROR: Showcase capture did not achieve clean MISSION_COMPLETE; aborting render.")
            return 1

        np.savez_compressed(traj_npz, t=t_arr, dog=dog_arr, bird=bird_arr, jpos=jpos_arr)
        meta_json.write_text(
            json.dumps(
                {
                    "joint_names": joint_names,
                    "states": states,
                    "decisions": decisions,
                    "mission_state": mission_state,
                    "target_err_m": round(terr, 4),
                    "no_failure_contact": no_fc,
                    "quarantine_violations": len(qviols),
                    "eval_summary": eval_data,
                },
                indent=2,
            )
            + "\n"
        )
        map_arrays: dict[str, np.ndarray] = {
            "coarse_t": np.asarray([s[0] for s in coarse_snaps], dtype=np.float64),
            "fused_t": np.asarray([s[0] for s in fused_snaps], dtype=np.float64),
        }
        map_meta = {"coarse": [], "fused": []}
        for i, (_, d) in enumerate(coarse_snaps):
            map_arrays[f"coarse_{i}"] = d["data"]
            map_meta["coarse"].append({k: v for k, v in d.items() if k != "data"})
        for i, (_, d) in enumerate(fused_snaps):
            map_arrays[f"fused_{i}"] = d["data"]
            map_meta["fused"].append({k: v for k, v in d.items() if k != "data"})
        np.savez_compressed(maps_npz, **map_arrays)
        (args.out_dir / "maps_meta.json").write_text(json.dumps(map_meta) + "\n")

    # Stage B: Render all 8 synchronized 1280x720@30fps MP4s in MuJoCo EGL.
    renv = os.environ.copy()
    renv["MUJOCO_GL"] = "egl"
    subprocess.run(
        [
            str(TRAINING_PYTHON),
            str(RENDER_SCRIPT),
            "--scene",
            str(args.scene),
            "--data-dir",
            str(args.out_dir),
            "--fps",
            str(args.fps),
            "--target-x",
            str(target_xy[0]),
            "--target-y",
            str(target_xy[1]),
        ],
        env=renv,
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
