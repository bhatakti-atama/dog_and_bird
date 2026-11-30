"""Off-the-shelf walking gate (Plan 3, Task 1): test parkour_mjlab Go2 PIE as a walker.

Runs ONLY in parkour_mjlab's own environment (mjlab 1.2.0 / MuJoCo 3.5.0):

    MUJOCO_GL=egl third_party/parkour_mjlab/.venv/bin/python offshelf/pie_walk_test.py

Pass criteria (from docs/specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md & Plan 3):
  1. Walks 1.5 m to a commanded take-off pose within <= 0.10 m on >= 9/10 trials.
  2. Stands stably for 2.0 s at zero velocity command (mean speed < 0.05 m/s).
  3. Per-step EGL depth render + inference fits 50 Hz (20 ms) with headroom, AND integration
     is cheaper than training our own proprioceptive flat walker (~15 min on RTX 3080).
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

PIE_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "parkour_mjlab"
PIE_SIM2SIM = PIE_ROOT / "deploy" / "pie" / "sim2sim"
PIE_ONNX = PIE_ROOT / "logs" / "rsl_rl" / "go2_pie" / "policy.onnx"


def _wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def main() -> int:
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(PIE_SIM2SIM))
    sys.path.insert(0, str(PIE_ROOT))
    import go2_pie_sim2sim as g  # noqa: E402
    import mujoco  # noqa: E402

    model, bindings = g.build_model("flat")
    onnx_path, _ = g.resolve_onnx_path(PIE_ONNX)
    policy = g.PieOnnxPolicy(onnx_path)
    camera = g.DepthCamera(model, bindings.camera_id)

    rng = np.random.default_rng(42)
    out_dir = Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data"))) / "offshelf"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "pie_walk_results.csv"

    rows: list[dict] = []
    step_times_ms: list[float] = []
    n_trials = 10

    for trial in range(n_trials):
        goal_x = 1.5
        goal_y = float(rng.uniform(-0.25, 0.25))
        goal_yaw = float(rng.uniform(-0.15, 0.15))

        data = g.initialize_data(model, bindings, spawn_x=0.0)
        mujoco.mj_forward(model, data)
        policy.reset()
        cmd = g.VelocityCommand(0.0, 0.0)
        runtime = g.Sim2SimRuntime(model, bindings, data, policy, camera, cmd)

        arrived = False
        arrive_time = None
        hold_speeds: list[float] = []

        # Up to 10 s to reach target + 2 s hold.
        for _ in range(600):
            x = float(data.qpos[bindings.root_qpos_adr + 0])
            y = float(data.qpos[bindings.root_qpos_adr + 1])
            yaw = _yaw_from_quat(data.qpos[bindings.root_qpos_adr + 3 : bindings.root_qpos_adr + 7])

            dx = goal_x - x
            dy = goal_y - y
            dist = math.hypot(dx, dy)
            heading_err = _wrap_to_pi(math.atan2(dy, dx) - yaw)
            yaw_err = _wrap_to_pi(goal_yaw - yaw)

            if not arrived:
                if dist <= 0.08 and abs(yaw_err) <= 0.15:
                    arrived = True
                    arrive_time = float(data.time)
                    cmd.lin_vel_x = 0.0
                    cmd.ang_vel_z = 0.0
                else:
                    # PIE VelocityCommand has only forward lin_vel_x >= 0 and ang_vel_z (no lateral vy).
                    if dist > 0.12:
                        cmd.lin_vel_x = float(np.clip(0.8 * dist * max(0.0, math.cos(heading_err)), 0.0, 0.8))
                        cmd.ang_vel_z = float(np.clip(1.5 * heading_err, -0.8, 0.8))
                    else:
                        cmd.lin_vel_x = 0.0
                        cmd.ang_vel_z = float(np.clip(1.5 * yaw_err, -0.6, 0.6))
            else:
                cmd.lin_vel_x = 0.0
                cmd.ang_vel_z = 0.0
                vx = float(data.qvel[bindings.root_dof_adr + 0])
                vy = float(data.qvel[bindings.root_dof_adr + 1])
                hold_speeds.append(math.hypot(vx, vy))
                if float(data.time) - arrive_time >= 2.0:
                    break

            t0 = time.perf_counter()
            runtime.step()
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)

        x = float(data.qpos[bindings.root_qpos_adr + 0])
        y = float(data.qpos[bindings.root_qpos_adr + 1])
        yaw = _yaw_from_quat(data.qpos[bindings.root_qpos_adr + 3 : bindings.root_qpos_adr + 7])
        final_pos_err = math.hypot(goal_x - x, goal_y - y)
        final_yaw_err = abs(_wrap_to_pi(goal_yaw - yaw))
        mean_hold_speed = float(np.mean(hold_speeds)) if hold_speeds else float("nan")
        passed = (final_pos_err <= 0.10) and (not math.isnan(mean_hold_speed) and mean_hold_speed < 0.05)

        rows.append(
            {
                "trial": trial,
                "goal_x": f"{goal_x:.3f}",
                "goal_y": f"{goal_y:.3f}",
                "goal_yaw": f"{goal_yaw:.3f}",
                "arrived": int(arrived),
                "final_pos_err_m": f"{final_pos_err:.4f}",
                "final_yaw_err_rad": f"{final_yaw_err:.4f}",
                "mean_hold_speed_mps": f"{mean_hold_speed:.4f}",
                "passed": int(passed),
            }
        )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n_pass = sum(r["passed"] for r in rows)
    mean_err = float(np.mean([float(r["final_pos_err_m"]) for r in rows]))
    valid_hold = [float(r["mean_hold_speed_mps"]) for r in rows if r["mean_hold_speed_mps"] != "nan"]
    mean_hold = float(np.mean(valid_hold)) if valid_hold else float("nan")
    p50_ms = float(np.percentile(step_times_ms, 50))
    p95_ms = float(np.percentile(step_times_ms, 95))

    print(f"PIE walk test complete ({n_trials} trials) -> {csv_path}")
    print(f"  Passed (<=0.10 m & hold <0.05 m/s): {n_pass}/{n_trials}")
    print(f"  Mean final pos error: {mean_err:.3f} m")
    print(f"  Mean hold-still speed: {mean_hold:.3f} m/s")
    print(f"  Control step wall time: p50={p50_ms:.2f} ms, p95={p95_ms:.2f} ms (budget 20.0 ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
