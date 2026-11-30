"""Head-to-head multi-scenario walking comparison: DogBird-GO2-Walk vs parkour_mjlab PIE.

Runs the exact same 6 navigation/repositioning tests in each policy's native CPU MuJoCo env:
  1. straight_1.5m   : walk to (1.5, 0.0, yaw=0.0) and hold 2 s
  2. offset_align    : walk to (1.5, 0.35, yaw=0.25) and hold 2 s
  3. turn_in_place   : turn in place to (0.0, 0.0, yaw=pi/2) and hold 2 s
  4. sidestep_0.5m   : reposition laterally to (0.0, 0.50, yaw=0.0) and hold 2 s
  5. backup_0.5m     : back away from a refused edge to (-0.50, 0.0, yaw=0.0) and hold 2 s
  6. detour_L_route  : multi-waypoint (1.5, 0.0) -> (1.5, 1.0, yaw=pi/2) and hold 2 s

Pass criteria per scenario:
  - final pos error <= 0.10 m
  - final yaw error <= 0.15 rad (~8.6 deg)
  - 2 s hold-still mean speed < 0.05 m/s
  - stayed upright throughout (body z . world z > 0.8)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

SCENARIOS = [
    {"name": "1_straight_1.5m", "waypoints": [(1.5, 0.0, 0.0)], "timeout_s": 10.0},
    {"name": "2_offset_align", "waypoints": [(1.5, 0.35, 0.25)], "timeout_s": 12.0},
    {"name": "3_turn_in_place_90d", "waypoints": [(0.0, 0.0, math.pi / 2)], "timeout_s": 10.0},
    {"name": "4_sidestep_0.5m", "waypoints": [(0.0, 0.50, 0.0)], "timeout_s": 10.0},
    {"name": "5_backup_0.5m", "waypoints": [(-0.50, 0.0, 0.0)], "timeout_s": 10.0},
    {"name": "6_detour_L_route", "waypoints": [(1.5, 0.0, 0.0), (1.5, 1.0, math.pi / 2)], "timeout_s": 18.0},
]


def _wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_from_xmat(mat: np.ndarray) -> float:
    return float(math.atan2(mat[1, 0], mat[0, 0]))


def _run_suite_walk(onnx_path: Path) -> list[dict]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval.walk_eval import CpuWalkRunner

    runner = CpuWalkRunner(onnx_path)
    out = []
    for sc in SCENARIOS:
        runner.reset((sc["waypoints"][-1][0], sc["waypoints"][-1][1]))
        wp_idx = 0
        arrived = False
        arrive_time = None
        hold_speeds: list[float] = []
        step_ms: list[float] = []
        fell = False
        max_steps = int((sc["timeout_s"] + 2.5) / runner.step_dt)

        for _ in range(max_steps):
            x, y = float(runner.data.qpos[0]), float(runner.data.qpos[1])
            R = runner.data.xmat[runner._base_id].reshape(3, 3)
            if float(R[2, 2]) < 0.8:
                fell = True
                break
            yaw = _yaw_from_xmat(R)
            gx, gy, gyaw = sc["waypoints"][wp_idx]
            dx_w, dy_w = gx - x, gy - y
            dist = math.hypot(dx_w, dy_w)
            yaw_err = _wrap_to_pi(gyaw - yaw)

            if not arrived:
                is_last = wp_idx == len(sc["waypoints"]) - 1
                if (is_last and dist <= 0.05 and abs(yaw_err) <= 0.08) or (not is_last and dist <= 0.15):
                    if not is_last:
                        wp_idx += 1
                    else:
                        arrived = True
                        arrive_time = float(runner.data.time)
                c, s = math.cos(yaw), math.sin(yaw)
                dx_b = c * dx_w + s * dy_w
                dy_b = -s * dx_w + c * dy_w
                if arrived:
                    cmd = (0.0, 0.0, 0.0)
                else:
                    vx = float(np.clip(1.2 * dx_b, -0.5, 0.8))
                    vy = float(np.clip(1.2 * dy_b, -0.4, 0.4))
                    wz = float(np.clip(1.5 * yaw_err, -0.8, 0.8))
                    cmd = (vx, vy, wz)
            else:
                cmd = (0.0, 0.0, 0.0)
                hold_speeds.append(math.hypot(float(runner.data.qvel[0]), float(runner.data.qvel[1])))
                if float(runner.data.time) - arrive_time >= 2.0:
                    break

            t0 = time.perf_counter()
            runner.step(cmd)
            step_ms.append((time.perf_counter() - t0) * 1000.0)

        gx, gy, gyaw = sc["waypoints"][-1]
        x, y = float(runner.data.qpos[0]), float(runner.data.qpos[1])
        yaw = _yaw_from_xmat(runner.data.xmat[runner._base_id].reshape(3, 3))
        pos_err = math.hypot(gx - x, gy - y)
        yaw_err = abs(_wrap_to_pi(gyaw - yaw))
        mean_hold = float(np.mean(hold_speeds)) if hold_speeds else float("nan")
        passed = (not fell) and arrived and (pos_err <= 0.10) and (yaw_err <= 0.15) and (mean_hold < 0.05)
        out.append(
            {
                "scenario": sc["name"],
                "passed": passed,
                "fell": fell,
                "time_s": round(arrive_time, 2) if arrive_time is not None else None,
                "pos_err_m": round(pos_err, 4),
                "yaw_err_deg": round(math.degrees(yaw_err), 1),
                "hold_speed_mps": round(mean_hold, 4) if not math.isnan(mean_hold) else None,
                "step_p50_ms": round(float(np.percentile(step_ms, 50)), 2) if step_ms else None,
            }
        )
    return out


def _run_suite_pie() -> list[dict]:
    os.environ.setdefault("MUJOCO_GL", "egl")
    pie_root = Path(__file__).resolve().parents[1] / "third_party" / "parkour_mjlab"
    sys.path.insert(0, str(pie_root / "deploy" / "pie" / "sim2sim"))
    sys.path.insert(0, str(pie_root))
    import go2_pie_sim2sim as g  # noqa: E402
    import mujoco  # noqa: E402

    model, bindings = g.build_model("flat")
    onnx_path, _ = g.resolve_onnx_path(pie_root / "logs" / "rsl_rl" / "go2_pie" / "policy.onnx")
    policy = g.PieOnnxPolicy(onnx_path)
    camera = g.DepthCamera(model, bindings.camera_id)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    step_dt = g.PHYSICS_DT * g.PHYSICS_STEPS_PER_CONTROL

    out = []
    for sc in SCENARIOS:
        data = g.initialize_data(model, bindings, spawn_x=0.0)
        mujoco.mj_forward(model, data)
        policy.reset()
        cmd = g.VelocityCommand(0.0, 0.0)
        runtime = g.Sim2SimRuntime(model, bindings, data, policy, camera, cmd)

        wp_idx = 0
        arrived = False
        arrive_time = None
        hold_speeds: list[float] = []
        step_ms: list[float] = []
        fell = False
        max_steps = int((sc["timeout_s"] + 2.5) / step_dt)

        for _ in range(max_steps):
            x = float(data.qpos[bindings.root_qpos_adr + 0])
            y = float(data.qpos[bindings.root_qpos_adr + 1])
            R = data.xmat[base_id].reshape(3, 3)
            if float(R[2, 2]) < 0.8:
                fell = True
                break
            yaw = _yaw_from_xmat(R)
            gx, gy, gyaw = sc["waypoints"][wp_idx]
            dx_w, dy_w = gx - x, gy - y
            dist = math.hypot(dx_w, dy_w)
            heading_err = _wrap_to_pi(math.atan2(dy_w, dx_w) - yaw)
            yaw_err = _wrap_to_pi(gyaw - yaw)

            if not arrived:
                is_last = wp_idx == len(sc["waypoints"]) - 1
                if (is_last and dist <= 0.08 and abs(yaw_err) <= 0.12) or (not is_last and dist <= 0.15):
                    if not is_last:
                        wp_idx += 1
                    else:
                        arrived = True
                        arrive_time = float(data.time)
                if arrived:
                    cmd.lin_vel_x = 0.0
                    cmd.ang_vel_z = 0.0
                else:
                    # PIE VelocityCommand only supports forward lin_vel_x >= 0 and ang_vel_z (no vy, no reverse).
                    if dist > 0.10:
                        cmd.lin_vel_x = float(np.clip(0.8 * dist * max(0.0, math.cos(heading_err)), 0.0, 0.8))
                        cmd.ang_vel_z = float(np.clip(1.5 * heading_err, -0.8, 0.8))
                    else:
                        cmd.lin_vel_x = 0.0
                        cmd.ang_vel_z = float(np.clip(1.5 * yaw_err, -0.8, 0.8))
            else:
                cmd.lin_vel_x = 0.0
                cmd.ang_vel_z = 0.0
                hold_speeds.append(
                    math.hypot(
                        float(data.qvel[bindings.root_dof_adr + 0]),
                        float(data.qvel[bindings.root_dof_adr + 1]),
                    )
                )
                if float(data.time) - arrive_time >= 2.0:
                    break

            t0 = time.perf_counter()
            runtime.step()
            step_ms.append((time.perf_counter() - t0) * 1000.0)

        gx, gy, gyaw = sc["waypoints"][-1]
        x = float(data.qpos[bindings.root_qpos_adr + 0])
        y = float(data.qpos[bindings.root_qpos_adr + 1])
        yaw = _yaw_from_xmat(data.xmat[base_id].reshape(3, 3))
        pos_err = math.hypot(gx - x, gy - y)
        yaw_err = abs(_wrap_to_pi(gyaw - yaw))
        mean_hold = float(np.mean(hold_speeds)) if hold_speeds else float("nan")
        passed = (not fell) and arrived and (pos_err <= 0.10) and (yaw_err <= 0.15) and (mean_hold < 0.05)
        out.append(
            {
                "scenario": sc["name"],
                "passed": passed,
                "fell": fell,
                "time_s": round(arrive_time, 2) if arrive_time is not None else None,
                "pos_err_m": round(pos_err, 4),
                "yaw_err_deg": round(math.degrees(yaw_err), 1),
                "hold_speed_mps": round(mean_hold, 4) if not math.isnan(mean_hold) else None,
                "step_p50_ms": round(float(np.percentile(step_ms, 50)), 2) if step_ms else None,
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["walk", "pie"], required=True)
    ap.add_argument("--onnx", type=Path, default=None)
    args = ap.parse_args()
    res = _run_suite_walk(args.onnx) if args.mode == "walk" else _run_suite_pie()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
