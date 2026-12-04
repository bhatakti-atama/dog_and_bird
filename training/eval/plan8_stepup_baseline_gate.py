"""Plan 8 Task 1: Baseline gate for rough_v4 & walk_rough_v2 on step-up ledges and all-rough plateaus."""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import os
from pathlib import Path

import mujoco
import numpy as np

from dogbird_training.jump_rules import (
    STABLE_TIME_S,
    STILL_SPEED_MAX,
    TARGET_TOLERANCE_M,
    UPRIGHT_MIN,
    format_reasons,
)
from dogbird_training.map_synthesis import load_map_synthesis_cfg, make_cpu_map_noise_fn
from dogbird_training.scene_export import export_step_up_scene
from dogbird_training.sim2sim import CpuJumpRunner, dc_motor_torque
from dogbird_training.robot import go2_entity_cfg
from dogbird_training.tasks.walk import walk_env_cfg

TAKEOFF_LENGTH = 3.0
TERRAIN_SIZE_Y = 4.0
ORIGIN = (TAKEOFF_LENGTH - 0.5, TERRAIN_SIZE_Y / 2.0, 0.0)
EPISODE_STEPS = 300
MOVED_BEFORE_GO_MAX = 0.10


def _eval_stepup_cell(args: tuple[str, str, float, float, float, int, int]) -> dict:
    scene_path, onnx_path, rise, rough, takeoff_rough, trials, seed = args
    far_edge_x = TAKEOFF_LENGTH
    far_edge_y = TERRAIN_SIZE_Y / 2.0

    rng = np.random.default_rng(seed)
    noise_fn = make_cpu_map_noise_fn(
        load_map_synthesis_cfg(),
        near_edge_x=TAKEOFF_LENGTH,
        far_edge_x=far_edge_x,
        seed=seed,
    )
    runner = CpuJumpRunner(scene_path, onnx_path, map_noise_fn=noise_fn)

    successes = 0
    reasons: dict[str, int] = {}
    grf_bws: list[float] = []
    powers: list[float] = []

    for _ in range(trials):
        # Stand 0.35..0.45 m before the vertical riser face (origin is at x = 2.50, riser at 3.00).
        dx = float(rng.uniform(0.05, 0.15))
        dy = float(rng.uniform(-0.10, 0.10))
        yaw = float(rng.uniform(-0.087, 0.087))
        hold_time = float(rng.uniform(0.2, 1.0))
        target_x = far_edge_x + float(rng.uniform(0.35, 0.50))
        target_y = far_edge_y + float(rng.uniform(-0.10, 0.10))
        target_yaw = float(rng.uniform(-0.1, 0.1))
        runner.reset(
            base_xy_offset=(dx, dy),
            yaw=yaw,
            hold_time=hold_time,
            target_world=(target_x, target_y, rise),
            target_yaw=target_yaw,
            origin=ORIGIN,
        )

        landed = False
        stable_since = 0.0
        succeeded = False
        failed_reason: str | None = None

        for _step in range(EPISODE_STEPS):
            runner.step()
            t = runner.step_count * runner.step_dt
            pos = runner.data.qpos[:3]
            vel = runner.data.qvel[:3]
            speed = float(np.linalg.norm(vel))
            is_upright = runner.upright() >= UPRIGHT_MIN
            feet_down = bool(runner.feet_in_contact().all())
            foot_pos = runner.foot_positions()
            past_edge = bool((foot_pos[:, 0] > far_edge_x).all() and (foot_pos[:, 2] > rise - 0.08).all())
            go = t >= hold_time

            if runner.had_failure_contact:
                failed_reason = "body_contact"
                break
            if not go and float(np.linalg.norm(pos[:2] - runner.spawn_pos[:2])) > MOVED_BEFORE_GO_MAX:
                failed_reason = "moved_before_go"
                break
            if pos[2] < -0.5:
                failed_reason = "fell"
                break

            if not landed and feet_down and go and past_edge:
                landed = True
                stable_since = t

            if landed and not succeeded:
                over_landing = pos[0] > far_edge_x and pos[2] > rise + 0.10
                if not is_upright or not over_landing:
                    failed_reason = "unstable_after_landing"
                    break
                still = is_upright and over_landing and feet_down and (speed < STILL_SPEED_MAX)
                if not still:
                    stable_since = t
                elif t - stable_since >= STABLE_TIME_S:
                    dist = float(np.linalg.norm(pos[:2] - np.array([target_x, target_y])))
                    if dist <= TARGET_TOLERANCE_M:
                        succeeded = True
                    else:
                        failed_reason = "missed_target"
                        break

        grf_bws.append(runner.safety_telemetry.peak_foot_grf_bw)
        powers.append(runner.safety_telemetry.peak_power_w)
        if succeeded:
            outcome = "success"
            successes += 1
        elif failed_reason is not None:
            outcome = failed_reason
        else:
            outcome = "timeout"
        reasons[outcome] = reasons.get(outcome, 0) + 1

    return {
        "rise": rise,
        "roughness": rough,
        "takeoff_roughness": takeoff_rough,
        "trials": trials,
        "successes": successes,
        "success_rate": successes / trials,
        "med_grf_bw": float(np.median(grf_bws)) if grf_bws else 0.0,
        "max_power_w": float(np.max(powers)) if powers else 0.0,
        "reasons": format_reasons(reasons),
    }


def eval_walk_on_rough_plateau(onnx_path: Path, roughness: float = 0.02, trials: int = 10) -> dict:
    """10-trial waypoint-and-hold gate for walk_rough_v2 on a 20 cm box rough plateau (+/- roughness)."""
    import onnxruntime as ort
    from mjlab.entity.entity import Entity

    env_cfg = walk_env_cfg(play=True)
    decimation = env_cfg.decimation
    step_dt = env_cfg.sim.mujoco.timestep * decimation
    action_scale = float(env_cfg.actions["joint_pos"].scale)

    entity = Entity(go2_entity_cfg())
    spec = entity.spec
    spec.meshdir = os.path.join(spec.modelfiledir, spec.meshdir)
    tb = spec.worldbody.add_body(name="terrain")
    rng_t = np.random.default_rng(123)
    cell = 0.20
    eps = 1e-6
    for ix in range(-5, 20):
        for iy in range(-6, 7):
            x0, x1 = ix * cell, (ix + 1) * cell
            y0, y1 = iy * cell, (iy + 1) * cell
            z_top = float(rng_t.uniform(-roughness, roughness))
            tb.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[(x1 - x0) / 2 + eps, (y1 - y0) / 2 + eps, (z_top + 1.0) / 2],
                pos=[(x0 + x1) / 2, (y0 + y1) / 2, (z_top - 1.0) / 2],
                rgba=[0.5, 0.46, 0.42, 1.0],
                group=0,
            )
    model = spec.compile()
    env_cfg.sim.mujoco.apply(model)
    data = mujoco.MjData(model)

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    imu_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
    imu_adr = int(model.sensor_adr[imu_sid])
    jnt_names, jnt_qpos, jnt_dof = [], [], []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            jnt_names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j))
            jnt_qpos.append(int(model.jnt_qposadr[j]))
            jnt_dof.append(int(model.jnt_dofadr[j]))
    jnt_qpos_arr = np.array(jnt_qpos, dtype=np.int32)
    jnt_dof_arr = np.array(jnt_dof, dtype=np.int32)

    robot_cfg = go2_entity_cfg()
    import re as _re

    def _match_map(mapping, name):
        for pat, val in mapping.items():
            if _re.fullmatch(pat, name):
                return float(val)
        raise KeyError(name)

    default_q = np.array([_match_map(robot_cfg.init_state.joint_pos, n) for n in jnt_names], dtype=np.float64)
    kp, kd, eff, vel_lim, sat, act_jnt = [], [], [], [], [], []
    for i in range(model.nu):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[i, 0]))
        act_jnt.append(jnt_names.index(jname))
        for acfg in robot_cfg.articulation.actuators:
            if any(_re.fullmatch(p, jname) for p in acfg.target_names_expr):
                kp.append(float(acfg.stiffness))
                kd.append(float(acfg.damping))
                eff.append(float(acfg.effort_limit))
                vel_lim.append(float(acfg.velocity_limit))
                sat.append(float(acfg.saturation_effort))
                break
    kp = np.array(kp)
    kd = np.array(kd)
    eff = np.array(eff)
    vel_lim = np.array(vel_lim)
    sat = np.array(sat)
    act_jnt = np.array(act_jnt, dtype=np.int32)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    rng = np.random.default_rng(0)
    passed = 0
    pos_errs, hold_speeds = [], []
    for _ in range(trials):
        gy = float(rng.uniform(-0.25, 0.25))
        gyaw = float(rng.uniform(-0.15, 0.15))
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = [0.0, 0.0, 0.34]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[jnt_qpos_arr] = default_q
        mujoco.mj_forward(model, data)
        last_act = np.zeros(12, dtype=np.float64)
        phase = 0.0
        hold_v = []
        holding = False
        hold_steps = 0

        for _step in range(int(12.0 / step_dt)):
            pos = data.qpos[:3]
            R = data.xmat[base_id].reshape(3, 3)
            yaw = math.atan2(R[1, 0], R[0, 0])
            dx, dy = 1.5 - pos[0], gy - pos[1]
            dist = math.hypot(dx, dy)
            yaw_err = (gyaw - yaw + math.pi) % (2.0 * math.pi) - math.pi

            if dist < 0.08 and abs(yaw_err) < 0.12:
                holding = True
            if holding:
                vx_cmd, vy_cmd, wz_cmd = 0.0, 0.0, 0.0
                hold_v.append(float(np.linalg.norm(data.qvel[:2])))
                hold_steps += 1
                if hold_steps >= int(2.0 / step_dt):
                    break
            else:
                c, s = math.cos(yaw), math.sin(yaw)
                bx = c * dx + s * dy
                by = -s * dx + c * dy
                vx_cmd = float(np.clip(1.2 * bx, -0.5, 0.8))
                vy_cmd = float(np.clip(1.2 * by, -0.4, 0.4))
                wz_cmd = float(np.clip(1.5 * yaw_err, -0.8, 0.8))

            ang_vel_b = data.sensordata[imu_adr : imu_adr + 3]
            proj_g = R.T @ np.array([0.0, 0.0, -1.0])
            if math.hypot(vx_cmd, vy_cmd) < 0.05 and abs(wz_cmd) < 0.05:
                phase_vec = np.array([0.0, 0.0], dtype=np.float64)
            else:
                ang = 2.0 * math.pi * ((_step * step_dt) % 0.6) / 0.6
                phase_vec = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
            q_rel = data.qpos[jnt_qpos_arr] - default_q
            qd = data.qvel[jnt_dof_arr]
            obs = np.concatenate(
                [
                    ang_vel_b,
                    proj_g,
                    np.array([vx_cmd, vy_cmd, wz_cmd]),
                    phase_vec,
                    q_rel,
                    qd,
                    last_act,
                ]
            ).astype(np.float32)
            raw_act = sess.run([out_name], {in_name: obs[None, :]})[0][0].astype(np.float64)
            last_act = raw_act.copy()
            q_tgt = (default_q + action_scale * raw_act)[act_jnt]
            for _sub in range(decimation):
                q = data.qpos[jnt_qpos_arr][act_jnt]
                qd_a = data.qvel[jnt_dof_arr][act_jnt]
                data.ctrl[:] = dc_motor_torque(q, qd_a, q_tgt, kp, kd, eff, vel_lim, sat)
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)

        final_err = math.hypot(1.5 - float(data.qpos[0]), gy - float(data.qpos[1]))
        mean_hold = float(np.mean(hold_v)) if hold_v else 9.9
        pos_errs.append(final_err)
        hold_speeds.append(mean_hold)
        if final_err <= 0.10 and mean_hold < 0.05 and len(hold_v) >= int(1.9 / step_dt):
            passed += 1

    return {
        "trials": trials,
        "passed": passed,
        "mean_pos_err_m": float(np.mean(pos_errs)),
        "mean_hold_speed_mps": float(np.mean(hold_speeds)),
    }


def main() -> None:
    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    default_jump = data_dir / "logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx"
    default_walk = data_dir / "logs/rsl_rl/go2_walk_rough/walk_rough_v2/2026-12-01_01-41-49_seg0/policy.onnx"

    p = argparse.ArgumentParser()
    p.add_argument("--jump-onnx", type=Path, default=default_jump)
    p.add_argument("--walk-onnx", type=Path, default=default_walk)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--scenes-dir", type=Path, default=data_dir / "offshelf/plan8_stepup_scenes")
    p.add_argument("--out-csv", type=Path, default=data_dir / "offshelf/plan8_rough_v4_stepup_gate.csv")
    args = p.parse_args()

    rises = (0.15, 0.20, 0.25, 0.30)
    roughs = (0.00, 0.02)
    takeoff_rough = 0.015

    jobs = []
    idx = 0
    for rise in rises:
        for r in roughs:
            scene_xml = args.scenes_dir / f"stepup_r{rise:.2f}_rough{r:.2f}_tr{takeoff_rough:.3f}.xml"
            export_step_up_scene(
                rise=rise,
                roughness=r,
                seed=100 + idx,
                path=scene_xml,
                gap_width=0.0,
                takeoff_roughness=takeoff_rough,
            )
            jobs.append((str(scene_xml), str(args.jump_onnx), rise, r, takeoff_rough, args.trials, 1000 + idx))
            idx += 1

    print(f"Running rough_v4 step-up gate: {len(jobs)} cells x {args.trials} trials...")
    with mp.Pool(processes=args.workers) as pool:
        rows = pool.map(_eval_stepup_cell, jobs)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== rough_v4 Step-Up Gate (strict 0-N, calibrated map noise, takeoff_rough=0.015 m) ===")
    for row in rows:
        print(
            f"rise={row['rise']:.2f}m rough={row['roughness']:.2f}m: "
            f"{row['successes']}/{row['trials']} ({100*row['success_rate']:.1f}%) "
            f"med_grf={row['med_grf_bw']:.2f}BW max_p={row['max_power_w']:.0f}W | {row['reasons']}"
        )

    print("\nRunning walk_rough_v2 all-rough plateau gate (+/-0.02 m, 10 trials)...")
    w_res = eval_walk_on_rough_plateau(args.walk_onnx, roughness=0.02, trials=10)
    print(
        f"walk_rough_v2 rough plateau: {w_res['passed']}/{w_res['trials']} "
        f"(mean_pos_err={w_res['mean_pos_err_m']:.3f} m, mean_hold_speed={w_res['mean_hold_speed_mps']:.4f} m/s)"
    )


if __name__ == "__main__":
    main()
