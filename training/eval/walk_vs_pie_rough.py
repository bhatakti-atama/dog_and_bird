"""Head-to-head rough-terrain walking comparison: DogBird-GO2-Walk (flat-trained) vs parkour_mjlab PIE.

Builds identical deterministic rough-terrain MJCF boxes in both environments:
  1. rubble_4cm : 20 cm cells with uniform +/-2 cm (4 cm peak-to-peak) height noise over x in [0.4, 3.0]
  2. rubble_8cm : 20 cm cells with uniform +/-4 cm (8 cm peak-to-peak) height noise over x in [0.4, 3.0]
  3. step_8cm   : single 8 cm step up at x = 1.0 m (PIE's home turf: depth-camera climbing)

Each scenario commands the robot to walk forward 2.0 m (to x = 2.0, y = 0.0) within 10 s without falling.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np


def _make_boxes(scenario: str) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float]]]:
    """Return list of (name, pos, half_size) boxes matching a flat spawn at x=0 and rough zone x in [0.4, 3.2]."""
    boxes: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = []
    # Flat spawn apron x in [-1.0, 0.4]
    boxes.append(("spawn_pad", (-0.3, 0.0, -0.05), (0.7, 1.5, 0.05)))
    if scenario in ("rubble_4cm", "rubble_8cm"):
        amp = 0.02 if scenario == "rubble_4cm" else 0.04
        rng = np.random.default_rng(123)
        cell = 0.20
        for ix in range(14):  # x from 0.4 to 3.2
            cx = 0.4 + (ix + 0.5) * cell
            for iy in range(10):  # y from -1.0 to +1.0
                cy = -1.0 + (iy + 0.5) * cell
                dz = float(rng.uniform(-amp, amp))
                h = 0.10 + dz
                boxes.append((f"r_{ix}_{iy}", (cx, cy, h / 2.0 - 0.10), (cell / 2.0, cell / 2.0, h / 2.0)))
    elif scenario == "step_8cm":
        boxes.append(("pre_step", (0.7, 0.0, -0.05), (0.3, 1.5, 0.05)))
        boxes.append(("step_up", (2.1, 0.0, 0.04 - 0.05), (1.1, 1.5, 0.09)))
    else:
        raise ValueError(scenario)
    return boxes


def _run_walk(onnx_path: Path) -> list[dict]:
    import mujoco
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dogbird_training.robot import go2_entity_cfg
    from dogbird_training.sim2sim import dc_motor_torque
    from dogbird_training.tasks.walk import walk_env_cfg
    from mjlab.entity.entity import Entity
    import onnxruntime as ort
    import re

    env_cfg = walk_env_cfg(play=True)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    action_scale = float(env_cfg.actions["joint_pos"].scale)
    decimation = env_cfg.decimation
    step_dt = env_cfg.sim.mujoco.timestep * decimation

    results = []
    for sc in ("rubble_4cm", "rubble_8cm", "step_8cm"):
        entity = Entity(go2_entity_cfg())
        spec = entity.spec
        spec.meshdir = os.path.join(spec.modelfiledir, spec.meshdir)
        t_body = spec.worldbody.add_body(name="terrain")
        for name, pos, size in _make_boxes(sc):
            t_body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(size), group=0)
        model = spec.compile()
        env_cfg.sim.mujoco.apply(model)
        data = mujoco.MjData(model)

        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        imu_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")])
        jnt_names, q_adr, v_adr = [], [], []
        for j in range(model.njnt):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                jnt_names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j))
                q_adr.append(int(model.jnt_qposadr[j]))
                v_adr.append(int(model.jnt_dofadr[j]))
        q_adr = np.array(q_adr, dtype=np.int32)
        v_adr = np.array(v_adr, dtype=np.int32)

        act_params = {}
        for act_cfg in go2_entity_cfg().articulation.actuators:
            for jn in jnt_names:
                if any(re.match(p, jn) for p in act_cfg.target_names_expr):
                    act_params[jn] = (
                        float(act_cfg.stiffness), float(act_cfg.damping),
                        float(act_cfg.effort_limit), float(act_cfg.velocity_limit),
                        float(act_cfg.saturation_effort),
                    )
        act_j = np.zeros(model.nu, dtype=np.int32)
        kp = np.zeros(model.nu); kd = np.zeros(model.nu)
        ef = np.zeros(model.nu); vl = np.zeros(model.nu); sat = np.zeros(model.nu)
        for i in range(model.nu):
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[i, 0]))
            act_j[i] = jnt_names.index(jn)
            kp[i], kd[i], ef[i], vl[i], sat[i] = act_params[jn]

        mujoco.mj_resetDataKeyframe(model, data, 0)
        default_q = data.qpos[q_adr].copy()
        data.qpos[0:2] = [0.0, 0.0]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        last_act = np.zeros(12, dtype=np.float64)
        fell = False
        reached = False
        max_x = 0.0
        for step_idx in range(500):
            R = data.xmat[base_id].reshape(3, 3)
            x, y = float(data.qpos[0]), float(data.qpos[1])
            max_x = max(max_x, x)
            if float(R[2, 2]) < 0.7 or float(data.qpos[2]) < 0.12:
                fell = True
                break
            if x >= 2.0:
                reached = True
                break
            yaw = math.atan2(R[1, 0], R[0, 0])
            c, s = math.cos(yaw), math.sin(yaw)
            dx_w, dy_w = 2.2 - x, 0.0 - y
            vx = float(np.clip(0.8 * (c * dx_w + s * dy_w), -0.4, 0.7))
            vy = float(np.clip(0.8 * (-s * dx_w + c * dy_w), -0.3, 0.3))
            wz = float(np.clip(-1.0 * yaw, -0.6, 0.6))
            ang = 2.0 * math.pi * ((step_idx * step_dt) % 0.6) / 0.6
            obs = np.concatenate([
                data.sensordata[imu_adr:imu_adr + 3].astype(np.float32),
                (R.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32),
                np.array([vx, vy, wz, math.sin(ang), math.cos(ang)], dtype=np.float32),
                (data.qpos[q_adr] - default_q).astype(np.float32),
                data.qvel[v_adr].astype(np.float32),
                last_act.astype(np.float32),
            ])
            act = session.run([out_name], {in_name: obs[None, :]})[0][0].astype(np.float64)
            last_act = act.copy()
            qt = (default_q + action_scale * act)[act_j]
            for _ in range(decimation):
                data.ctrl[:] = dc_motor_torque(data.qpos[q_adr][act_j], data.qvel[v_adr][act_j], qt, kp, kd, ef, vl, sat)
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)

        results.append({
            "scenario": sc,
            "reached_2m": reached,
            "fell": fell,
            "max_x_m": round(max_x, 3),
            "time_s": round(float(data.time), 2),
        })
    return results


def _run_pie() -> list[dict]:
    os.environ.setdefault("MUJOCO_GL", "egl")
    pie_root = Path(__file__).resolve().parents[1] / "third_party" / "parkour_mjlab"
    sys.path.insert(0, str(pie_root / "deploy" / "pie" / "sim2sim"))
    sys.path.insert(0, str(pie_root))
    import go2_pie_sim2sim as g  # noqa: E402
    import mujoco  # noqa: E402

    onnx_path, _ = g.resolve_onnx_path(pie_root / "logs" / "rsl_rl" / "go2_pie" / "policy.onnx")
    policy = g.PieOnnxPolicy(onnx_path)

    results = []
    for sc in ("rubble_4cm", "rubble_8cm", "step_8cm"):
        def _load_spec():
            spec = mujoco.MjSpec()
            t_body = spec.worldbody.add_body(name="terrain")
            for name, pos, size in _make_boxes(sc):
                t_body.add_geom(
                    name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(size),
                    rgba=[0.5, 0.5, 0.5, 1.0], contype=1, conaffinity=1, condim=3,
                    friction=[0.6, 0.005, 0.0001],
                )
            anchor = spec.worldbody.add_frame(name="training_go2_attachment")
            spec.attach(g._load_robot_spec(), prefix="", suffix="", frame=anchor)
            return spec

        g._load_reference_stairs_spec = _load_spec
        model, bindings = g.build_model("stairs")
        camera = g.DepthCamera(model, bindings.camera_id)
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        data = g.initialize_data(model, bindings, spawn_x=0.0)
        mujoco.mj_forward(model, data)
        policy.reset()
        cmd = g.VelocityCommand(0.7, 0.0)
        runtime = g.Sim2SimRuntime(model, bindings, data, policy, camera, cmd)

        fell = False
        reached = False
        max_x = 0.0
        for _ in range(500):
            R = data.xmat[base_id].reshape(3, 3)
            x = float(data.qpos[bindings.root_qpos_adr + 0])
            y = float(data.qpos[bindings.root_qpos_adr + 1])
            z = float(data.qpos[bindings.root_qpos_adr + 2])
            max_x = max(max_x, x)
            if float(R[2, 2]) < 0.7 or z < 0.12:
                fell = True
                break
            if x >= 2.0:
                reached = True
                break
            yaw = math.atan2(R[1, 0], R[0, 0])
            heading_err = math.atan2(0.0 - y, 2.2 - x) - yaw
            heading_err = (heading_err + math.pi) % (2 * math.pi) - math.pi
            cmd.lin_vel_x = 0.7
            cmd.ang_vel_z = float(np.clip(1.2 * heading_err, -0.6, 0.6))
            runtime.step()

        results.append({
            "scenario": sc,
            "reached_2m": reached,
            "fell": fell,
            "max_x_m": round(max_x, 3),
            "time_s": round(float(data.time), 2),
        })
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["walk", "pie"], required=True)
    ap.add_argument("--onnx", type=Path, default=None)
    args = ap.parse_args()
    res = _run_walk(args.onnx) if args.mode == "walk" else _run_pie()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
