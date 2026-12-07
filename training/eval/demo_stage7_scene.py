#!/usr/bin/env python3
"""Quick visual demo of trained Plan 9 policies (runup_v1_s42 + recover_v2) on stage7_runup_canyon.xml.

Executes 3 consecutive clips in the textured Stage 7 canyon with exact real Go2 DC-motor limits:
  1. Run-up blind jump over 0.90 m gap + +0.14 m occluder lip (`runup_v1_s42`)
  2. Injected side-roll tumble + autonomous self-righting recovery (`recover_v2`)
  3. Run-up high step-up onto +0.38 m rough finale ledge (`runup_v1_s42`)

Renders a side-chase MP4 + < 1 MB preview GIF.
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort

from dogbird_training.jump_rules import is_failure_contact_geom
from dogbird_training.map_synthesis import load_map_synthesis_cfg, make_cpu_map_noise_fn
from dogbird_training.robot import go2_entity_cfg
from dogbird_training.sim2sim import dc_motor_torque

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE7_XML = REPO_ROOT / "ros2_ws/src/dog_bird_sim/scenes/stage7_runup_canyon.xml"
DATA_DIR = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
RUNUP_ONNX = DATA_DIR / "logs/rsl_rl/go2_runup_parkour/runup_v1_s42/2026-12-05_13-33-23_seg0/policy.onnx"
RECOVER_ONNX = DATA_DIR / "logs/rsl_rl/go2_fall_recovery/recover_v2/2026-12-05_13-00-51_seg0/policy.onnx"


def _bind_dog(model: mujoco.MjModel):
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dog/base_link")
    terrain_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    scan_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "dog/scan_center")
    bird_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bird/base_link")
    root_jnt = int(model.body_jntadr[base_id])
    root_q = int(model.jnt_qposadr[root_jnt])
    root_v = int(model.jnt_dofadr[root_jnt])
    bird_root_q = int(model.jnt_qposadr[int(model.body_jntadr[bird_body_id])])
    imu_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "dog/imu_ang_vel")])

    jnt_names, jnt_q, jnt_v = [], [], []
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if name.startswith("dog/"):
            jnt_names.append(name.removeprefix("dog/"))
            jnt_q.append(int(model.jnt_qposadr[j]))
            jnt_v.append(int(model.jnt_dofadr[j]))

    rcfg = go2_entity_cfg()

    def _match(m, n):
        for pat, val in m.items():
            if re.fullmatch(pat, n):
                return float(val)
        raise KeyError(n)

    default_q = np.array([_match(rcfg.init_state.joint_pos, n) for n in jnt_names], dtype=np.float64)
    act_ids, act_jnt, kp, kd, eff, vlim, sat = [], [], [], [], [], [], []
    for a in range(model.nu):
        jid = int(model.actuator_trnid[a, 0])
        if jid < 0 or model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if not jname.startswith("dog/"):
            continue
        short = jname.removeprefix("dog/")
        act_ids.append(a)
        act_jnt.append(jnt_names.index(short))
        for acfg in rcfg.articulation.actuators:
            if any(re.fullmatch(p, short) for p in acfg.target_names_expr):
                kp.append(float(acfg.stiffness))
                kd.append(float(acfg.damping))
                eff.append(float(acfg.effort_limit))
                vlim.append(float(acfg.velocity_limit))
                sat.append(float(acfg.saturation_effort))
                break

    fail_geoms = set()
    for g in range(model.ngeom):
        gn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").removeprefix("dog/")
        if is_failure_contact_geom(gn):
            fail_geoms.add(g)

    xs = np.linspace(-1.2, 1.2, 25)
    ys = np.linspace(-0.5, 0.5, 11)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")

    return {
        "base_id": base_id,
        "terrain_id": terrain_id,
        "scan_site_id": scan_site_id,
        "root_q": root_q,
        "root_v": root_v,
        "bird_root_q": bird_root_q,
        "imu_adr": imu_adr,
        "jnt_q": np.array(jnt_q, dtype=np.int32),
        "jnt_v": np.array(jnt_v, dtype=np.int32),
        "default_q": default_q,
        "act_ids": np.array(act_ids, dtype=np.int32),
        "act_jnt": np.array(act_jnt, dtype=np.int32),
        "kp": np.array(kp),
        "kd": np.array(kd),
        "eff": np.array(eff),
        "vlim": np.array(vlim),
        "sat": np.array(sat),
        "fail_geoms": fail_geoms,
        "gx": gx.ravel(),
        "gy": gy.ravel(),
    }


def _sample_grid(model, data, b, noise_fn=None):
    sx, sy, sz = data.site_xpos[b["scan_site_id"]]
    R = data.site_xmat[b["scan_site_id"]].reshape(3, 3)
    yaw = math.atan2(R[1, 0], R[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    vec = np.array([0.0, 0.0, -1.0])
    geomid = np.zeros(1, dtype=np.int32)
    h = np.ones(275, dtype=np.float32)
    wx_arr = np.empty(275, dtype=np.float64)
    wy_arr = np.empty(275, dtype=np.float64)
    for i in range(275):
        wx = sx + c * b["gx"][i] - s * b["gy"][i]
        wy = sy + s * b["gx"][i] + c * b["gy"][i]
        wx_arr[i], wy_arr[i] = wx, wy
        pnt = np.array([wx, wy, sz + 1.0])
        d = mujoco.mj_ray(model, data, pnt, vec, geomgroup, 1, -1, geomid)
        if d < 0.0:
            h[i] = 1.0
        else:
            dist = max(0.0, d - 1.0)
            h[i] = min(1.0, dist / 5.0)
    if noise_fn is not None:
        return noise_fn(h, wx_arr, wy_arr)
    return h, np.zeros(275, dtype=np.float32)


def _has_fail_contact(model, data, b) -> bool:
    for i in range(data.ncon):
        g1, g2 = int(data.contact[i].geom1), int(data.contact[i].geom2)
        if (g1 in b["fail_geoms"] and model.geom_bodyid[g2] == b["terrain_id"]) or (
            g2 in b["fail_geoms"] and model.geom_bodyid[g1] == b["terrain_id"]
        ):
            return True
    return False


def _step_dc(model, data, b, q_tgt):
    peak_p = 0.0
    fail = False
    for _ in range(4):
        q = data.qpos[b["jnt_q"]][b["act_jnt"]]
        qd = data.qvel[b["jnt_v"]][b["act_jnt"]]
        tau = dc_motor_torque(q, qd, q_tgt, b["kp"], b["kd"], b["eff"], b["vlim"], b["sat"])
        data.ctrl[b["act_ids"]] = tau
        peak_p = max(peak_p, float(np.sum(np.abs(tau * qd))))
        mujoco.mj_step(model, data)
        if _has_fail_contact(model, data, b):
            fail = True
    mujoco.mj_forward(model, data)
    return peak_p, fail


def _reset_pose(model, data, b, xyz, roll=0.0, pitch=0.0, yaw=0.0, bird_xyz=(3.5, 0.0, 1.9)):
    mujoco.mj_resetData(model, data)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    quat = [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]
    data.qpos[b["root_q"] : b["root_q"] + 3] = xyz
    data.qpos[b["root_q"] + 3 : b["root_q"] + 7] = quat
    data.qpos[b["jnt_q"]] = b["default_q"]
    data.qpos[b["bird_root_q"] : b["bird_root_q"] + 3] = bird_xyz
    data.qpos[b["bird_root_q"] + 3 : b["bird_root_q"] + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)


def main():
    model = mujoco.MjModel.from_xml_path(str(STAGE7_XML))
    terrain_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    # Put non-terrain geoms in group 2 for raycasting so mj_ray(group 0) only hits terrain (exact parity with PolicyRunner/sim2sim)
    orig_groups = model.geom_group.copy()
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != terrain_id:
            model.geom_group[g] = 2
    data = mujoco.MjData(model)
    b = _bind_dog(model)

    runup_sess = ort.InferenceSession(str(RUNUP_ONNX), providers=["CPUExecutionProvider"])
    rec_sess = ort.InferenceSession(str(RECOVER_ONNX), providers=["CPUExecutionProvider"])
    ru_in, ru_out = runup_sess.get_inputs()[0].name, runup_sess.get_outputs()[0].name
    rc_in, rc_out = rec_sess.get_inputs()[0].name, rec_sess.get_outputs()[0].name

    renderer = mujoco.Renderer(model, height=360, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 3.6
    cam.elevation = -20.0
    cam.azimuth = 115.0

    frames = []

    def capture(step_idx: int):
        if step_idx % 2 == 0:  # 25 fps
            pos = data.qpos[b["root_q"] : b["root_q"] + 3]
            cam.lookat[:] = [pos[0] + 0.4, pos[1], max(-0.2, pos[2])]
            data.qpos[b["bird_root_q"] : b["bird_root_q"] + 3] = [pos[0] + 0.8, pos[1] - 0.3, pos[2] + 1.55]
            model.geom_group[:] = orig_groups
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render().copy())
            for g in range(model.ngeom):
                if model.geom_bodyid[g] != terrain_id:
                    model.geom_group[g] = 2

    # --- Clip 1: Run-up over 0.90 m gap + +0.14 m occluder lip ---
    noise_fn_1 = make_cpu_map_noise_fn(load_map_synthesis_cfg(), near_edge_x=4.0, far_edge_x=4.90, seed=42)
    _reset_pose(model, data, b, [1.80, 0.0, 0.34])
    last_act = np.zeros(12)
    peak_p1, fail1 = 0.0, False
    for step in range(250):
        R = data.xmat[b["base_id"]].reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        pos = data.qpos[b["root_q"] : b["root_q"] + 3]
        go = 1.0 if step * 0.02 >= 0.20 else 0.0
        dx, dy = 5.45 - pos[0], 0.0 - pos[1]
        c, s = math.cos(yaw), math.sin(yaw)
        hg, unc = _sample_grid(model, data, b, noise_fn=noise_fn_1)
        obs = np.concatenate([
            data.sensordata[b["imu_adr"] : b["imu_adr"] + 3],
            R.T @ np.array([0.0, 0.0, -1.0]),
            [go, c * dx + s * dy, -s * dx + c * dy, -yaw],
            data.qpos[b["jnt_q"]] - b["default_q"],
            data.qvel[b["jnt_v"]],
            last_act,
            hg,
            unc,
        ]).astype(np.float32)
        act = np.clip(runup_sess.run([ru_out], {ru_in: obs[None, :]})[0][0], -6.0, 6.0)
        last_act = act.astype(np.float64)
        p, f = _step_dc(model, data, b, (b["default_q"] + 0.50 * last_act)[b["act_jnt"]])
        peak_p1 = max(peak_p1, p)
        fail1 = fail1 or f
        capture(step)
    p1_end = data.qpos[b["root_q"] : b["root_q"] + 3].copy()
    print(f"[Clip 1: 0.90m gap + +0.14m hurdle] end_xyz=({p1_end[0]:.2f}, {p1_end[1]:.2f}, {p1_end[2]:.2f}), 0-N_clean={not fail1}, peak_power={peak_p1:.1f}W")

    # --- Clip 2: Injected tumble on rough lower terrace + autonomous recovery (recover_v2) ---
    _reset_pose(model, data, b, [7.60, 0.0, -0.02], roll=2.6, pitch=0.2)
    last_act = np.zeros(12)
    peak_p2 = 0.0
    rec_time = None
    for step in range(150):
        R = data.xmat[b["base_id"]].reshape(3, 3)
        proj_g = R.T @ np.array([0.0, 0.0, -1.0])
        if rec_time is None and proj_g[2] < -0.92 and data.qpos[b["root_q"] + 2] > -0.25 + 0.28:
            rec_time = step * 0.02
        obs = np.concatenate([
            data.sensordata[b["imu_adr"] : b["imu_adr"] + 3],
            proj_g,
            [0.0, 0.0, 0.0, 0.0, 0.0],
            data.qpos[b["jnt_q"]] - b["default_q"],
            data.qvel[b["jnt_v"]],
            last_act,
        ]).astype(np.float32)
        act = rec_sess.run([rc_out], {rc_in: obs[None, :]})[0][0]
        last_act = act.astype(np.float64)
        p, _ = _step_dc(model, data, b, (b["default_q"] + 0.25 * last_act)[b["act_jnt"]])
        peak_p2 = max(peak_p2, p)
        capture(step)
    print(f"[Clip 2: Autonomous fall recovery] recovered_in={rec_time}s, peak_power={peak_p2:.1f}W")

    # --- Clip 3: Run-up high step-up (+0.38 m rough finale ledge) ---
    noise_fn_3 = make_cpu_map_noise_fn(load_map_synthesis_cfg(), near_edge_x=9.20, far_edge_x=9.40, seed=43)
    _reset_pose(model, data, b, [7.00, 0.0, 0.09])
    last_act = np.zeros(12)
    peak_p3, fail3 = 0.0, False
    for step in range(250):
        R = data.xmat[b["base_id"]].reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        pos = data.qpos[b["root_q"] : b["root_q"] + 3]
        go = 1.0 if step * 0.02 >= 0.20 else 0.0
        dx, dy = 9.95 - pos[0], 0.0 - pos[1]
        c, s = math.cos(yaw), math.sin(yaw)
        hg, unc = _sample_grid(model, data, b, noise_fn=noise_fn_3)
        obs = np.concatenate([
            data.sensordata[b["imu_adr"] : b["imu_adr"] + 3],
            R.T @ np.array([0.0, 0.0, -1.0]),
            [go, c * dx + s * dy, -s * dx + c * dy, -yaw],
            data.qpos[b["jnt_q"]] - b["default_q"],
            data.qvel[b["jnt_v"]],
            last_act,
            hg,
            unc,
        ]).astype(np.float32)
        act = np.clip(runup_sess.run([ru_out], {ru_in: obs[None, :]})[0][0], -6.0, 6.0)
        last_act = act.astype(np.float64)
        p, f = _step_dc(model, data, b, (b["default_q"] + 0.50 * last_act)[b["act_jnt"]])
        peak_p3 = max(peak_p3, p)
        fail3 = fail3 or f
        capture(step)
    p3_end = data.qpos[b["root_q"] : b["root_q"] + 3].copy()
    print(f"[Clip 3: +0.38m rough finale ledge] end_xyz=({p3_end[0]:.2f}, {p3_end[1]:.2f}, {p3_end[2]:.2f}), 0-N_clean={not fail3}, peak_power={peak_p3:.1f}W")

    mp4_out = DATA_DIR / "videos" / "stage7_preview_demo.mp4"
    mp4_out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(mp4_out), frames, fps=25, macro_block_size=1)
    print(f"Saved MP4: {mp4_out} ({mp4_out.stat().st_size // 1024} KB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
