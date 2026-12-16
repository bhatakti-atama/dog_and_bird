"""Plan 2 Task 9: CPU MuJoCo ONNX runner tests and 2 cm Warp-vs-CPU trajectory parity check."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from dogbird_training.scene_export import export_gap_scene
from dogbird_training.sim2sim import CpuJumpRunner, SafetyTelemetry, dc_motor_torque

_DOGBIRD_DATA = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
GAP_V4_DIR = _DOGBIRD_DATA / "logs/rsl_rl/go2_stand_jump/gap_v4/2026-11-29_18-23-24_seg0"


def test_dc_torque_matches_mjlab():
    from mjlab.actuator.dc_actuator import dc_motor_clip
    from mjlab.actuator.pd_actuator import pd_torque
    from mjlab.actuator.actuator import ActuatorCmd

    rng = np.random.default_rng(0)
    for kp, kd, effort, vlim in ((20.0, 1.0, 23.5, 30.1), (40.0, 2.0, 45.0, 15.7)):
        sat = 2.0 * effort
        q = rng.uniform(-2.5, 2.5, size=(1000, 4))
        qd = rng.uniform(-1.5 * vlim, 1.5 * vlim, size=(1000, 4))
        qt = rng.uniform(-3.0, 3.0, size=(1000, 4))
        got = dc_motor_torque(q, qd, qt, kp, kd, effort, vlim, sat)

        cmd = ActuatorCmd(
            position_target=torch.tensor(qt, dtype=torch.float32),
            velocity_target=torch.zeros((1000, 4), dtype=torch.float32),
            effort_target=torch.zeros((1000, 4), dtype=torch.float32),
            pos=torch.tensor(q, dtype=torch.float32),
            vel=torch.tensor(qd, dtype=torch.float32),
        )
        raw = pd_torque(torch.tensor(kp), torch.tensor(kd), cmd)
        want = dc_motor_clip(
            raw,
            torch.full((1000, 4), sat),
            torch.full((1000, 4), vlim),
            torch.full((1000, 4), effort),
            cmd.vel,
        ).numpy()
        assert np.max(np.abs(got - want)) < 1e-4


@pytest.mark.gpu
def test_onnx_matches_torch_policy():
    ckpt = GAP_V4_DIR / "model_3999.pt"
    onnx = GAP_V4_DIR / "policy.onnx"
    if not (ckpt.exists() and onnx.exists()):
        pytest.skip("gap_v4 checkpoint/onnx not present")
    import onnxruntime as ort
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from src.tasks.velocity.rl import VelocityOnPolicyRunner
    from dogbird_training.tasks.stand_jump import stand_jump_env_cfg, stand_jump_rl_cfg

    cfg = stand_jump_env_cfg(play=True)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg, device="cuda")
    try:
        vec = RslRlVecEnvWrapper(env, clip_actions=stand_jump_rl_cfg().clip_actions)
        runner = VelocityOnPolicyRunner(vec, asdict(stand_jump_rl_cfg()), log_dir=None, device="cuda")
        runner.load(str(ckpt))
        policy = runner.get_inference_policy(device="cuda")

        obs_td, _ = vec.reset()
        with torch.inference_mode():
            torch_out = policy(obs_td).cpu().numpy()[0]

        sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
        obs_np = obs_td["actor"].cpu().numpy().astype(np.float32)
        onnx_out = sess.run(None, {sess.get_inputs()[0].name: obs_np})[0][0]
        assert np.max(np.abs(onnx_out - torch_out)) < 1e-5
    finally:
        env.close()


def _make_single_gap_warp_env(w: float, drop: float):
    from dataclasses import replace
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
    from dogbird_training.tasks.stand_jump import stand_jump_env_cfg, stand_jump_terrain

    cfg = stand_jump_env_cfg(play=True)
    cfg.scene.num_envs = 1
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 4.0),
        num_rows=1,
        num_cols=1,
        border_width=2.0,
        curriculum=False,
        sub_terrains={
            "gap_0": replace(
                stand_jump_terrain(),
                gap_width_range=(w, w),
                drop_range=(drop, drop),
                drop_mode="difficulty",
                random_drop_max_by_difficulty=None,
            )
        },
    )
    for dr_key in ("foot_friction", "encoder_bias", "base_com"):
        cfg.events.pop(dr_key, None)
    # Use 0.205 m offset (not an exact 0.10 m seam) so Warp's raycast doesn't hit the x=3.30 box seam.
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (0.205, 0.205), "y": (0.0, 0.0), "z": (0.0, 0.0), "yaw": (0.0, 0.0),
    }
    cfg.commands["jump"].hold_time_range = (0.2, 0.2)
    cfg.commands["jump"].target_past_edge_range = (0.45, 0.45)
    cfg.commands["jump"].target_lateral_range = (0.0, 0.0)
    cfg.commands["jump"].target_yaw_range = (0.0, 0.0)
    return ManagerBasedRlEnv(cfg, device="cuda")


@pytest.mark.gpu
def test_cpu_obs_and_trajectory_match_warp(tmp_path):
    """2 cm STOP POINT: CPU ONNX runner must match Warp within 1e-3 obs at reset and < 2 cm over 1 s jump."""
    ckpt = GAP_V4_DIR / "model_3999.pt"
    onnx = GAP_V4_DIR / "policy.onnx"
    if not (ckpt.exists() and onnx.exists()):
        pytest.skip("gap_v4 checkpoint/onnx not present")

    from mjlab.rl import RslRlVecEnvWrapper
    from src.tasks.velocity.rl import VelocityOnPolicyRunner
    from dogbird_training.tasks.stand_jump import stand_jump_rl_cfg

    w, drop = 0.30, 0.15
    scene_xml = export_gap_scene(w, drop, 0.0, seed=0, path=tmp_path / "gap_w0.30_d0.15.xml")
    cpu = CpuJumpRunner(scene_xml, onnx)

    env = _make_single_gap_warp_env(w, drop)
    try:
        vec = RslRlVecEnvWrapper(env, clip_actions=stand_jump_rl_cfg().clip_actions)
        runner = VelocityOnPolicyRunner(vec, asdict(stand_jump_rl_cfg()), log_dir=None, device="cuda")
        runner.load(str(ckpt))
        policy = runner.get_inference_policy(device="cuda")

        obs_td, _ = vec.reset()
        term = env.command_manager.get_term("jump")
        # Align CPU origin & target to exact local frame of the exported scene.
        # In the exported scene, takeoff_length=3.0, size_y=4.0 -> origin=(2.5, 2.0, 0.0), far_edge=(3.30, 2.0, -0.15).
        warp_origin = env.scene.env_origins[0].cpu().numpy()
        warp_target = term.target_w[0].cpu().numpy()
        rel_target = warp_target - warp_origin
        cpu_origin = (2.5, 2.0, 0.0)
        cpu_target = (cpu_origin[0] + float(rel_target[0]), cpu_origin[1] + float(rel_target[1]), float(rel_target[2]))
        cpu_obs = cpu.reset(
            base_xy_offset=(0.205, 0.0),
            yaw=0.0,
            hold_time=0.2,
            target_world=cpu_target,
            target_yaw=0.0,
            origin=cpu_origin,
        )

        warp_obs = obs_td["actor"][0].cpu().numpy()
        obs_diff = float(np.max(np.abs(cpu_obs - warp_obs)))
        assert obs_diff < 1e-3, f"reset obs max diff {obs_diff:.6f} >= 1e-3"

        # Step 0.2 s hold + 1.0 s jump = 60 control steps (1.2 s total).
        max_pos_diff = 0.0
        with torch.inference_mode():
            for step in range(60):
                cpu.step()
                act_w = policy(obs_td)
                obs_td, _, dones, _ = vec.step(act_w)
                assert not dones.any(), f"Warp env terminated early at step {step}"
                cpu_rel = cpu.data.qpos[:3] - np.array(cpu_origin)
                warp_rel = env.scene["robot"].data.root_link_pos_w[0].cpu().numpy() - warp_origin
                diff = float(np.linalg.norm(cpu_rel - warp_rel))
                max_pos_diff = max(max_pos_diff, diff)
        assert max_pos_diff < 0.02, f"STOP POINT: CPU vs Warp trajectory diverged by {max_pos_diff * 100:.2f} cm (> 2 cm)"
    finally:
        env.close()


def test_hardware_safety_telemetry_grf_and_power(tmp_path):
    """Standing Go2 records ~1.0 BW total GRF (~0.25 BW/foot); drop landing records >1.0 BW peak foot GRF & power > 0."""
    onnx = GAP_V4_DIR / "policy.onnx"
    if not onnx.exists():
        pytest.skip("gap_v4 onnx not present")

    scene_xml = export_gap_scene(0.30, 0.15, 0.0, seed=0, path=tmp_path / "telemetry_test.xml")
    runner = CpuJumpRunner(scene_xml, onnx)

    # 1. Standing / holding still on flat plateau: ~1.0 BW total foot GRF, ~0.25-0.6 BW per foot, finite telemetry.
    runner.reset(base_xy_offset=(-0.5, 0.0), hold_time=10.0)
    for _ in range(25):  # 0.5 s settle
        runner.step()
    foot_grfs = runner.foot_grf_n()
    total_bw = float(np.sum(foot_grfs)) / (15.0 * 9.81)
    assert 0.75 <= total_bw <= 1.35, f"Expected ~1.0 BW total standing GRF, got {total_bw:.3f} BW ({foot_grfs})"
    tel_stand = runner.safety_telemetry
    assert isinstance(tel_stand, SafetyTelemetry)
    assert 0.15 <= tel_stand.peak_foot_grf_bw <= 2.5
    assert tel_stand.peak_foot_grf_n == pytest.approx(tel_stand.peak_foot_grf_bw * 15.0 * 9.81, rel=1e-5)
    assert 0.0 <= tel_stand.peak_torque_pct <= 100.1
    assert tel_stand.peak_vel_pct >= 0.0
    assert tel_stand.peak_power_w >= 0.0

    # 2. Drop from 0.25 m above plateau: peak per-foot landing GRF > 1.0 BW and peak mechanical power > 0.
    runner.reset(base_xy_offset=(-0.5, 0.0), hold_time=10.0, origin=(2.5, 2.0, 0.25))
    for _ in range(30):  # 0.6 s drop & impact
        runner.step()
    tel_drop = runner.safety_telemetry
    assert tel_drop.peak_foot_grf_bw > 1.0, f"Expected >1.0 BW peak foot GRF on 0.25 m drop, got {tel_drop}"
    assert tel_drop.peak_power_w > 0.0, f"Expected positive peak mechanical power on drop, got {tel_drop}"
    assert tel_drop.peak_torque_pct > 0.0 and tel_drop.peak_torque_pct <= 100.1


def test_sim2real_perturb_cfg_defaults_and_1tick_delay(tmp_path):
    """Plan 12 Task 1: Sim2RealPerturbCfg has zero effect at defaults and exact 1-tick delay when enabled."""
    from dogbird_training.sim2sim import Sim2RealPerturbCfg

    # Export a tiny deterministic 596->12 ONNX policy so this test is hermetic (never skips).
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(596, 12), torch.nn.Tanh())
    net.eval()
    onnx = tmp_path / "dummy_policy.onnx"
    torch.onnx.export(
        net,
        torch.zeros(1, 596, dtype=torch.float32),
        str(onnx),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=17,
    )

    scene_xml = export_gap_scene(0.30, 0.15, 0.0, seed=0, path=tmp_path / "perturb_test.xml")

    # 1. Default Sim2RealPerturbCfg matches unperturbed runner bit-for-bit.
    r_base = CpuJumpRunner(scene_xml, onnx)
    r_def = CpuJumpRunner(scene_xml, onnx, perturb=Sim2RealPerturbCfg())
    r_base.reset(base_xy_offset=(0.20, 0.0), hold_time=0.2)
    r_def.reset(base_xy_offset=(0.20, 0.0), hold_time=0.2)
    for _ in range(15):
        a0 = r_base.step()
        a1 = r_def.step()
        assert np.allclose(a0, a1, atol=0.0)
    assert np.allclose(r_base.data.qpos, r_def.data.qpos, atol=0.0)

    # 2. Exact 1-tick delay: step 0 executes neutral (zeros) action; step 1 executes step 0's action.
    r_delay = CpuJumpRunner(scene_xml, onnx, perturb=Sim2RealPerturbCfg(actuator_delay_steps=1))
    r_delay.reset(base_xy_offset=(0.20, 0.0), hold_time=0.2)
    act0 = r_delay.step()
    assert not np.allclose(act0, 0.0, atol=1e-6)
    assert np.allclose(r_delay.last_executed_action, np.zeros_like(act0), atol=1e-12)
    act1 = r_delay.step()
    assert np.allclose(r_delay.last_executed_action, act0, atol=1e-12)
    _act2 = r_delay.step()
    assert np.allclose(r_delay.last_executed_action, act1, atol=1e-12)

    # 3. Torque scale & friction scale apply cleanly without exceeding Go2 effort limits.
    r_pert = CpuJumpRunner(
        scene_xml,
        onnx,
        perturb=Sim2RealPerturbCfg(actuator_delay_steps=1, torque_scale=0.90, friction_scale=0.40),
    )
    for gid in r_pert._foot_geom_ids:
        assert r_pert.model.geom_friction[gid, 0] == pytest.approx(
            r_base.model.geom_friction[gid, 0] * 0.40, rel=1e-6
        )
    r_pert.reset(base_xy_offset=(0.20, 0.0), hold_time=0.2)
    for _ in range(15):
        r_pert.step()
    assert r_pert.safety_telemetry.peak_torque_pct <= 100.1
