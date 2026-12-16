"""Plan 12 Task 2: Sim-to-Real DR, Banked/Chained Terrain & < 2.0 cm CPU-Warp Parity Tests."""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from dogbird_training.sim2sim import CpuJumpRunner, Sim2RealPerturbCfg


def test_banked_chained_terrain_geometry():
    """BankedChainedTerrainCfg builds analytic boxes with exact tilted top height and stepping-stone gap."""
    from dogbird_training.terrains import BankedChainedTerrainCfg

    # 1. Banked +15 deg landing slab
    cfg_bank = BankedChainedTerrainCfg(
        gap_width_range=(0.45, 0.45),
        delta_z_range=(-0.25, -0.25),
        bank_roll_deg_range=(15.0, 15.0),
        num_stones=1,
    )
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = cfg_bank.function(0.5, spec, np.random.default_rng(0))
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Confirm no hfields (analytic boxes only for <2 cm Warp-CPU parity)
    assert model.nhfield == 0
    # Raycast at landing center (x=4.0, y=2.0) -> z should be -0.25
    geomid = np.zeros(1, dtype=np.int32)
    d_center = mujoco.mj_ray(
        model, data, np.array([4.0, 2.0, 2.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid
    )
    assert d_center > 0.0
    z_center = 2.0 - d_center
    assert z_center == pytest.approx(-0.25, abs=1e-3)

    # Raycast at y=2.5 (0.5 m left) -> for +15 deg roll around x, z rises by 0.5 * tan(15 deg)
    d_left = mujoco.mj_ray(
        model, data, np.array([4.0, 2.5, 2.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid
    )
    assert d_left > 0.0
    z_left = 2.0 - d_left
    assert z_left == pytest.approx(-0.25 + 0.5 * math.tan(math.radians(15.0)), abs=2e-3)
    assert out.flat_patches["far_edge"][0, 0] == pytest.approx(3.45, abs=1e-4)
    assert out.flat_patches["far_edge"][0, 2] == pytest.approx(-0.25, abs=1e-4)

    # 2. Chained 2-stone stepping-stone sequence has a real second pit after stone 1
    cfg_chain = BankedChainedTerrainCfg(
        gap_width_range=(0.40, 0.40),
        delta_z_range=(-0.15, -0.15),
        bank_roll_deg_range=(0.0, 0.0),
        num_stones=2,
        stone_length_range=(1.00, 1.00),
        second_gap_width_range=(0.45, 0.45),
    )
    spec2 = mujoco.MjSpec()
    spec2.worldbody.add_body(name="terrain")
    cfg_chain.function(0.5, spec2, np.random.default_rng(1))
    m2 = spec2.compile()
    d2 = mujoco.MjData(m2)
    mujoco.mj_forward(m2, d2)

    # Stone 1 spans x in [3.40, 4.40] at z=-0.15; second gap spans (4.40, 4.85) at pit_depth=-2.0
    r_stone1 = mujoco.mj_ray(m2, d2, np.array([3.90, 2.0, 2.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
    r_gap2 = mujoco.mj_ray(m2, d2, np.array([4.62, 2.0, 2.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
    r_stone2 = mujoco.mj_ray(m2, d2, np.array([5.30, 2.0, 2.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
    assert (2.0 - r_stone1) == pytest.approx(-0.15, abs=1e-3)
    assert (2.0 - r_gap2) < -1.5, f"Expected pit in second gap, got z={2.0 - r_gap2:.3f}"
    assert (2.0 - r_stone2) > -0.6


def test_sim2real_task_registration_and_abi():
    """DogBird-GO2-Sim2Real-Parkour is registered with 596-float ABI, action delay, torque/friction DR, and no payload DR."""
    import dogbird_training.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg
    from dogbird_training.tasks.jump_mdp import DelayedJointPositionActionCfg

    assert "DogBird-GO2-Sim2Real-Parkour" in list_tasks()
    cfg = load_env_cfg("DogBird-GO2-Sim2Real-Parkour", play=False)
    assert isinstance(cfg.actions["joint_pos"], DelayedJointPositionActionCfg)
    assert cfg.actions["joint_pos"].delay_steps_range == (0, 2)
    assert "foot_friction" in cfg.events
    assert cfg.events["foot_friction"].params["ranges"] == (0.35, 1.15)
    assert "motor_torque_gain" in cfg.events
    assert cfg.events["motor_torque_gain"].params["kp_range"] == (0.90, 1.10)
    assert cfg.events["motor_torque_gain"].params["kd_range"] == (0.90, 1.10)
    # Locked user decision: no torso payload randomization
    assert "base_mass" not in cfg.events
    assert "payload" not in cfg.events


@pytest.mark.gpu
def test_latency_buffer_and_banked_landing_parity(tmp_path):
    """STOP POINT #2: 1-tick (20 ms) action delay + +15 deg banked landing matches Warp vs CPU within < 2.0 cm."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
    from dogbird_training.tasks.sim2real_parkour import sim2real_parkour_env_cfg, sim2real_parkour_rl_cfg
    from dogbird_training.terrains import BankedChainedTerrainCfg
    from eval.plan12_baseline_gate import export_banked_gap_scene

    # Export tiny deterministic 596->12 ONNX policy (hermetic, no external checkpoint dependency)
    torch.manual_seed(7)
    net = torch.nn.Sequential(torch.nn.Linear(596, 12), torch.nn.Tanh())
    for p in net.parameters():
        p.data.mul_(0.2)
    net.eval()
    onnx_path = tmp_path / "parity_policy.onnx"
    torch.onnx.export(
        net,
        torch.zeros(1, 596, dtype=torch.float32),
        str(onnx_path),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=17,
    )

    scene_xml = export_banked_gap_scene(0.40, -0.20, +15.0, tmp_path / "banked_p15.xml")
    cpu = CpuJumpRunner(
        scene_xml,
        onnx_path,
        perturb=Sim2RealPerturbCfg(actuator_delay_steps=1, torque_scale=1.0, friction_scale=1.0),
    )

    cfg = sim2real_parkour_env_cfg(play=True)
    cfg.scene.num_envs = 1
    cfg.actions["joint_pos"].delay_steps_range = (1, 1)
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 4.0),
        num_rows=1,
        num_cols=1,
        border_width=2.0,
        curriculum=False,
        sub_terrains={
            "banked_0": BankedChainedTerrainCfg(
                gap_width_range=(0.40, 0.40),
                delta_z_range=(-0.20, -0.20),
                bank_roll_deg_range=(15.0, 15.0),
                num_stones=1,
            )
        },
    )
    for dr_key in ("foot_friction", "encoder_bias", "base_com", "motor_torque_gain"):
        cfg.events.pop(dr_key, None)
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (0.205, 0.205), "y": (0.0, 0.0), "z": (0.0, 0.0), "yaw": (0.0, 0.0),
    }
    cfg.commands["jump"].hold_time_range = (0.2, 0.2)
    cfg.commands["jump"].target_past_edge_range = (0.45, 0.45)
    cfg.commands["jump"].target_lateral_range = (0.0, 0.0)
    cfg.commands["jump"].target_yaw_range = (0.0, 0.0)

    env = ManagerBasedRlEnv(cfg, device="cuda")
    try:
        vec = RslRlVecEnvWrapper(env, clip_actions=sim2real_parkour_rl_cfg().clip_actions)
        obs_td, _ = vec.reset()
        term = env.command_manager.get_term("jump")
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
        assert float(np.max(np.abs(cpu_obs - warp_obs))) < 1e-3

        max_pos_diff = 0.0
        with torch.inference_mode():
            for _step in range(50):
                act_cpu = cpu.step()
                act_w = torch.tensor(act_cpu, dtype=torch.float32, device="cuda").unsqueeze(0)
                obs_td, _, dones, _ = vec.step(act_w)
                if dones.any():
                    break
                cpu_rel = cpu.data.qpos[:3] - np.array(cpu_origin)
                warp_rel = env.scene["robot"].data.root_link_pos_w[0].cpu().numpy() - warp_origin
                max_pos_diff = max(max_pos_diff, float(np.linalg.norm(cpu_rel - warp_rel)))
        assert max_pos_diff < 0.02, f"STOP POINT #2: CPU vs Warp diverged by {max_pos_diff * 100:.2f} cm (> 2.0 cm)"
    finally:
        env.close()
