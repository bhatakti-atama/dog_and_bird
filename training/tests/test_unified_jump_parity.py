"""Plan 8 Task 2: Unified drop-down + step-up jump policy ABI, synthesis, and CPU-Warp parity tests."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from dogbird_training.map_synthesis import apply_fused_map_synthesis, load_map_synthesis_cfg


def test_unified_obs_abi_is_596_floats():
    """Unified task must preserve the exact 596-float ONNX ABI used by C++ PolicyRunner."""
    from dogbird_training.tasks.stand_jump import UNIFIED_TASK_ID, stand_jump_unified_env_cfg

    assert UNIFIED_TASK_ID == "DogBird-GO2-StandJump-Unified"
    cfg = stand_jump_unified_env_cfg(play=False)
    actor_terms = cfg.observations["actor"].terms
    assert list(actor_terms.keys()) == [
        "base_ang_vel",
        "projected_gravity",
        "jump_command",
        "joint_pos",
        "joint_vel",
        "actions",
        "height_grid",
        "height_uncertainty",
    ]
    # 3 + 3 + 4 + 12 + 12 + 12 + 285 + 285? Wait: 3+3+4+12+12+12 = 46? Let's check exact scan grid dims:
    # 2.4 / 0.1 + 1 = 25, 1.0 / 0.1 + 1 = 11 -> 25 * 11 = 275 * 2 = 550 + 46 = 596!
    scan = next(s for s in cfg.scene.sensors if s.name == "jump_scan")
    nx = int(round(scan.pattern.size[0] / scan.pattern.resolution)) + 1
    ny = int(round(scan.pattern.size[1] / scan.pattern.resolution)) + 1
    n_rays = nx * ny
    assert 3 + 3 + 4 + 12 + 12 + 12 + 2 * n_rays == 596


def test_map_synthesis_step_up_occlusion():
    """Calibrated synthesis must handle step-up positive heights cleanly (no NaN/clip collapse)."""
    cfg = load_map_synthesis_cfg()
    # Simulate 275 rays across x in [2.0, 4.4]: takeoff at z=0 (dist=0.50), step-up at z=+0.25 (dist=0.25).
    ray_x = torch.linspace(2.0, 4.4, 275).unsqueeze(0)
    dist = torch.where(ray_x < 3.0, torch.full_like(ray_x, 0.50), torch.full_like(ray_x, 0.25))
    hgrid, unc = apply_fused_map_synthesis(
        distances=dist,
        ray_world_x=ray_x,
        near_edge_x=torch.tensor([3.0]),
        far_edge_x=torch.tensor([3.0]),
        cfg=cfg,
        max_distance=5.0,
        freeze_dz=torch.tensor([0.0]),
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.isfinite(hgrid).all() and torch.isfinite(unc).all()
    assert (hgrid >= 0.0).all() and (hgrid <= 1.0).all()
    assert (unc >= 0.0).all() and (unc <= 1.0).all()
    # Non-hole elevated ledge cells should have smaller normalized distance than near takeoff cells.
    near_vals = hgrid[0, (ray_x[0] < 2.8) & (unc[0] < 0.9)]
    ledge_vals = hgrid[0, (ray_x[0] > 3.2) & (unc[0] < 0.9)]
    assert float(ledge_vals.mean()) < float(near_vals.mean()) - 0.03


@pytest.mark.gpu
def test_unified_cpu_obs_and_trajectory_match_warp(tmp_path):
    """Plan 8 Task 2 stop point: live drop-down AND step-up jumps agree < 2 cm CPU vs Warp."""
    import mujoco
    import onnxruntime as ort
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
    from dogbird_training.sim2sim import CpuJumpRunner
    from dogbird_training.tasks.stand_jump import stand_jump_rl_cfg, stand_jump_unified_env_cfg
    from dogbird_training.terrains import GapDropTerrainCfg, StepUpLedgeTerrainCfg

    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    drop_onnx = data_dir / "logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx"
    stepup_candidates = sorted(
        (data_dir / "logs/rsl_rl/go2_step_up").glob("**/policy.onnx"),
        key=lambda p: p.stat().st_mtime,
    )
    if not stepup_candidates:
        stepup_candidates = sorted(
            (data_dir / "logs/rsl_rl/go2_stand_jump_unified").glob("**/policy.onnx"),
            key=lambda p: p.stat().st_mtime,
        )
    if not stepup_candidates or not drop_onnx.is_file():
        pytest.skip("Required drop-down or step-up policy.onnx not trained yet")
    stepup_onnx = stepup_candidates[-1]

    for mode_name, sub_terrain, target_xyz, base_dx in (
        (
            "drop_down",
            GapDropTerrainCfg(
                gap_width_range=(0.45, 0.45),
                drop_range=(0.25, 0.25),
                roughness_range=(0.02, 0.02),
                takeoff_roughness_range=(0.015, 0.015),
                rubble_patch_size=(1.8, 1.8),
                takeoff_rubble_patch_size=(1.8, 1.8),
            ),
            (3.0 + 0.45 + 0.40, 2.0, -0.25),
            0.155,
        ),
        (
            "step_up",
            StepUpLedgeTerrainCfg(
                rise_range=(0.20, 0.20),
                gap_width_range=(0.0, 0.0),
                roughness_range=(0.02, 0.02),
                takeoff_roughness_range=(0.015, 0.015),
                rubble_patch_size=(1.8, 1.8),
                takeoff_rubble_patch_size=(1.8, 1.8),
            ),
            (3.0 + 0.42, 2.0, 0.20),
            0.12,
        ),
    ):
        onnx = drop_onnx if mode_name == "drop_down" else stepup_onnx
        cfg = stand_jump_unified_env_cfg(play=True)
        cfg.scene.num_envs = 1
        cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            size=(8.0, 4.0),
            num_rows=1,
            num_cols=1,
            border_width=2.0,
            curriculum=False,
            seed=0,
            sub_terrains={"patch_0": sub_terrain},
        )
        for dr_key in ("foot_friction", "encoder_bias", "base_com"):
            cfg.events.pop(dr_key, None)
        cfg.events["reset_base"].params["pose_range"] = {
            "x": (base_dx, base_dx),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        cfg.commands["jump"].hold_time_range = (0.2, 0.2)
        past = target_xyz[0] - (3.45 if mode_name == "drop_down" else 3.0)
        cfg.commands["jump"].target_past_edge_range = (past, past)
        cfg.commands["jump"].target_lateral_range = (0.0, 0.0)
        cfg.commands["jump"].target_yaw_range = (0.0, 0.0)

        env = ManagerBasedRlEnv(cfg, device="cuda")
        try:
            obs_td, _ = env.reset()
            origin = env.scene.env_origins[0].cpu().numpy().astype(np.float64)
            m_w = env.sim.mj_model
            t_bid = mujoco.mj_name2id(m_w, mujoco.mjtObj.mjOBJ_BODY, "terrain")
            shift = np.array([2.5, 2.0, 0.0]) - origin
            spec = mujoco.MjSpec()
            spec.modelname = f"unified_parity_{mode_name}"
            tb = spec.worldbody.add_body(name="terrain")
            for g in range(m_w.ngeom):
                if m_w.geom_bodyid[g] == t_bid and m_w.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                    tb.add_geom(
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=m_w.geom_size[g].tolist(),
                        pos=(m_w.geom_pos[g] + shift).tolist(),
                        rgba=m_w.geom_rgba[g].tolist(),
                        group=0,
                    )
            scene_xml = tmp_path / f"unified_{mode_name}.xml"
            scene_xml.write_text(spec.to_xml())

            cpu = CpuJumpRunner(scene_xml, onnx)
            cpu.reset(
                base_xy_offset=(base_dx, 0.0),
                yaw=0.0,
                hold_time=0.2,
                target_world=target_xyz,
                target_yaw=0.0,
                origin=(2.5, 2.0, 0.0),
            )
            sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            clip_act = float(stand_jump_rl_cfg().clip_actions)

            max_pos_err = 0.0
            steps_compared = 0
            for _ in range(70):
                obs_w = obs_td["actor"].cpu().numpy().astype(np.float32)
                act_w = np.clip(sess.run(None, {in_name: obs_w})[0], -clip_act, clip_act)
                obs_td, _, term, trunc, _ = env.step(torch.from_numpy(act_w).to(env.device))
                cpu.step()
                if bool(term[0]) or bool(trunc[0]):
                    break
                pos_w = env.scene["robot"].data.root_link_pos_w[0].cpu().numpy() - origin
                pos_c = cpu.data.qpos[:3] - np.array([2.5, 2.0, 0.0])
                max_pos_err = max(max_pos_err, float(np.linalg.norm(pos_w - pos_c)))
                steps_compared += 1

            assert steps_compared >= 20, f"{mode_name}: terminated too early ({steps_compared} steps)"
            assert max_pos_err < 0.02, f"{mode_name}: CPU vs Warp diverged by {max_pos_err * 100:.2f} cm (> 2 cm)"
        finally:
            env.close()
