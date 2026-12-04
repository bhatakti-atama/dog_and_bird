import numpy as np, pytest
from dogbird_training.physics_parity import (
    drop_settle,
    edge_strike_window,
    scene_for_edge_strike,
    scene_with_landing,
)

@pytest.mark.gpu
@pytest.mark.parametrize("seed,difficulty", [(0, 0.0), (1, 0.5), (2, 1.0)])
def test_warp_matches_cpu_on_landing(seed, difficulty):
    xml = scene_with_landing(seed, difficulty)
    cpu = drop_settle(xml, "cpu", steps=1000)
    warp = drop_settle(xml, "warp", steps=1000)
    assert np.linalg.norm(cpu - warp) < 0.02   # settled base within 2 cm
    assert cpu[2] > -0.5                        # landed on the patch, not in the pit


@pytest.mark.gpu
@pytest.mark.parametrize("difficulty", [0.5, 1.0])
def test_edge_strike_short_window_parity(difficulty):
    """Plan 3 Task 2: controlled single-strike edge contact agrees within 2 cm over 0.25 s."""
    xml = scene_for_edge_strike(seed=0, difficulty=difficulty)
    cpu_traj, cpu_contacts = edge_strike_window(xml, "cpu", vx=1.5, steps=50)
    warp_traj, warp_contacts = edge_strike_window(xml, "warp", vx=1.5, steps=50)
    assert cpu_contacts >= 5, f"Expected real edge contact on CPU, got {cpu_contacts} steps"
    assert warp_contacts >= 5, f"Expected real edge contact on Warp, got {warp_contacts} steps"
    max_err = float(np.max(np.linalg.norm(cpu_traj - warp_traj, axis=1)))
    assert max_err < 0.02, f"Edge-strike CPU vs Warp diverged by {max_err * 100:.2f} cm (> 2 cm stop point)"


@pytest.mark.gpu
def test_rough_landing_live_jump_cpu_matches_warp(tmp_path):
    """Plan 5 Task 2 stop point: live jump onto 20 cm rough landing agrees < 2 cm between CPU and Warp."""
    import os
    from dataclasses import replace
    from pathlib import Path
    import onnxruntime as ort
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
    from dogbird_training.scene_export import export_gap_scene
    from dogbird_training.sim2sim import CpuJumpRunner
    from dogbird_training.tasks.stand_jump import stand_jump_env_cfg, stand_jump_rl_cfg, stand_jump_terrain

    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    onnx = data_dir / "logs/rsl_rl/go2_stand_jump/gap_v4/2026-11-29_18-23-24_seg0/policy.onnx"
    if not onnx.exists():
        pytest.skip("gap_v4 policy.onnx not present")

    w, drop, rough = 0.50, 0.25, 0.06
    cfg = stand_jump_env_cfg(play=True)
    cfg.scene.num_envs = 1
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 4.0),
        num_rows=1,
        num_cols=1,
        border_width=2.0,
        curriculum=False,
        seed=0,
        sub_terrains={
            "gap_0": replace(
                stand_jump_terrain(),
                gap_width_range=(w, w),
                drop_range=(drop, drop),
                roughness_range=(rough, rough),
                drop_mode="difficulty",
                random_drop_max_by_difficulty=None,
            )
        },
    )
    for dr_key in ("foot_friction", "encoder_bias", "base_com"):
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
        import mujoco

        obs_td, _ = env.reset()
        origin = env.scene.env_origins[0].cpu().numpy().astype(np.float64)
        # Export the EXACT terrain boxes from Warp's compiled MjModel into a standalone MJCF
        # shifted to local origin (2.5, 2.0, 0.0) so CPU and Warp see bit-identical rubble boxes.
        m_w = env.sim.mj_model
        t_bid = mujoco.mj_name2id(m_w, mujoco.mjtObj.mjOBJ_BODY, "terrain")
        shift = np.array([2.5, 2.0, 0.0]) - origin
        spec = mujoco.MjSpec()
        spec.modelname = "rough_parity"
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
        scene_xml = tmp_path / "rough_050_exact.xml"
        scene_xml.write_text(spec.to_xml())

        cpu = CpuJumpRunner(scene_xml, onnx)
        cpu.reset(
            base_xy_offset=(0.205, 0.0),
            yaw=0.0,
            hold_time=0.2,
            target_world=(3.0 + w + 0.45, 2.0, -drop),
            target_yaw=0.0,
            origin=(2.5, 2.0, 0.0),
        )
        sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        clip_act = float(stand_jump_rl_cfg().clip_actions)

        max_pos_err = 0.0
        steps_compared = 0
        for _ in range(70):  # 1.4 s: hold + takeoff + flight + rough touchdown
            obs_w = obs_td["actor"].cpu().numpy().astype(np.float32)
            act_w = np.clip(sess.run(None, {in_name: obs_w})[0], -clip_act, clip_act)
            obs_td, _, term, trunc, _ = env.step(torch.from_numpy(act_w).to(env.device))
            cpu.step()
            # Stop BEFORE comparing if Warp auto-reset the env on termination.
            if bool(term[0]) or bool(trunc[0]):
                break

            pos_w = env.scene["robot"].data.root_link_pos_w[0].cpu().numpy() - origin
            pos_c = cpu.data.qpos[:3] - np.array([2.5, 2.0, 0.0])
            max_pos_err = max(max_pos_err, float(np.linalg.norm(pos_w - pos_c)))
            steps_compared += 1

        assert steps_compared >= 20, f"Terminated too early ({steps_compared} steps)"
        assert max_pos_err < 0.02, f"Rough-landing CPU vs Warp diverged by {max_pos_err * 100:.2f} cm (> 2 cm stop point)"
    finally:
        env.close()


@pytest.mark.gpu
@pytest.mark.parametrize("seed,rise", [(0, 0.20), (1, 0.25)])
def test_step_up_and_rough_takeoff_parity(seed, rise):
    """Plan 8 Task 1 stop point: dropping Go2 onto a rough step-up ledge agrees < 2 cm CPU vs Warp."""
    from dogbird_training.physics_parity import scene_with_step_up_ledge

    xml = scene_with_step_up_ledge(seed=seed, rise=rise, roughness=0.02, takeoff_roughness=0.015)
    cpu = drop_settle(xml, "cpu", steps=1000)
    warp = drop_settle(xml, "warp", steps=1000)
    err = float(np.linalg.norm(cpu - warp))
    assert err < 0.02, f"Step-up CPU vs Warp diverged by {err * 100:.2f} cm (> 2 cm stop point)"
    assert cpu[2] > rise + 0.10  # settled on top of the elevated ledge
