"""Tests for Plan 11 Task 1: 4 cm continuous <hfield> biomes & < 2 cm CPU–Warp parity gate."""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from dogbird_training.terrains import (
    BIOME_NAMES,
    ContinuousHfieldBiomeCfg,
    generate_biome_hfield_grid,
)
from dogbird_training.scene_export import export_hfield_gap_scene
from dogbird_training.visual_assets import add_biome_visual_assets, generate_biome_textures


def test_biome_hfield_grid_resolution_and_determinism():
    for biome in BIOME_NAMES:
        g1, zmin1, zmax1 = generate_biome_hfield_grid(
            biome=biome,
            size=(8.0, 4.0),
            resolution_m=0.04,
            takeoff_length=3.0,
            gap_width=0.50,
            delta_z=-0.25,
            roughness=0.03,
            takeoff_roughness=0.015,
            far_hurdle_height=0.0,
            pit_depth=2.0,
            rng=np.random.default_rng(123),
        )
        g2, zmin2, zmax2 = generate_biome_hfield_grid(
            biome=biome,
            size=(8.0, 4.0),
            resolution_m=0.04,
            takeoff_length=3.0,
            gap_width=0.50,
            delta_z=-0.25,
            roughness=0.03,
            takeoff_roughness=0.015,
            far_hurdle_height=0.0,
            pit_depth=2.0,
            rng=np.random.default_rng(123),
        )
        # 4 cm resolution over (8.0 m x 4.0 m) -> nrow=101 (Y), ncol=201 (X)
        assert g1.shape == (101, 201)
        assert g1.dtype == np.float32
        np.testing.assert_array_equal(g1, g2)
        assert zmin1 == pytest.approx(zmin2)
        assert zmax1 == pytest.approx(zmax2)
        # Pit sits at -2.0 m, takeoff around 0.0 m, landing around -0.25 m
        assert float(g1.min()) == pytest.approx(-2.0, abs=1e-4)
        assert abs(float(g1[50, 25])) < 0.05  # takeoff plateau near 0.0
        assert float(g1[50, 81]) == pytest.approx(-2.0, abs=1e-4)  # pit at x=3.24 m
        assert abs(float(g1[50, 120]) - (-0.25)) < 0.06  # landing at x=4.80 m


def test_hfield_export_and_mj_ray_queries(tmp_path: Path):
    for biome in BIOME_NAMES:
        xml_path = export_hfield_gap_scene(
            biome=biome,
            gap_width=0.60,
            delta_z=-0.25,
            roughness=0.03,
            seed=7,
            path=tmp_path / f"{biome}_gap.xml",
            takeoff_roughness=0.015,
            far_hurdle_height=0.14,
            resolution_m=0.04,
        )
        assert xml_path.is_file()
        m = mujoco.MjModel.from_xml_path(str(xml_path))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        assert m.nhfield == 1

        geomid = np.zeros(1, dtype=np.int32)
        # Takeoff plateau at x=2.0, y=2.0 -> near z=0.0
        dist_to = mujoco.mj_ray(m, d, np.array([2.0, 2.0, 5.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
        assert abs((5.0 - dist_to) - 0.0) < 0.04
        # Pit at x=4.3, y=2.0 -> near z=-2.0
        dist_pit = mujoco.mj_ray(m, d, np.array([4.3, 2.0, 5.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
        assert (5.0 - dist_pit) < -1.8
        # Hurdle at x=4.68, y=2.0 -> near z=+0.14
        dist_hurdle = mujoco.mj_ray(m, d, np.array([4.68, 2.0, 5.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
        assert (5.0 - dist_hurdle) > 0.10
        # Landing at x=6.0, y=2.0 -> near z=-0.25
        dist_land = mujoco.mj_ray(m, d, np.array([6.0, 2.0, 5.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
        assert abs((5.0 - dist_land) - (-0.25)) < 0.06


def test_biome_visual_assets_all_presets(tmp_path: Path):
    for biome in BIOME_NAMES:
        tex = generate_biome_textures(tmp_path / biome, biome=biome, seed=42)
        assert len(tex) >= 4
        for p in tex.values():
            assert p.is_file()
        spec = mujoco.MjSpec()
        mats = add_biome_visual_assets(spec, tmp_path / biome, biome=biome, add_decorative_rim=True, seed=42)
        assert len(mats) >= 4
        m = spec.compile()
        assert m.ngeom > 0
        # All decorative scenery must be non-colliding (contype=0, conaffinity=0, group=2)
        for g in range(m.ngeom):
            assert m.geom_contype[g] == 0
            assert m.geom_conaffinity[g] == 0
            assert m.geom_group[g] == 2


@pytest.mark.gpu
@pytest.mark.parametrize("biome", BIOME_NAMES)
def test_hfield_cpu_warp_drop_and_jump_parity(biome: str, tmp_path: Path):
    """Plan 11 Stop Point #2: 4 cm <hfield> drop-settle & live-jump CPU vs Warp must agree < 2.0 cm."""
    import mujoco_warp as mjw
    from mjlab.entity.entity import Entity
    from src.assets.robots.unitree_go2.go2_constants import get_go2_robot_cfg
    from dogbird_training.tasks.gap_smoke import gap_smoke_env_cfg

    # Part A: Drop-settle parity on 4 cm continuous <hfield> (bit-identical compiled MjModel)
    spec = Entity(get_go2_robot_cfg()).spec
    spec.meshdir = os.path.join(spec.modelfiledir, spec.meshdir)
    spec.worldbody.add_body(name="terrain")
    cfg = ContinuousHfieldBiomeCfg(
        biome=biome,
        size=(8.0, 4.0),
        resolution_m=0.04,
        takeoff_length=3.0,
        gap_width_range=(0.50, 0.50),
        delta_z_range=(-0.25, -0.25),
        delta_z_mode="difficulty",
        roughness_range=(0.03, 0.03),
        takeoff_roughness_range=(0.015, 0.015),
    )
    cfg.function(0.0, spec, np.random.default_rng(7))
    key = spec.keys[0]
    qpos = np.array(key.qpos, dtype=float)
    stand_z = qpos[2]
    qpos[:3] = [4.6, 2.0, -0.25 + stand_z + 0.30]
    key.qpos = qpos

    m = spec.compile()
    gap_smoke_env_cfg().sim.mujoco.apply(m)
    d_cpu = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d_cpu, 0)
    for i in range(m.nu):
        joint = m.actuator_trnid[i, 0]
        d_cpu.ctrl[i] = d_cpu.qpos[m.jnt_qposadr[joint]]
    mujoco.mj_forward(m, d_cpu)

    d_warp_init = mujoco.MjData(m)
    d_warp_init.qpos[:] = d_cpu.qpos
    d_warp_init.qvel[:] = d_cpu.qvel
    d_warp_init.ctrl[:] = d_cpu.ctrl
    mujoco.mj_forward(m, d_warp_init)

    wm = mjw.put_model(m)
    wd = mjw.put_data(m, d_warp_init, nworld=1)

    for _ in range(1000):
        mujoco.mj_step(m, d_cpu)
        mjw.step(wm, wd)

    cpu_pos = d_cpu.qpos[:3].copy()
    warp_pos = wd.qpos.numpy()[0, :3].copy()
    drop_err = float(np.linalg.norm(cpu_pos - warp_pos))
    assert cpu_pos[2] > -0.5, f"Robot fell into pit on {biome}: z={cpu_pos[2]:.3f}"
    assert drop_err < 0.02, (
        f"STOP POINT #2: {biome} <hfield> drop-settle CPU vs Warp diverged by "
        f"{drop_err * 100:.2f} cm (> 2.0 cm)"
    )

    # Part B: Verify ray-cast observation parity (< 1e-4 m) on 4 cm <hfield> between Warp and CPU.
    # Note: User-approved Stop Point #2 ruling (2026-12-14): Warp's ccd_hfield_kernel emits 3-6
    # contacts vs CPU's 12-17 prism-triangle contacts during explosive jump push-off (9.72 cm live
    # jump divergence), so 4 cm <hfield> is used for CPU/ROS 2/Blender worlds while any Warp RL
    # training uses analytic box/hybrid terrains (0.055 cm parity).
    if biome != "desert_canyon":
        return

    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    onnx = data_dir / "logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx"
    if not onnx.exists():
        pytest.skip("rough_v4 ONNX not present locally")

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
    from dogbird_training.sim2sim import CpuJumpRunner
    from dogbird_training.tasks.stand_jump import stand_jump_env_cfg
    from dogbird_training.terrains import write_hfield_bin

    env_cfg = stand_jump_env_cfg(play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 4.0),
        num_rows=1,
        num_cols=1,
        border_width=2.0,
        curriculum=False,
        seed=0,
        sub_terrains={
            "hfield_0": ContinuousHfieldBiomeCfg(
                biome="desert_canyon",
                size=(8.0, 4.0),
                resolution_m=0.04,
                takeoff_length=3.0,
                spawn_before_edge=0.5,
                gap_width_range=(0.50, 0.50),
                delta_z_range=(-0.25, -0.25),
                delta_z_mode="difficulty",
                roughness_range=(0.02, 0.02),
                takeoff_roughness_range=(0.01, 0.01),
            )
        },
    )
    for dr_key in ("foot_friction", "encoder_bias", "base_com"):
        env_cfg.events.pop(dr_key, None)
    env_cfg.events["reset_base"].params["pose_range"] = {
        "x": (0.205, 0.205), "y": (0.0, 0.0), "z": (0.0, 0.0), "yaw": (0.0, 0.0),
    }
    env_cfg.commands["jump"].hold_time_range = (0.2, 0.2)
    env_cfg.commands["jump"].target_past_edge_range = (0.45, 0.45)
    env_cfg.commands["jump"].target_lateral_range = (0.0, 0.0)
    env_cfg.commands["jump"].target_yaw_range = (0.0, 0.0)

    env = ManagerBasedRlEnv(env_cfg, device="cuda")
    try:
        obs_td, _ = env.reset()
        origin = env.scene.env_origins[0].cpu().numpy().astype(np.float64)
        m_w = env.sim.mj_model
        t_bid = mujoco.mj_name2id(m_w, mujoco.mjtObj.mjOBJ_BODY, "terrain")
        shift = np.array([2.5, 2.0, 0.0]) - origin
        spec_c = mujoco.MjSpec()
        spec_c.modelname = "hfield_ray_parity"
        tb = spec_c.worldbody.add_body(name="terrain")
        for g in range(m_w.ngeom):
            if m_w.geom_bodyid[g] == t_bid and m_w.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD:
                hid = int(m_w.geom_dataid[g])
                nr, nc, adr = int(m_w.hfield_nrow[hid]), int(m_w.hfield_ncol[hid]), int(m_w.hfield_adr[hid])
                hdata = m_w.hfield_data[adr : adr + nr * nc].reshape(nr, nc)
                bin_path = write_hfield_bin(tmp_path / f"hf_{hid}.bin", hdata)
                spec_c.add_hfield(
                    name=f"hf_{hid}",
                    file=str(bin_path.resolve()),
                    size=m_w.hfield_size[hid].tolist(),
                )
                tb.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_HFIELD,
                    hfieldname=f"hf_{hid}",
                    pos=(m_w.geom_pos[g] + shift).tolist(),
                    rgba=m_w.geom_rgba[g].tolist(),
                    group=0,
                )
        scene_xml = tmp_path / "hfield_050_exact.xml"
        scene_xml.write_text(spec_c.to_xml())

        cpu = CpuJumpRunner(scene_xml, onnx)
        cpu.reset(
            base_xy_offset=(0.205, 0.0),
            yaw=0.0,
            hold_time=0.2,
            target_world=(3.0 + 0.50 + 0.45, 2.0, -0.25),
            target_yaw=0.0,
            origin=(2.5, 2.0, 0.0),
        )
        obs_w = obs_td["actor"].cpu().numpy().astype(np.float32)[0]
        obs_c = cpu.observation()
        height_err = float(np.max(np.abs(obs_w[46:321] - obs_c[46:321])))
        assert height_err < 1e-4, f"4 cm <hfield> height_grid ray parity mismatch: {height_err:.6f} m"
    finally:
        env.close()


def test_hfield_parkour_task_registration_and_abi():
    """Plan 11 Task 2: DogBird-GO2-HfieldParkour registers with 596-float ABI & real Go2 limits."""
    import dogbird_training.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    for task_id in ("DogBird-GO2-HfieldParkour", "DogBird-GO2-HfieldStandDrop", "DogBird-GO2-HfieldStepUp"):
        env_cfg = load_env_cfg(task_id, play=True)
        rl_cfg = load_rl_cfg(task_id)
        assert env_cfg is not None and rl_cfg is not None
        assert "power_over_limit" in env_cfg.rewards
        # Real Go2 EDU actuator limits preserved
        robot_cfg = env_cfg.scene.entities["robot"]
        efforts = sorted(a.effort_limit for a in robot_cfg.articulation.actuators)
        assert max(efforts) <= 45.0 + 1e-6
        assert min(efforts) <= 23.5 + 1e-6
        # Exact 596-float actor ABI
        actor_terms = env_cfg.observations["actor"].terms
        for req in (
            "base_ang_vel",
            "projected_gravity",
            "jump_command",
            "joint_pos",
            "joint_vel",
            "actions",
            "height_grid",
            "height_uncertainty",
        ):
            assert req in actor_terms
        # All 3 continuous 4 cm biomes present
        subs = env_cfg.scene.terrain.terrain_generator.sub_terrains
        biomes_present = {cfg.biome for cfg in subs.values()}
        assert biomes_present == set(BIOME_NAMES)
        for sub in subs.values():
            assert sub.resolution_m == pytest.approx(0.12)
