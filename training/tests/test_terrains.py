import mujoco, numpy as np, pytest
from dogbird_training.terrains import GapDropTerrainCfg
from helpers import height_at

def build(cfg, difficulty, seed=0):
    spec = mujoco.MjSpec(); spec.worldbody.add_body(name="terrain")
    out = cfg.function(difficulty, spec, np.random.default_rng(seed))
    return out, spec.compile()

def test_gap_width_at_difficulty_extremes():
    cfg = GapDropTerrainCfg()
    for diff, w in ((0.0, 0.10), (1.0, 0.80)):
        _, m = build(cfg, diff)
        y = cfg.size[1] / 2
        assert height_at(m, cfg.takeoff_length - 0.01, y) == pytest.approx(0.0, abs=1e-6)
        assert height_at(m, cfg.takeoff_length + w / 2, y) == pytest.approx(-cfg.pit_depth, abs=1e-6)
        assert height_at(m, cfg.takeoff_length + w + 0.05, y) < 0.0

def test_landing_heights_within_roughness_band():
    cfg = GapDropTerrainCfg()
    _, m = build(cfg, 1.0, seed=3)
    drop, r = cfg.drop_range[1], cfg.roughness_range[1]
    start = cfg.takeoff_length + cfg.gap_width_range[1]
    for x in np.arange(start + 0.05, cfg.size[0] - 0.05, cfg.foothold_cell):
        for y in np.arange(0.05, cfg.size[1] - 0.05, cfg.foothold_cell):
            z = height_at(m, x, y)
            assert -drop - r - 1e-6 <= z <= -drop + r + 1e-6

def test_flat_landing_at_zero_roughness():
    cfg = GapDropTerrainCfg(roughness_range=(0.0, 0.0))
    _, m = build(cfg, 0.5)
    drop = float(np.interp(0.5, [0, 1], cfg.drop_range))
    # Probe a cell's middle: a ray straight down an exact shared corner of four boxes can slip
    # through the floating-point crack between them.
    half = cfg.foothold_cell / 2
    x = cfg.takeoff_length + float(np.interp(0.5, [0, 1], cfg.gap_width_range)) + 1.0 + half
    assert height_at(m, x, cfg.size[1] / 2 + half) == pytest.approx(-drop, abs=1e-6)

def test_same_seed_same_terrain():
    cfg = GapDropTerrainCfg()
    _, a = build(cfg, 0.7, seed=11); _, b = build(cfg, 0.7, seed=11)
    np.testing.assert_array_equal(a.geom_pos, b.geom_pos)
    np.testing.assert_array_equal(a.geom_size, b.geom_size)

def test_origin_on_takeoff_platform():
    cfg = GapDropTerrainCfg()
    out, _ = build(cfg, 0.3)
    np.testing.assert_allclose(out.origin, [cfg.takeoff_length - 0.5, cfg.size[1] / 2, 0.0])

def test_far_lip_raises_landing_near_edge():
    cfg = GapDropTerrainCfg(far_lip_height=0.10, drop_range=(0.25, 0.25), roughness_range=(0.0, 0.0))
    _, m = build(cfg, 0.0)
    x = cfg.takeoff_length + cfg.gap_width_range[0] + 0.02
    assert height_at(m, x, cfg.size[1] / 2) == pytest.approx(-0.25 + 0.10, abs=1e-6)

def test_rejects_landing_band_reaching_takeoff_height():
    cfg = GapDropTerrainCfg(drop_range=(0.05, 0.05), roughness_range=(0.06, 0.06))
    with pytest.raises(ValueError, match="landing band"):
        build(cfg, 0.0)

def test_rejects_gap_leaving_no_landing():
    cfg = GapDropTerrainCfg(gap_width_range=(6.0, 6.0))
    with pytest.raises(ValueError, match="no landing"):
        build(cfg, 0.0)

# Shape budget: 10 cm cells (~1,680 boxes per patch, ~11k in the 6-row strip) capped training at
# 512 envs and made MuJoCo Warp's ray-cast sensor crash intermittently (illegal memory access).
# 20 cm cells (422-502 boxes per patch, by difficulty) reached 1024 envs and never crashed in
# 13 runs. The budget is that tested configuration plus a small margin.
# See training/experiments/gpu_memory/README.md.
MAX_GEOMS_PER_PATCH = 520

def test_default_landing_cell_is_20cm():
    assert GapDropTerrainCfg().foothold_cell == 0.20

def test_hardest_patch_stays_within_shape_budget():
    cfg = GapDropTerrainCfg()
    for difficulty in (0.0, 1.0):  # narrowest gap = longest landing = most boxes
        out, _ = build(cfg, difficulty)
        assert len(out.geometries) <= MAX_GEOMS_PER_PATCH, (difficulty, len(out.geometries))


# --- Plan 2: flat landings, random drop, far-edge marker, guards ---

def test_flat_landing_is_one_box():
    cfg = GapDropTerrainCfg(roughness_range=(0.0, 0.0))
    for difficulty in (0.0, 0.5, 1.0):
        out, m = build(cfg, difficulty)
        assert len(out.geometries) == 3, difficulty  # take-off, pit floor, landing
        drop = float(np.interp(difficulty, [0, 1], cfg.drop_range))
        w = float(np.interp(difficulty, [0, 1], cfg.gap_width_range))
        for x in (cfg.takeoff_length + w + 0.01, cfg.size[0] - 0.01):
            for y in (0.01, cfg.size[1] / 2, cfg.size[1] - 0.01):
                assert height_at(m, x, y) == pytest.approx(-drop, abs=1e-6)

def test_random_drop_independent_of_difficulty():
    cfg = GapDropTerrainCfg(roughness_range=(0.0, 0.0), drop_mode="random")
    drops = set()
    for seed in range(8):
        out, _ = build(cfg, 0.5, seed=seed)
        drop = -float(out.flat_patches["far_edge"][0, 2])
        assert cfg.drop_range[0] <= drop <= cfg.drop_range[1]
        drops.add(round(drop, 6))
    assert len(drops) > 1

def test_far_edge_patch_matches_geometry():
    cfg = GapDropTerrainCfg(roughness_range=(0.0, 0.0))
    for difficulty in (0.0, 0.4, 1.0):
        out, m = build(cfg, difficulty)
        edge = out.flat_patches["far_edge"]
        assert edge.shape == (1, 3)
        x, y, z = edge[0]
        w = float(np.interp(difficulty, [0, 1], cfg.gap_width_range))
        assert x == pytest.approx(cfg.takeoff_length + w)
        assert y == pytest.approx(cfg.size[1] / 2)
        assert height_at(m, x + 0.01, y) == pytest.approx(z, abs=1e-6)
        assert height_at(m, x - 0.01, y) == pytest.approx(-cfg.pit_depth, abs=1e-6)

def test_far_edge_declared_for_generator():
    # mjlab's generator keeps only flat patches the sub-terrain declares.
    assert "far_edge" in (GapDropTerrainCfg().flat_patch_sampling or {})

def test_far_lip_must_stay_below_takeoff():
    cfg = GapDropTerrainCfg(far_lip_height=0.10, drop_range=(0.10, 0.10), roughness_range=(0.0, 0.0))
    with pytest.raises(ValueError, match="lip"):
        build(cfg, 0.0)

def test_landing_long_enough_at_max_gap():
    cfg = GapDropTerrainCfg(gap_width_range=(1.0, 1.0), roughness_range=(0.0, 0.0))
    out, _ = build(cfg, 0.0)
    assert cfg.size[0] - out.flat_patches["far_edge"][0, 0] >= cfg.min_landing_length
    short = GapDropTerrainCfg(gap_width_range=(2.5, 2.5), roughness_range=(0.0, 0.0))
    with pytest.raises(ValueError, match="landing"):
        build(short, 0.0)

def test_random_drop_ceiling_grows_with_difficulty():
    cfg = GapDropTerrainCfg(roughness_range=(0.0, 0.0), drop_mode="random",
                            drop_range=(0.05, 0.40), random_drop_max_by_difficulty=(0.10, 0.40))
    easy = [-build(cfg, 0.0, seed=s)[0].flat_patches["far_edge"][0, 2] for s in range(30)]
    hard = [-build(cfg, 1.0, seed=s)[0].flat_patches["far_edge"][0, 2] for s in range(30)]
    assert min(easy) >= 0.05 and max(easy) <= 0.10
    assert max(hard) > 0.30 and max(hard) <= 0.40


# --- Plan 8: Step-up ledges & rough take-off platforms ---

def test_step_up_ledge_geometry_and_seam_overlap():
    from dogbird_training.terrains import StepUpLedgeTerrainCfg

    cfg = StepUpLedgeTerrainCfg(
        rise_range=(0.20, 0.25),
        gap_width_range=(0.0, 0.10),
        roughness_range=(0.02, 0.02),
        takeoff_roughness_range=(0.015, 0.015),
        rubble_patch_size=(1.8, 1.8),
        takeoff_rubble_patch_size=(1.8, 1.8),
    )
    out, m = build(cfg, 0.0, seed=7)
    edge = out.flat_patches["far_edge"][0]
    assert edge[0] == pytest.approx(cfg.takeoff_length)
    assert edge[1] == pytest.approx(cfg.size[1] / 2)
    assert edge[2] == pytest.approx(0.20)
    assert "far_edge" in (cfg.flat_patch_sampling or {})
    # Rough takeoff stays within +/- 0.015 m around z=0 and has no seam holes.
    for x in np.linspace(cfg.takeoff_length - 1.2, cfg.takeoff_length - 0.05, 10):
        z = height_at(m, x, cfg.size[1] / 2)
        assert -0.015 - 1e-6 <= z <= 0.015 + 1e-6
    # Rough upper ledge stays within 0.20 +/- 0.02 m and has no seam holes (including cell boundaries).
    for x in (cfg.takeoff_length + 0.20, cfg.takeoff_length + 0.40, cfg.takeoff_length + 0.65):
        z = height_at(m, x, cfg.size[1] / 2)
        assert 0.20 - 0.02 - 1e-6 <= z <= 0.20 + 0.02 + 1e-6
    # Budget stays well below MAX_GEOMS_PER_PATCH.
    assert len(out.geometries) <= 220


def test_gap_drop_rough_takeoff_patch():
    cfg = GapDropTerrainCfg(
        gap_width_range=(0.45, 0.45),
        drop_range=(0.25, 0.25),
        roughness_range=(0.02, 0.02),
        takeoff_roughness_range=(0.015, 0.015),
        rubble_patch_size=(1.8, 1.8),
        takeoff_rubble_patch_size=(1.8, 1.8),
    )
    out, m = build(cfg, 0.0, seed=5)
    zs = [
        height_at(m, x, y)
        for x in np.arange(cfg.takeoff_length - 1.5, cfg.takeoff_length - 0.05, 0.20)
        for y in np.arange(cfg.size[1] / 2 - 0.7, cfg.size[1] / 2 + 0.7, 0.20)
    ]
    assert all(-0.015 - 1e-6 <= z <= 0.015 + 1e-6 for z in zs)
    assert max(zs) - min(zs) > 0.005  # genuinely rough, not flat
    assert len(out.geometries) <= 220


# --- Plan 9: Narrow beams, run-up parkour gaps/hurdles, fall recovery ---

def test_narrow_beam_terrain_geometry_and_pit():
    from dogbird_training.terrains import NarrowBeamTerrainCfg

    cfg = NarrowBeamTerrainCfg(
        beam_length_range=(2.0, 3.0),
        beam_width_range=(0.40, 0.25),
        beam_roughness_range=(0.0, 0.02),
    )
    out, m = build(cfg, 1.0, seed=7)
    y_mid = cfg.size[1] / 2
    x_beam_mid = cfg.start_platform_length + 1.5
    # On the 25 cm beam centerline -> near z = 0
    z_on = height_at(m, x_beam_mid, y_mid)
    assert -0.02 - 1e-6 <= z_on <= 0.02 + 1e-6
    # Outside the 25 cm beam (+/- 0.20 m off centerline) -> pit floor
    assert height_at(m, x_beam_mid, y_mid + 0.20) == pytest.approx(-cfg.pit_depth, abs=1e-6)
    assert height_at(m, x_beam_mid, y_mid - 0.20) == pytest.approx(-cfg.pit_depth, abs=1e-6)
    # Start & end platforms at z = 0
    assert height_at(m, cfg.start_platform_length - 0.1, y_mid) == pytest.approx(0.0, abs=1e-6)
    assert height_at(m, cfg.start_platform_length + 3.0 + 0.2, y_mid) == pytest.approx(0.0, abs=1e-6)
    assert len(out.geometries) <= MAX_GEOMS_PER_PATCH


def test_runup_gap_terrain_dropdown_hurdle_and_stepup():
    from dogbird_training.terrains import RunUpGapTerrainCfg

    # 1. Drop-down with +0.14 m occluder hurdle lip
    cfg_hurdle = RunUpGapTerrainCfg(
        gap_width_range=(0.90, 0.90),
        delta_z_range=(-0.25, -0.25),
        delta_z_mode="difficulty",
        roughness_range=(0.02, 0.02),
        far_hurdle_height_range=(0.14, 0.14),
    )
    out_h, m_h = build(cfg_hurdle, 1.0, seed=3)
    y_mid = cfg_hurdle.size[1] / 2
    x_land = cfg_hurdle.runway_length + 0.90
    assert out_h.origin[0] <= cfg_hurdle.runway_length - 1.6
    # Gap pit
    assert height_at(m_h, cfg_hurdle.runway_length + 0.45, y_mid) == pytest.approx(-cfg_hurdle.pit_depth, abs=1e-6)
    # +0.14 m occluder lip right at x_land
    assert height_at(m_h, x_land + 0.05, y_mid) == pytest.approx(0.14, abs=1e-6)
    # Rough landing behind the occluder lip at -0.25 +/- 0.02
    z_land = height_at(m_h, x_land + 0.50, y_mid)
    assert -0.27 - 1e-6 <= z_land <= -0.23 + 1e-6
    assert len(out_h.geometries) <= MAX_GEOMS_PER_PATCH

    # 2. High step-up (+0.35 m) without hurdle
    cfg_step = RunUpGapTerrainCfg(
        gap_width_range=(0.20, 0.20),
        delta_z_range=(0.35, 0.35),
        delta_z_mode="difficulty",
        roughness_range=(0.02, 0.02),
        far_hurdle_height_range=(0.0, 0.0),
    )
    out_s, m_s = build(cfg_step, 1.0, seed=4)
    z_up = height_at(m_s, cfg_step.runway_length + 0.20 + 0.50, y_mid)
    assert 0.33 - 1e-6 <= z_up <= 0.37 + 1e-6
    assert out_s.flat_patches["far_edge"][0, 2] == pytest.approx(0.35)


def test_fall_recovery_terrain_geometry():
    from dogbird_training.terrains import FallRecoveryTerrainCfg

    cfg = FallRecoveryTerrainCfg(roughness_range=(0.0, 0.05))
    out, m = build(cfg, 1.0, seed=9)
    cx, cy = cfg.size[0] / 2, cfg.size[1] / 2
    zs = [
        height_at(m, cx + dx, cy + dy)
        for dx in np.linspace(-0.9, 0.9, 7)
        for dy in np.linspace(-0.9, 0.9, 7)
    ]
    assert all(-0.05 - 1e-6 <= z <= 0.05 + 1e-6 for z in zs)
    assert max(zs) - min(zs) > 0.01
    assert len(out.geometries) <= 200

