import mujoco, numpy as np, pytest
from dogbird_training.terrains import GapDropTerrainCfg

def build(cfg, difficulty, seed=0):
    spec = mujoco.MjSpec(); spec.worldbody.add_body(name="terrain")
    out = cfg.function(difficulty, spec, np.random.default_rng(seed))
    return out, spec.compile()

def height_at(model, x, y):
    data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    geomid = np.array([-1], dtype=np.int32)
    d = mujoco.mj_ray(model, data, np.array([x, y, 5.0]), np.array([0, 0, -1.0]),
                      None, 1, -1, geomid)
    return 5.0 - d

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
    x = cfg.takeoff_length + float(np.interp(0.5, [0, 1], cfg.gap_width_range)) + 1.0
    assert height_at(m, x, cfg.size[1] / 2) == pytest.approx(-drop, abs=1e-6)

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
    cfg = GapDropTerrainCfg(far_lip_height=0.10, roughness_range=(0.0, 0.0))
    _, m = build(cfg, 0.0)
    x = cfg.takeoff_length + cfg.gap_width_range[0] + 0.02
    assert height_at(m, x, cfg.size[1] / 2) == pytest.approx(-cfg.drop_range[0] + 0.10, abs=1e-6)

def test_rejects_landing_band_reaching_takeoff_height():
    cfg = GapDropTerrainCfg(drop_range=(0.05, 0.05), roughness_range=(0.06, 0.06))
    with pytest.raises(ValueError, match="landing band"):
        build(cfg, 0.0)

def test_rejects_gap_leaving_no_landing():
    cfg = GapDropTerrainCfg(gap_width_range=(6.0, 6.0))
    with pytest.raises(ValueError, match="no landing"):
        build(cfg, 0.0)
