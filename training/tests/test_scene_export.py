import mujoco, pytest
from dogbird_training.scene_export import export_gap_scene, export_sweep
from helpers import height_at

def test_exported_scene_has_gap_where_expected(tmp_path):
    p = export_gap_scene(0.50, 0.25, 0.0, seed=0, path=tmp_path / "s.xml")
    m = mujoco.MjModel.from_xml_path(str(p))
    takeoff = 3.0  # GapDropTerrainCfg default takeoff_length
    assert height_at(m, takeoff - 0.01, 2.0) == pytest.approx(0.0, abs=1e-6)
    assert height_at(m, takeoff + 0.25, 2.0) == pytest.approx(-2.0, abs=1e-6)
    # Probe a landing cell's middle (y = 2.1): y = 2.0 is a seam between two 20 cm cells, where a
    # ray straight down can slip through the floating-point crack.
    assert height_at(m, takeoff + 0.60, 2.1) == pytest.approx(-0.25, abs=1e-6)

def test_sweep_grid(tmp_path):
    paths = export_sweep(tmp_path)
    assert len(paths) == 40  # 10 widths (0.10 ... 1.00 m) x 4 drops
    assert (tmp_path / "gap_w0.10_d0.05.xml") in paths
    assert (tmp_path / "gap_w1.00_d0.40.xml") in paths
