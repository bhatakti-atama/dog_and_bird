"""The PIE baseline's failure-contact rule follows the spec: trunk or knee contact fails a jump."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "offshelf"))
from pie_gap_sweep import is_failure_contact_geom  # noqa: E402

def test_trunk_geoms_fail():
    for name in ("base1_collision", "base2_collision", "base3_collision", "FL_hip_collision"):
        assert is_failure_contact_geom(name), name

def test_knee_geoms_fail():
    for name in ("RR_thigh_collision", "FL_calf1_collision"):
        assert is_failure_contact_geom(name), name

def test_lower_shank_and_feet_do_not_fail():
    for name in ("FL_calf2_collision", "RR_foot_collision", "", "terrain_box"):
        assert not is_failure_contact_geom(name), name
