"""Jump failure and success rules: one module shared by training, our evaluator, and the PIE sweep."""
import re

import mujoco

from dogbird_training.jump_rules import FAILURE_GEOM_PATTERN, format_reasons, is_failure_contact_geom


def test_trunk_geoms_fail():
    for name in ("base1_collision", "base2_collision", "base3_collision", "FL_hip_collision"):
        assert is_failure_contact_geom(name), name

def test_knee_geoms_fail():
    for name in ("RR_thigh_collision", "FL_calf1_collision"):
        assert is_failure_contact_geom(name), name

def test_lower_shank_and_feet_do_not_fail():
    for name in ("FL_calf2_collision", "RR_foot_collision", "", "terrain_box"):
        assert not is_failure_contact_geom(name), name

def test_pattern_and_function_agree():
    from mjlab.entity.entity import Entity
    from dogbird_training.robot import go2_entity_cfg
    model = Entity(go2_entity_cfg()).spec.compile()
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
    failing = [n for n in names if is_failure_contact_geom(n)]
    assert len(failing) >= 4 + 4 + 4  # at least the hips, thighs and upper calves
    for n in names:
        assert bool(re.fullmatch(FAILURE_GEOM_PATTERN, n)) == is_failure_contact_geom(n), n

def test_format_reasons():
    assert format_reasons({"success": 17, "body_contact": 3}) == "body_contact:3;success:17"
    assert format_reasons({}) == ""
