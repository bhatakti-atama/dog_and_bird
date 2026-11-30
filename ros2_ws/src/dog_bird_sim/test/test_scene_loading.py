"""Verify Stage 1 combined Dog + Bird + Gap MuJoCo scene compiles and respects Go2 limits."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "training"))

from dogbird_training.robot_config import DEFAULT_ROBOT_CONFIG, group_for_joint, load_robot_config  # noqa: E402

SCENE_XML = Path(__file__).resolve().parents[1] / "scenes" / "stage1_gap_050.xml"


def test_stage1_scene_compiles_with_both_robots_and_cameras():
    assert SCENE_XML.is_file(), f"Missing generated scene {SCENE_XML}"
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))

    for bname in ("dog/base_link", "bird/base_link", "terrain"):
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname) >= 0, f"missing body {bname}"

    for cname in ("dog/front_rgb", "dog/depth_d435i", "bird/gimbal_rgb", "bird/stereo_depth"):
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cname) >= 0, f"missing camera {cname}"

    for aname in ("bird/thrust1", "bird/thrust2", "bird/thrust3", "bird/thrust4"):
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        assert aid >= 0, f"missing actuator {aname}"
        assert tuple(m.actuator_ctrlrange[aid]) == (0.0, 13.0)


def test_stage1_scene_go2_joint_ranges_within_config():
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    checked = 0
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if not name.startswith("dog/"):
            continue
        group = group_for_joint(name.removeprefix("dog/"))
        if group is None:
            continue
        lo, hi = (math.radians(v) for v in cfg.joints[group].range_deg)
        assert m.jnt_range[j][0] >= lo - 1e-6 and m.jnt_range[j][1] <= hi + 1e-6, name
        checked += 1
    assert checked == 12
