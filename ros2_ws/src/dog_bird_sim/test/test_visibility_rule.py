"""Task 1 (Plan 4a): Verify Stage 2 scene AprilTag texture, Go2 limits, visibility rule, and gap_v4 jumpability."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import mujoco

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from dogbird_training.robot_config import DEFAULT_ROBOT_CONFIG, group_for_joint, load_robot_config  # noqa: E402

SCENE_XML = Path(__file__).resolve().parents[1] / "scenes" / "stage2_gap_050.xml"
TAG_PNG = Path(__file__).resolve().parents[1] / "assets" / "apriltag" / "tag36h11_0.png"


def test_apriltag_texture_and_stage2_scene_exist():
    assert TAG_PNG.is_file(), f"Missing AprilTag texture {TAG_PNG}"
    assert SCENE_XML.is_file(), f"Missing Stage 2 scene {SCENE_XML}"
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "dog/apriltag") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "dog/lidar_l1") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "dog/depth_d435i") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "bird/gimbal_rgb") >= 0


def test_stage2_scene_go2_joint_ranges_within_config():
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


def test_dog_sees_near_edge_and_not_landing(tmp_path):
    from build_stage2_scene import build_stage2_scene, check_scene_visibility

    # 1. Occluded gap scene (far-side lip z_top=0.08 m) must pass visibility rule strictly.
    occluded_xml = build_stage2_scene(out_path=tmp_path / "occluded_gap_050.xml", gap_width=0.50, drop=0.40, occluder_lip_z_top=0.08)
    rep_occ = check_scene_visibility(occluded_xml, landing_z=-0.40)
    assert rep_occ.near_edge_lidar_hits >= 20, f"Near edge not visible to L1 LiDAR: {rep_occ}"
    assert rep_occ.landing_lidar_hits == 0, f"Visibility rule violated (L1 hit landing): {rep_occ}"
    assert rep_occ.landing_depth_hits == 0, f"Visibility rule violated (D435i hit landing): {rep_occ}"
    assert rep_occ.bird_landing_hits >= 50, f"Bird cannot see landing surface: {rep_occ}"

    # 2. Unoccluded flat gap scene (stage2_gap_050.xml for Plan 2 gap_v4) must be flagged by checker
    #    as having Dog sensor hits on the landing (proving the checker rejects non-occluded worlds).
    rep_flat = check_scene_visibility(SCENE_XML, landing_z=-0.15)
    assert rep_flat.near_edge_lidar_hits >= 20
    assert rep_flat.landing_lidar_hits > 0 or rep_flat.landing_depth_hits > 0
    assert rep_flat.bird_landing_hits >= 50


def test_stage3_rough_scene_passes_visibility_rule(tmp_path):
    from build_stage2_scene import check_scene_visibility
    from build_stage3_scene import build_stage3_scene

    # 1. Occluded rough scene passes strict blind-landing visibility rule (0 Dog L1 & D435i landing hits).
    occ_rough = build_stage3_scene(
        out_path=tmp_path / "stage3_occluded_rough.xml",
        gap_width=0.50,
        drop=0.40,
        roughness=0.06,
        occluder_lip_z_top=0.12,
        seed=3,
        require_blind_landing=True,
    )
    rep_occ = check_scene_visibility(occ_rough, landing_x_range=(4.56, 5.30), landing_z=-0.40, landing_z_tol=0.10)
    assert rep_occ.near_edge_lidar_hits >= 20
    assert rep_occ.landing_lidar_hits == 0
    assert rep_occ.landing_depth_hits == 0
    assert rep_occ.bird_landing_hits >= 50

    # 2. Live Stage 3 rough demo scene exists, has uneven 20 cm rubble boxes, and Bird sees the landing.
    stage3_xml = Path(__file__).resolve().parents[1] / "scenes" / "stage3_rough_gap_050.xml"
    assert stage3_xml.is_file(), f"Missing Stage 3 rough scene {stage3_xml}"
    rep = check_scene_visibility(stage3_xml, landing_x_range=(4.56, 5.30), landing_z=-0.25, landing_z_tol=0.08)
    assert rep.near_edge_lidar_hits >= 20
    assert rep.bird_landing_hits >= 50


def test_stage4_mission_scene_loads_and_passes_visibility_and_limits(tmp_path):
    from build_stage2_scene import check_scene_visibility
    from build_stage4_mission_scene import build_stage4_mission_scene

    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    mission_xml = Path(__file__).resolve().parents[1] / "scenes" / "stage4_mission_canyon.xml"
    infeasible_xml = Path(__file__).resolve().parents[1] / "scenes" / "stage4_infeasible_canyon.xml"
    assert mission_xml.is_file(), f"Missing Stage 4 mission scene {mission_xml}"
    assert infeasible_xml.is_file(), f"Missing Stage 4 infeasible scene {infeasible_xml}"

    # Verify Go2 joint ranges strictly inside config/robots/go2_edu.yaml.
    m = mujoco.MjModel.from_xml_path(str(mission_xml))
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

    # Gap B (y = -3.0, width 0.45 m, drop 0.25 m, 0.02 m rubble): Dog sees near edge, Bird sees landing.
    rep_b = check_scene_visibility(
        mission_xml,
        takeoff_xy=(3.70, -3.0),
        near_edge_x_range=(3.75, 4.02),
        landing_x_range=(4.51, 5.25),
        landing_z=-0.25,
        landing_z_tol=0.06,
        bird_scout_xyz=(4.35, -3.0, 1.60),
    )
    assert rep_b.near_edge_lidar_hits >= 20, rep_b
    assert rep_b.bird_landing_hits >= 50, rep_b

    # Strict occluded variant built via build_stage4_mission_scene passes 0 Dog landing hits.
    occ_xml = build_stage4_mission_scene(
        out_path=tmp_path / "stage4_occ.xml",
        gap_a_width=0.80,
        gap_b_width=0.45,
        drop=0.40,
        roughness=0.02,
        occluder_lip_z_top=0.14,
        seed=4,
    )
    rep_occ = check_scene_visibility(
        occ_xml,
        takeoff_xy=(3.70, -3.0),
        near_edge_x_range=(3.75, 4.02),
        landing_x_range=(4.51, 5.25),
        landing_z=-0.40,
        landing_z_tol=0.06,
        bird_scout_xyz=(4.35, -3.0, 1.60),
    )
    assert rep_occ.near_edge_lidar_hits >= 20, rep_occ
    assert rep_occ.landing_lidar_hits == 0, rep_occ
    assert rep_occ.landing_depth_hits == 0, rep_occ
    assert rep_occ.bird_landing_hits >= 50, rep_occ


def test_stage5_showcase_scene_passes_strict_zero_hit_visibility():
    from build_stage2_scene import check_scene_visibility

    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    showcase_xml = Path(__file__).resolve().parents[1] / "scenes" / "stage5_showcase_canyon.xml"
    assert showcase_xml.is_file(), f"Missing Stage 5 showcase scene {showcase_xml}"

    m = mujoco.MjModel.from_xml_path(str(showcase_xml))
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

    rep = check_scene_visibility(
        showcase_xml,
        takeoff_xy=(3.70, -3.0),
        near_edge_x_range=(3.75, 4.02),
        landing_x_range=(4.51, 5.25),
        landing_z=-0.40,
        landing_z_tol=0.06,
        bird_scout_xyz=(4.35, -3.0, 1.60),
    )
    assert rep.near_edge_lidar_hits >= 20, rep
    assert rep.landing_lidar_hits == 0, f"Stage 5 showcase leaked L1 hits onto landing: {rep}"
    assert rep.landing_depth_hits == 0, f"Stage 5 showcase leaked D435i hits onto landing: {rep}"
    assert rep.bird_landing_hits >= 50, rep


def test_eval_world_gen_rejects_unoccluded_worlds(tmp_path):
    import pytest
    from eval_world_gen import VisibilityViolationError, generate_eval_world

    # Unoccluded world must be rejected mechanically.
    with pytest.raises(VisibilityViolationError):
        generate_eval_world(
            tmp_path / "unoccluded.xml",
            gap_width=0.45,
            drop=0.40,
            roughness=0.02,
            approach_yaw_deg=0.0,
            x_near_jitter=0.023,
            occluder_lip_z_top=None,
            seed=7,
        )

    # Occluded, rotated, non-grid-aligned world must pass strict 0-hit visibility.
    xml_path, rep = generate_eval_world(
        tmp_path / "occluded_rot.xml",
        gap_width=0.45,
        drop=0.40,
        roughness=0.02,
        approach_yaw_deg=15.0,
        x_near_jitter=0.037,
        occluder_lip_z_top=0.14,
        seed=7,
    )
    assert xml_path.is_file()
    assert rep.near_edge_lidar_hits >= 20, rep
    assert rep.landing_lidar_hits == 0, rep
    assert rep.landing_depth_hits == 0, rep
    assert rep.bird_landing_hits >= 50, rep


def test_stage6_rough_stepup_canyon_visibility():
    from build_stage2_scene import check_scene_visibility

    stage6_xml = Path(__file__).resolve().parents[1] / "scenes" / "stage6_rough_stepup_canyon.xml"
    refusal_xml = Path(__file__).resolve().parents[1] / "scenes" / "stage6_stepup_refusal_canyon.xml"
    assert stage6_xml.is_file(), f"Missing Stage 6 scene {stage6_xml}"
    assert refusal_xml.is_file(), f"Missing Stage 6 refusal scene {refusal_xml}"

    # Verify Go2 joint ranges strictly inside config/robots/go2_edu.yaml.
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    m = mujoco.MjModel.from_xml_path(str(stage6_xml))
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

    # 1. Gap B (y = -3.0, drop 0.25 m, rough 0.02 m): Dog sees near edge, Bird sees landing.
    rep_b = check_scene_visibility(
        stage6_xml,
        takeoff_xy=(3.70, -3.0),
        takeoff_z=0.32,
        near_edge_x_range=(3.75, 4.02),
        landing_x_range=(4.51, 5.25),
        landing_z=-0.25,
        landing_z_tol=0.06,
        bird_scout_xyz=(4.35, -3.0, 1.60),
    )
    assert rep_b.near_edge_lidar_hits >= 20, rep_b
    assert rep_b.bird_landing_hits >= 50, rep_b

    # 2. Finale Ledge C (+0.20 m step-up from z=-0.25 to z=-0.05 at x=8.20):
    #    Dog standing at (7.84, 0.0, z=0.07) sees the riser/near edge, while Bird sees the upper terrace.
    rep_c = check_scene_visibility(
        stage6_xml,
        takeoff_xy=(7.84, 0.0),
        takeoff_z=0.07,
        near_edge_x_range=(7.88, 8.22),
        landing_x_range=(8.28, 9.00),
        landing_z=-0.05,
        landing_z_tol=0.04,
        bird_scout_xyz=(8.10, 0.0, 1.75),
    )
    assert rep_c.near_edge_lidar_hits >= 20, rep_c
    assert rep_c.bird_landing_hits >= 50, rep_c


def test_stage6_all_walkable_surfaces_are_rough():
    stage6_xml = Path(__file__).resolve().parents[1] / "scenes" / "stage6_rough_stepup_canyon.xml"
    m = mujoco.MjModel.from_xml_path(str(stage6_xml))
    t_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    large_flat_walkable = []
    rough_cell_count = 0
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != t_bid:
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name == "canyon_pit_floor":
            continue
        if "_cell_" in name:
            rough_cell_count += 1
        elif m.geom_size[g][0] > 0.5 or m.geom_size[g][1] > 0.5:
            large_flat_walkable.append(name)
    assert not large_flat_walkable, f"Found plain flat walkable boxes: {large_flat_walkable}"
    assert rough_cell_count >= 900, f"Expected all-rough cells across canyon, got {rough_cell_count}"



def test_stage7_runup_canyon_visibility():
    from build_stage2_scene import check_scene_visibility

    stage7_xml = Path(__file__).resolve().parents[1] / "scenes" / "stage7_runup_canyon.xml"
    assert stage7_xml.is_file(), f"Missing Stage 7 scene {stage7_xml}"

    # 1. Gap A (0.90 m gap + +0.14 m occluder lip): strictly 0 Dog LiDAR & 0 D435i hits on blind landing!
    rep_a = check_scene_visibility(
        stage7_xml,
        takeoff_xy=(3.70, 0.0),
        takeoff_z=0.32,
        near_edge_x_range=(3.75, 4.02),
        landing_x_range=(5.15, 6.20),
        landing_z=-0.25,
        landing_z_tol=0.06,
        bird_scout_xyz=(5.20, 0.0, 1.75),
    )
    assert rep_a.near_edge_lidar_hits >= 20, rep_a
    assert rep_a.landing_lidar_hits == 0, rep_a
    assert rep_a.landing_depth_hits == 0, rep_a
    assert rep_a.bird_landing_hits >= 50, rep_a

    # 2. Finale (+0.38 m high step-up ledge at x=9.40, top z=+0.13): strictly 0 Dog hits on elevated top behind riser!
    rep_f = check_scene_visibility(
        stage7_xml,
        takeoff_xy=(8.90, 0.0),
        takeoff_z=0.07,
        near_edge_x_range=(8.95, 9.22),
        landing_x_range=(9.65, 10.60),
        landing_z=0.13,
        landing_z_tol=0.04,
        bird_scout_xyz=(9.65, 0.0, 1.90),
    )
    assert rep_f.near_edge_lidar_hits >= 20, rep_f
    assert rep_f.landing_lidar_hits == 0, rep_f
    assert rep_f.landing_depth_hits == 0, rep_f
    assert rep_f.bird_landing_hits >= 50, rep_f


def test_stage9_biome_scenes_blind_landing():
    """Plan 11 Task 3: All 3 Stage 9 4 cm continuous <hfield> biomes verify Stage-6-style near-edge LiDAR and Bird landing coverage."""
    from build_stage2_scene import check_scene_visibility

    scenes_dir = Path(__file__).resolve().parents[1] / "scenes"
    for fname in ("stage9_desert_hfield.xml", "stage9_alpine_scree.xml", "stage9_urban_rubble.xml"):
        xml_path = scenes_dir / fname
        assert xml_path.is_file(), f"Missing Stage 9 biome scene {xml_path}"
        m = mujoco.MjModel.from_xml_path(str(xml_path))
        assert m.nhfield == 1, f"{fname} must use continuous <hfield>"

        rep_b = check_scene_visibility(
            xml_path,
            takeoff_xy=(3.70, -3.0),
            takeoff_z=0.32,
            near_edge_x_range=(3.75, 4.02),
            landing_x_range=(4.42, 5.15),
            landing_z=-0.25,
            landing_z_tol=0.06,
            bird_scout_xyz=(4.35, -3.0, 1.60),
        )
        assert rep_b.near_edge_lidar_hits >= 20, (fname, rep_b)
        assert rep_b.bird_landing_hits >= 50, (fname, rep_b)

        rep_c = check_scene_visibility(
            xml_path,
            takeoff_xy=(7.84, 0.0),
            takeoff_z=0.07,
            near_edge_x_range=(7.88, 8.22),
            landing_x_range=(8.28, 9.00),
            landing_z=-0.05,
            landing_z_tol=0.04,
            bird_scout_xyz=(8.10, 0.0, 1.75),
        )
        assert rep_c.near_edge_lidar_hits >= 20, (fname, rep_c)
        assert rep_c.bird_landing_hits >= 50, (fname, rep_c)
