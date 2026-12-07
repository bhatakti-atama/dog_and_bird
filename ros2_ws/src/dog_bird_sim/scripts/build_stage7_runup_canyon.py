#!/usr/bin/env python3
"""Build Stage 7 all-rough textured canyon scene with narrow beam, +0.14 m occluder run-up gap, and +0.35 m ledge.

World layout (world `map` frame — ZERO plain flat walkable boxes):
  - Upper rough plateau: x in [0.0, 4.0], y in [-4.2, 1.4], z = 0.0 +/- 0.015 m (2.5 m approach runway from x=1.5).
  - North Lane (Route A, y in [-1.2, +1.2]): 0.90 m gap (x in [4.0, 4.90]) + +0.14 m far-side occluder lip
    (x in [4.90, 5.10], z = +0.14 m) + blind rough landing (x in [5.10, 6.80], z = -0.25 +/- 0.02 m).
  - South Lane (Route B, y = -3.0): 0.30 m narrow rough beam (x in [4.0, 6.80], y in [-3.15, -2.85]).
  - Lower rough approach terrace: x in [6.80, 9.20], y in [-4.2, 1.4], z = -0.25 +/- 0.015 m (2.4 m runway).
  - Finale High Step-Up Ledge: 0.20 m gap (x in [9.20, 9.40]) + elevated rough terrace
    (x in [9.40, 11.80], y in [-1.6, 1.6], z = +0.10 +/- 0.02 m, +0.35 m rise).
  - Visual-only GPS target pad at (10.20, 0.0, +0.124).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_stage2_scene import (  # noqa: E402
    DEFAULT_TAG_PNG,
    X2_XML,
    _cam_xyaxes_from_pitch,
    check_scene_visibility,
)
from build_stage6_canyon import _add_textured_rough_patch  # noqa: E402
from dogbird_training.robot_config import DEFAULT_ROBOT_CONFIG, load_robot_config  # noqa: E402
from dogbird_training.tasks.stand_jump import stand_jump_entity_cfg  # noqa: E402
from dogbird_training.visual_assets import add_canyon_visual_assets  # noqa: E402
from generate_apriltag_texture import generate_tag36h11_id0_png  # noqa: E402

SCENES_DIR = Path(__file__).resolve().parents[1] / "scenes"
TEXTURES_DIR = Path(__file__).resolve().parents[1] / "assets" / "textures"
DEFAULT_STAGE7_OUT = SCENES_DIR / "stage7_runup_canyon.xml"


def build_stage7_runup_canyon(
    out_path: Path = DEFAULT_STAGE7_OUT,
    tag_png: Path = DEFAULT_TAG_PNG,
    *,
    gap_width: float = 0.90,
    drop: float = 0.25,
    hurdle_height: float = 0.14,
    beam_width: float = 0.30,
    finale_rise: float = 0.38,
    finale_gap: float = 0.20,
    plateau_roughness: float = 0.015,
    landing_roughness: float = 0.02,
    seed: int = 7,
) -> Path:
    from mjlab.entity.entity import Entity

    if not tag_png.is_file():
        generate_tag36h11_id0_png(tag_png)

    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    rng = np.random.default_rng(seed)

    scene = mujoco.MjSpec()
    scene.modelname = "dog_bird_stage7_runup_canyon"
    scene.visual.global_.offwidth = 640
    scene.visual.global_.offheight = 480
    scene.option.timestep = 0.005
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    scene.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    scene.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL

    mats = add_canyon_visual_assets(scene, TEXTURES_DIR, add_decorative_rim=True, seed=seed)

    terrain_body = scene.worldbody.add_body(name="terrain")
    pit_z = -1.6
    takeoff_x = 4.0
    gap_far_x = takeoff_x + gap_width
    hurdle_end_x = gap_far_x + 0.20
    lower_x_start = 6.80
    finale_gap_start = 9.20
    finale_x_start = finale_gap_start + finale_gap
    landing_z = -drop
    finale_z = landing_z + finale_rise

    # 1. Deep basalt chasm floor.
    terrain_body.add_geom(
        name="canyon_pit_floor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[5.8, -1.4, pit_z - 0.25],
        size=[8.2, 5.2, 0.25],
        material=mats["canyon_basalt"],
    )

    # 2. Upper rough plateau (x in [0.0, 4.0]).
    _add_textured_rough_patch(
        terrain_body,
        prefix="upper_plateau",
        x_start=0.0,
        x_end=takeoff_x,
        y_min=-4.2,
        y_max=1.4,
        base_z=0.0,
        roughness=plateau_roughness,
        material=mats["canyon_sandstone"],
        rng=rng,
        cell_size=0.20,
        pit_bottom=pit_z,
    )

    # 3. North lane: +0.14 m far-side occluder lip at [gap_far_x, hurdle_end_x] + blind rough landing.
    hurdle_h = hurdle_height - pit_z
    terrain_body.add_geom(
        name="occluder_hurdle_lip",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.5 * (gap_far_x + hurdle_end_x), 0.0, pit_z + 0.5 * hurdle_h],
        size=[0.5 * (hurdle_end_x - gap_far_x), 1.2, 0.5 * hurdle_h],
        material=mats["canyon_terracotta"],
        rgba=[0.95, 0.72, 0.55, 1.0],
    )
    _add_textured_rough_patch(
        terrain_body,
        prefix="lane_a_blind_landing",
        x_start=hurdle_end_x,
        x_end=lower_x_start,
        y_min=-1.2,
        y_max=1.2,
        base_z=landing_z,
        roughness=landing_roughness,
        material=mats["canyon_rubble"],
        rng=rng,
        cell_size=0.20,
        pit_bottom=pit_z,
    )

    # 4. South lane: 30 cm narrow rough beam bridging x in [4.0, 6.80] at y = -3.0.
    _add_textured_rough_patch(
        terrain_body,
        prefix="narrow_beam",
        x_start=takeoff_x,
        x_end=lower_x_start,
        y_min=-3.0 - 0.5 * beam_width,
        y_max=-3.0 + 0.5 * beam_width,
        base_z=0.0,
        roughness=plateau_roughness,
        material=mats["canyon_terracotta"],
        rng=rng,
        cell_size=0.20,
        pit_bottom=pit_z,
    )

    # 5. Lower rough approach terrace (x in [6.80, 9.20]).
    _add_textured_rough_patch(
        terrain_body,
        prefix="lower_terrace",
        x_start=lower_x_start,
        x_end=finale_gap_start,
        y_min=-4.2,
        y_max=1.4,
        base_z=landing_z,
        roughness=plateau_roughness,
        material=mats["canyon_sandstone"],
        rng=rng,
        cell_size=0.20,
        pit_bottom=pit_z,
    )

    # 6. Finale high step-up ledge (+0.38 m rise, 0.20 m gap): raised front rim occludes the rough top behind it.
    rim_h = (finale_z + landing_roughness) - pit_z
    terrain_body.add_geom(
        name="finale_ledge_rim",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[finale_x_start + 0.10, 0.0, pit_z + 0.5 * rim_h],
        size=[0.10, 1.6, 0.5 * rim_h],
        material=mats["canyon_terracotta"],
        rgba=[0.96, 0.90, 0.84, 1.0],
    )
    _add_textured_rough_patch(
        terrain_body,
        prefix="finale_ledge",
        x_start=finale_x_start + 0.20,
        x_end=11.80,
        y_min=-1.6,
        y_max=1.6,
        base_z=finale_z,
        roughness=landing_roughness,
        material=mats["canyon_terracotta"],
        rng=rng,
        cell_size=0.20,
        pit_bottom=pit_z,
    )

    # Visual-only GPS target pad on top of Finale Ledge.
    scene.worldbody.add_geom(
        name="gps_target_pad",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[10.20, 0.0, finale_z + landing_roughness + 0.004],
        size=[0.42, 0.004, 0.0],
        rgba=[0.15, 0.85, 0.32, 0.88],
        contype=0,
        conaffinity=0,
        group=2,
    )

    # 7. Go2 EDU ("dog/") built through mjlab's Entity (exact real limits & collisions).
    go2_entity = Entity(stand_jump_entity_cfg())
    go2_spec = go2_entity.spec
    go2_meshdir = Path(go2_spec.modelfiledir) / go2_spec.meshdir
    for mesh in go2_spec.meshes:
        if mesh.file and not os.path.isabs(mesh.file):
            mesh.file = str((go2_meshdir / mesh.file).resolve())
    go2_spec.meshdir = ""
    for k in list(go2_spec.keys):
        go2_spec.delete(k)

    base = go2_spec.body("base_link")
    base.add_camera(
        name="front_rgb",
        pos=cfg.sensor_mounts["front_rgb"]["pos"],
        xyaxes=_cam_xyaxes_from_pitch(0.0),
        fovy=75.0,
    )
    base.add_camera(
        name="depth_d435i",
        pos=cfg.sensor_mounts["depth_d435i"]["pos"],
        xyaxes=_cam_xyaxes_from_pitch(math.radians(15.0)),
        fovy=57.0,
    )
    base.add_site(
        name="lidar_l1",
        pos=cfg.sensor_mounts["lidar_l1"]["pos"],
        quat=cfg.sensor_mounts["lidar_l1"]["quat"],
        size=[0.015, 0.015, 0.015],
        group=5,
    )
    go2_spec.add_texture(
        name="apriltag_36h11_0_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        file=str(tag_png.resolve()),
    )
    tag_mat = go2_spec.add_material(name="apriltag_36h11_0_mat")
    tag_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "apriltag_36h11_0_tex"
    tag_mat.texrepeat = [1.0, 1.0]
    tag_mat.texuniform = False
    tag_mat.specular = 0.0
    tag_mat.shininess = 0.0
    tag_mat.reflectance = 0.0
    base.add_geom(
        name="apriltag_plate",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.062],
        size=[0.0625, 0.0625, 0.002],
        material="apriltag_36h11_0_mat",
        contype=0,
        conaffinity=0,
        mass=0.0,
        group=2,
    )
    base.add_site(
        name="apriltag",
        pos=[0.0, 0.0, 0.064],
        quat=[1.0, 0.0, 0.0, 0.0],
        size=[0.01, 0.01, 0.01],
        group=5,
    )

    dog_frame = scene.worldbody.add_frame(name="dog_mount")
    scene.attach(go2_spec, prefix="dog/", suffix="", frame=dog_frame)

    # 8. Skydio X2 ("bird/").
    x2_spec = mujoco.MjSpec.from_file(str(X2_XML))
    x2_assets = (X2_XML.parent / "assets").resolve()
    for mesh in x2_spec.meshes:
        if mesh.file and not os.path.isabs(mesh.file):
            mesh.file = str((x2_assets / mesh.file).resolve())
    for tex in x2_spec.textures:
        if tex.file and not os.path.isabs(tex.file):
            tex.file = str((x2_assets / tex.file).resolve())
    x2_spec.meshdir = ""
    x2_spec.texturedir = ""
    x2_spec.option.timestep = scene.option.timestep
    x2_spec.option.density = scene.option.density
    x2_spec.option.viscosity = scene.option.viscosity
    for k in list(x2_spec.keys):
        x2_spec.delete(k)
    x2_spec.body("x2").name = "base_link"
    x2_spec.body("base_link").pos = [0.0, 0.0, 0.0]

    bird_frame = scene.worldbody.add_frame(name="bird_mount")
    scene.attach(x2_spec, prefix="bird/", suffix="", frame=bird_frame)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(scene.to_xml())
    mujoco.MjModel.from_xml_path(str(out_path))
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build Stage 7 run-up parkour canyon scene.")
    p.add_argument("--out", type=Path, default=DEFAULT_STAGE7_OUT)
    args = p.parse_args()
    xml_out = build_stage7_runup_canyon(out_path=args.out)
    print(f"Wrote {xml_out} ({xml_out.stat().st_size // 1024} KB)")
    rep_hurdle = check_scene_visibility(
        xml_out,
        takeoff_xy=(3.70, 0.0),
        takeoff_z=0.32,
        near_edge_x_range=(3.75, 4.02),
        landing_x_range=(5.15, 6.20),
        landing_z=-0.25,
        landing_z_tol=0.06,
        bird_scout_xyz=(5.20, 0.0, 1.75),
    )
    print(f"Gap A (+0.14 m occluder) visibility: {rep_hurdle}")
    rep_ledge = check_scene_visibility(
        xml_out,
        takeoff_xy=(8.90, 0.0),
        takeoff_z=0.07,
        near_edge_x_range=(8.95, 9.22),
        landing_x_range=(9.50, 10.60),
        landing_z=0.13,
        landing_z_tol=0.06,
        bird_scout_xyz=(9.50, 0.0, 1.90),
    )
    print(f"Finale (+0.35 m ledge) visibility: {rep_ledge}")


if __name__ == "__main__":
    main()
