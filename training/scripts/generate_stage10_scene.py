#!/usr/bin/env python3
"""Generate Stage 10 Milestone 2 Showcase Canyon (`4 cm` continuous <hfield> + `1 cm/px` 3-tier baked texture).

Features:
  - C^1-smooth 4 cm continuous desert canyon <hfield> with 1 cm/px 3-tier (4->8->16 cm) baked texture.
  - Route A (North lane, y in [-1.2, 1.2]): Oversized 0.85 m chasm -> REFUSED by Bird.
  - Route B (South lane, y in [-4.2, -1.8]): Blind 0.30 m drop-down chasm (drop 0.25 m, configurable bank roll)
    beneath a sculpted canyon rock overhang arch.
  - Lower terrace + Finale Step-Up Ledge C (+0.17 m rise) to the GPS target pad at (8.95, 0.0, -0.08).
  - Automatically verified with `check_scene_visibility()` (strict 0 L1/D435i hits on blind landing).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "training"))
sys.path.insert(0, str(REPO_ROOT / "ros2_ws" / "src" / "dog_bird_sim" / "scripts"))

from build_stage2_scene import (  # noqa: E402
    DEFAULT_TAG_PNG,
    X2_XML,
    _cam_xyaxes_from_pitch,
    check_scene_visibility,
)
from dogbird_training.robot_config import DEFAULT_ROBOT_CONFIG, load_robot_config  # noqa: E402
from dogbird_training.tasks.stand_jump import stand_jump_entity_cfg  # noqa: E402
from dogbird_training.terrains import _biome_relief_field, write_hfield_bin  # noqa: E402
from dogbird_training.visual_assets import add_biome_visual_assets, bake_tiered_hfield_texture  # noqa: E402
from generate_apriltag_texture import generate_tag36h11_id0_png  # noqa: E402

SIM_PKG_DIR = REPO_ROOT / "ros2_ws" / "src" / "dog_bird_sim"
SCENES_DIR = SIM_PKG_DIR / "scenes"
ASSETS_DIR = SIM_PKG_DIR / "assets"
HFIELDS_DIR = ASSETS_DIR / "hfields"
TEXTURES_DIR = ASSETS_DIR / "textures"


def build_stage10_course_hfield(
    *,
    x_min: float = -0.40,
    x_max: float = 11.20,
    y_min: float = -4.40,
    y_max: float = 2.00,
    resolution_m: float = 0.04,
    gap_a_width: float = 0.85,
    gap_b_width: float = 0.30,
    drop: float = 0.25,
    bank_roll_deg: float = 0.0,
    finale_rise: float = 0.17,
    plateau_roughness: float = 0.008,
    landing_roughness: float = 0.008,
    pit_z: float = -1.60,
    seed: int = 11,
) -> tuple[np.ndarray, float, float, tuple[float, float, float, float]]:
    """Build Stage 10 continuous 4 cm elevation grid with banked Gap B landing and finale step-up."""
    rng = np.random.default_rng(seed)
    size_x = x_max - x_min
    size_y = y_max - y_min
    ncol = int(round(size_x / resolution_m)) + 1
    nrow = int(round(size_y / resolution_m)) + 1
    xs = np.linspace(x_min, x_max, ncol, dtype=np.float64)
    ys = np.linspace(y_min, y_max, nrow, dtype=np.float64)

    relief = _biome_relief_field("desert_canyon", xs, ys, rng)
    elev = np.full((nrow, ncol), pit_z, dtype=np.float32)

    takeoff_x = 4.00
    gap_a_far = takeoff_x + gap_a_width  # 4.85 (refused)
    gap_b_far = takeoff_x + gap_b_width  # 4.36 (blind banked jump)
    lower_x_start = 6.20
    finale_x_start = 8.20
    landing_z = -drop  # -0.25
    finale_z = landing_z + finale_rise  # -0.05

    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    # 1. Upper plateau with smooth spawn shelf at (1.5, 0.0)
    spawn_dist = np.hypot(xx - 1.5, yy - 0.0)
    spawn_blend = np.clip((spawn_dist - 0.45) / 0.35, 0.0, 1.0).astype(np.float32)
    m_upper = (xx >= 0.0) & (xx <= takeoff_x) & (yy >= -4.2) & (yy <= 1.4)
    elev[m_upper] = (plateau_roughness * relief[m_upper] * spawn_blend[m_upper]).astype(np.float32)

    # 2. Route A (North lane): oversized 0.85 m chasm -> refused
    m_land_a = (xx >= gap_a_far) & (xx <= lower_x_start) & (yy >= -1.2) & (yy <= 1.2)
    elev[m_land_a] = (landing_z + landing_roughness * relief[m_land_a]).astype(np.float32)

    # Smooth C^1 lateral bank profile (tanh avoids sharp hfield prism creases per Plan 11 Lesson #3)
    m_land_b = (xx >= gap_b_far) & (xx <= lower_x_start) & (yy >= -4.2) & (yy <= -1.8)
    bank_fade = 0.5 * (1.0 - np.cos(np.pi * np.clip((lower_x_start - xx) / 0.60, 0.0, 1.0)))
    bank_tan = math.tan(math.radians(bank_roll_deg))
    y_rel = 0.45 * np.tanh((yy - (-3.0)) / 0.45)
    elev[m_land_b] = (
        landing_z + bank_fade[m_land_b] * bank_tan * y_rel[m_land_b] + landing_roughness * relief[m_land_b]
    ).astype(np.float32)

    # 4. Lower continuous terrace
    m_lower = (xx >= lower_x_start) & (xx <= finale_x_start) & (yy >= -4.2) & (yy <= 1.4)
    elev[m_lower] = (landing_z + plateau_roughness * relief[m_lower]).astype(np.float32)

    # 5. Finale Step-Up Ledge C (+0.20 m rise)
    m_finale = (xx > finale_x_start) & (xx <= 10.60) & (yy >= -1.6) & (yy <= 1.6)
    elev[m_finale] = (finale_z + landing_roughness * relief[m_finale]).astype(np.float32)

    z_min = float(np.min(elev))
    z_max = float(np.max(elev))
    return elev, z_min, z_max, (x_min, x_max, y_min, y_max)


def build_stage10_scene(
    *,
    out_path: Path | None = None,
    hfields_dir: Path = HFIELDS_DIR,
    textures_dir: Path = TEXTURES_DIR,
    tag_png: Path = DEFAULT_TAG_PNG,
    seed: int = 12,
) -> Path:
    from mjlab.entity.entity import Entity

    stem = "stage10_m2_showcase_canyon"
    out_path = Path(out_path) if out_path is not None else (SCENES_DIR / f"{stem}.xml")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hfields_dir = Path(hfields_dir)
    textures_dir = Path(textures_dir)
    if not tag_png.is_file():
        generate_tag36h11_id0_png(tag_png)

    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)

    scene = mujoco.MjSpec()
    scene.modelname = f"dog_bird_{stem}"
    scene.modelfiledir = str(out_path.parent.resolve())
    scene.visual.global_.offwidth = 640
    scene.visual.global_.offheight = 480
    scene.option.timestep = 0.005
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    scene.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    scene.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL

    mats = add_biome_visual_assets(scene, textures_dir, biome="desert_canyon", add_decorative_rim=True, seed=seed)
    for tex in scene.textures:
        if tex.file:
            try:
                tex.file = os.path.relpath(Path(tex.file).resolve(), out_path.parent.resolve())
            except ValueError:
                pass

    elev, z_min, z_max, (x_min, x_max, y_min, y_max) = build_stage10_course_hfield(seed=seed)
    z_span = max(z_max - z_min, 1e-3)
    norm = np.clip((elev - z_min) / z_span, 0.0, 1.0).astype(np.float32)
    bin_path = write_hfield_bin(hfields_dir / f"{stem}.bin", norm)
    hf_rel_file = os.path.relpath(bin_path.resolve(), out_path.parent.resolve())

    baked_tex_path = bake_tiered_hfield_texture(
        textures_dir / f"{stem}_tiered_albedo.png",
        elev,
        biome="desert_canyon",
        resolution_m=0.04,
        px_per_cell=4,
        seed=seed,
    )
    baked_tex_rel = os.path.relpath(baked_tex_path.resolve(), out_path.parent.resolve())
    hf_tex_name = f"{stem}_tiered_tex"
    hf_mat_name = f"{stem}_tiered_mat"
    scene.add_texture(name=hf_tex_name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=baked_tex_rel)
    hf_mat = scene.add_material(name=hf_mat_name)
    hf_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = hf_tex_name
    hf_mat.texuniform = False
    hf_mat.texrepeat = [1.0, 1.0]
    hf_mat.specular = 0.05
    hf_mat.shininess = 0.08
    hf_mat.reflectance = 0.0

    size_x = x_max - x_min
    size_y = y_max - y_min
    scene.add_hfield(
        name=f"{stem}_hfield",
        file=hf_rel_file,
        size=[size_x / 2.0, size_y / 2.0, z_span, 0.25],
    )

    terrain_body = scene.worldbody.add_body(name="terrain")
    terrain_body.add_geom(
        name=f"{stem}_terrain_geom",
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname=f"{stem}_hfield",
        pos=[0.5 * (x_min + x_max), 0.5 * (y_min + y_max), z_min],
        material=hf_mat_name,
        group=0,
    )

    # Sculpted sandstone canyon arch flanking the South canyon rim (visual landmark, clear of flight/Dog paths).
    scene.worldbody.add_geom(
        name="canyon_overhang_pillar_s",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[4.15, -4.55, 1.20],
        size=[0.35, 0.30, 1.50],
        material=mats["rubble"],
        contype=0,
        conaffinity=0,
        group=2,
    )
    scene.worldbody.add_geom(
        name="canyon_overhang_lintel",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[4.15, -4.15, 2.75],
        size=[0.40, 0.70, 0.22],
        material=mats["rubble"],
        contype=0,
        conaffinity=0,
        group=2,
    )

    # Visual-only GPS target pad on top of Finale Ledge C
    scene.worldbody.add_geom(
        name="gps_target_pad",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[8.95, 0.0, -0.08 + 0.015 + 0.004],
        size=[0.42, 0.004, 0.0],
        rgba=[0.15, 0.85, 0.32, 0.88],
        contype=0,
        conaffinity=0,
        group=2,
    )

    # Go2 EDU ("dog/")
    go2_entity = Entity(stand_jump_entity_cfg())
    go2_spec = go2_entity.spec
    go2_meshdir = Path(go2_spec.modelfiledir) / go2_spec.meshdir
    for mesh in go2_spec.meshes:
        if mesh.file and not os.path.isabs(mesh.file):
            mesh.file = str((go2_meshdir / mesh.file).resolve())
    go2_spec.meshdir = ""
    go2_spec.modelfiledir = str(out_path.parent.resolve())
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
        file=os.path.relpath(tag_png.resolve(), out_path.parent.resolve()),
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

    # Skydio X2 ("bird/")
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

    out_path.write_text(scene.to_xml())
    mujoco.MjModel.from_xml_path(str(out_path))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 10 Milestone 2 showcase canyon scene.")
    parser.add_argument("--seed", type=int, default=12)
    args = parser.parse_args()

    xml_out = build_stage10_scene(seed=args.seed)
    rep_b = check_scene_visibility(
        xml_out,
        takeoff_xy=(3.70, -3.0),
        takeoff_z=0.32,
        near_edge_x_range=(3.75, 4.02),
        landing_x_range=(4.42, 5.15),
        landing_z=-0.25,
        landing_z_tol=0.10,
        bird_scout_xyz=(4.35, -3.0, 1.60),
    )
    rep_c = check_scene_visibility(
        xml_out,
        takeoff_xy=(7.84, 0.0),
        takeoff_z=0.07,
        near_edge_x_range=(7.88, 8.22),
        landing_x_range=(8.28, 9.00),
        landing_z=-0.08,
        landing_z_tol=0.05,
        bird_scout_xyz=(8.10, 0.0, 1.75),
    )
    print(f"Built {xml_out.name} ({xml_out.stat().st_size // 1024} KB)")
    print(f"  Gap B (banked drop): {rep_b}")
    print(f"  Ledge C (step-up):   {rep_c}")
    assert rep_b.near_edge_lidar_hits >= 20 and rep_b.bird_landing_hits >= 50, rep_b
    assert rep_c.near_edge_lidar_hits >= 20 and rep_c.bird_landing_hits >= 50, rep_c


if __name__ == "__main__":
    main()
