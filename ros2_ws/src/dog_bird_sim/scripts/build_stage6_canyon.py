#!/usr/bin/env python3
"""Build Stage 6 all-rough textured canyon scenes with a standing step-up finale ledge.

World layout (world `map` frame — ZERO plain flat walkable boxes):
  - Upper rough plateau: x in [0.0, 4.0], y in [-4.2, 1.4], z = 0.0 +/- 0.015 m (20 cm textured sandstone boxes).
    Dog spawns at (1.5, 0.0, 0.34), Bird at (0.8, 0.0, 1.85).
  - Route A (North lane, y in [-1.2, +1.2]): Gap A (0.80 m wide, drop 0.25 m, 0.02 m rough) -> REFUSED.
  - Route B (South lane, y in [-4.2, -1.8]): Gap B (0.45 m wide, drop 0.25 m, 0.02 m rough) -> ACCEPTED & JUMPED.
  - Lower rough terrace: x in [6.20, 8.20], y in [-4.2, 1.4], z = -0.25 +/- 0.015 m (20 cm textured sandstone boxes).
  - Finale Step-Up Ledge C: x in [8.20, 10.60], y in [-1.6, 1.6], z = -0.25 + finale_rise +/- 0.02 m
    (20 cm textured terracotta boxes). Visual-only GPS target pad at (8.95, 0.0, -0.25 + finale_rise + 0.024).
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
from dogbird_training.robot_config import DEFAULT_ROBOT_CONFIG, load_robot_config  # noqa: E402
from dogbird_training.tasks.stand_jump import stand_jump_entity_cfg  # noqa: E402
from dogbird_training.visual_assets import add_canyon_visual_assets  # noqa: E402
from generate_apriltag_texture import generate_tag36h11_id0_png  # noqa: E402

SCENES_DIR = Path(__file__).resolve().parents[1] / "scenes"
TEXTURES_DIR = Path(__file__).resolve().parents[1] / "assets" / "textures"
DEFAULT_STAGE6_OUT = SCENES_DIR / "stage6_rough_stepup_canyon.xml"
DEFAULT_REFUSAL_OUT = SCENES_DIR / "stage6_stepup_refusal_canyon.xml"


def _add_textured_rough_patch(
    terrain_body: mujoco.MjsBody,
    prefix: str,
    x_start: float,
    x_end: float,
    y_min: float,
    y_max: float,
    base_z: float,
    roughness: float,
    material: str,
    rng: np.random.Generator,
    cell_size: float = 0.20,
    pit_bottom: float = -1.6,
) -> None:
    """Populate a walkable/landing surface with 20 cm textured rock boxes overlapping by 1e-6 m."""
    nx = max(1, int(round((x_end - x_start) / cell_size)))
    ny = max(1, int(round((y_max - y_min) / cell_size)))
    dx = (x_end - x_start) / nx
    dy = (y_max - y_min) / ny
    seam_eps = 1e-6

    for ix in range(nx):
        cx = x_start + (ix + 0.5) * dx
        for iy in range(ny):
            cy = y_min + (iy + 0.5) * dy
            dz = float(rng.uniform(-roughness, roughness)) if roughness > 0.0 else 0.0
            top_z = base_z + dz
            box_h = max(0.05, top_z - pit_bottom)
            # Subtle per-block tonal tint multiplying the rock texture.
            t = 0.5 if roughness <= 0.0 else (dz + roughness) / (2.0 * roughness)
            tint = 0.86 + 0.24 * t
            terrain_body.add_geom(
                name=f"{prefix}_cell_{ix}_{iy}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[cx, cy, pit_bottom + 0.5 * box_h],
                size=[0.5 * dx + seam_eps, 0.5 * dy + seam_eps, 0.5 * box_h],
                material=material,
                rgba=[tint, tint, tint, 1.0],
            )


def build_stage6_canyon(
    out_path: Path = DEFAULT_STAGE6_OUT,
    tag_png: Path = DEFAULT_TAG_PNG,
    *,
    gap_a_width: float = 0.80,
    gap_b_width: float = 0.40,
    drop: float = 0.25,
    plateau_roughness: float = 0.015,
    landing_roughness: float = 0.02,
    finale_rise: float = 0.18,
    seed: int = 6,
    model_name: str = "dog_bird_stage6_rough_stepup",
) -> Path:
    from mjlab.entity.entity import Entity

    if not tag_png.is_file():
        generate_tag36h11_id0_png(tag_png)

    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    rng = np.random.default_rng(seed)

    scene = mujoco.MjSpec()
    scene.modelname = model_name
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
    lower_x_start = 6.20
    finale_x_start = 8.20
    landing_z = -drop
    finale_z = landing_z + finale_rise

    # 1. Deep basalt canyon chasm floor.
    terrain_body.add_geom(
        name="canyon_pit_floor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[5.2, -1.4, pit_z - 0.25],
        size=[7.5, 5.2, 0.25],
        material=mats["canyon_basalt"],
    )

    # 2. Upper rough plateau (start + detour corridor + take-off approaches): ALL ROUGH!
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

    # 3. Route A (North lane): Gap A (0.80 m wide -> refused) + rough landing A.
    gap_a_far = takeoff_x + gap_a_width
    _add_textured_rough_patch(
        terrain_body,
        prefix="lane_a",
        x_start=gap_a_far,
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

    # 4. Route B (South lane): Gap B (0.45 m wide -> accepted & jumped) + rough landing B.
    gap_b_far = takeoff_x + gap_b_width
    _add_textured_rough_patch(
        terrain_body,
        prefix="lane_b",
        x_start=gap_b_far,
        x_end=lower_x_start,
        y_min=-4.2,
        y_max=-1.8,
        base_z=landing_z,
        roughness=landing_roughness,
        material=mats["canyon_rubble"],
        rng=rng,
        cell_size=0.20,
        pit_bottom=pit_z,
    )

    # 5. Lower rough approach terrace (x in [6.20, 8.20], y in [-4.2, 1.4], z = -drop +/- plateau_roughness).
    _add_textured_rough_patch(
        terrain_body,
        prefix="lower_terrace",
        x_start=lower_x_start,
        x_end=finale_x_start,
        y_min=-4.2,
        y_max=1.4,
        base_z=landing_z,
        roughness=plateau_roughness,
        material=mats["canyon_sandstone"],
        rng=rng,
        cell_size=0.20,
        pit_bottom=pit_z,
    )

    # 6. Finale Step-Up Ledge C (x in [8.20, 10.60], y in [-1.6, 1.6], z = landing_z + finale_rise +/- landing_roughness).
    _add_textured_rough_patch(
        terrain_body,
        prefix="finale_ledge",
        x_start=finale_x_start,
        x_end=10.60,
        y_min=-1.6,
        y_max=1.6,
        base_z=finale_z,
        roughness=landing_roughness,
        material=mats["canyon_terracotta"],
        rng=rng,
        cell_size=0.20,
        pit_bottom=pit_z,
    )

    # Visual-only GPS target pad on top of Finale Ledge C (non-colliding; no visual detection used).
    scene.worldbody.add_geom(
        name="gps_target_pad",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[8.95, 0.0, finale_z + landing_roughness + 0.004],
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

    # 8. Skydio X2 ("bird/") from Menagerie with gimbal_rgb & stereo_depth.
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
    # Verify XML compiles cleanly.
    mujoco.MjModel.from_xml_path(str(out_path))
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build Stage 6 all-rough textured canyon scenes.")
    p.add_argument("--out", type=Path, default=DEFAULT_STAGE6_OUT)
    p.add_argument("--refusal-out", type=Path, default=DEFAULT_REFUSAL_OUT)
    p.add_argument("--gap-b-width", type=float, default=0.40)
    p.add_argument("--drop", type=float, default=0.25)
    p.add_argument("--roughness", type=float, default=0.02)
    p.add_argument("--finale-rise", type=float, default=0.18)
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--skip-refusal", action="store_true")
    args = p.parse_args()

    xml_main = build_stage6_canyon(
        out_path=args.out,
        gap_b_width=args.gap_b_width,
        drop=args.drop,
        landing_roughness=args.roughness,
        finale_rise=args.finale_rise,
        seed=args.seed,
    )
    print(f"Wrote {xml_main} ({xml_main.stat().st_size // 1024} KB)")
    if not args.skip_refusal:
        xml_ref = build_stage6_canyon(
            out_path=args.refusal_out,
            gap_b_width=args.gap_b_width,
            drop=args.drop,
            landing_roughness=args.roughness,
            finale_rise=0.50,
            seed=args.seed,
            model_name="dog_bird_stage6_stepup_refusal",
        )
        print(f"Wrote {xml_ref} ({xml_ref.stat().st_size // 1024} KB)")
        rep_gap = check_scene_visibility(
            xml_main,
            takeoff_xy=(3.70, -3.0),
            near_edge_x_range=(3.75, 4.02),
            landing_x_range=(4.0 + args.gap_b_width + 0.06, 4.0 + args.gap_b_width + 0.80),
            landing_z=-args.drop,
            landing_z_tol=0.06,
            bird_scout_xyz=(4.35, -3.0, 1.60),
        )
        print(f"Gap B visibility: {rep_gap}")


if __name__ == "__main__":
    main()
