#!/usr/bin/env python3
"""Assemble Stage 4 multi-route canyon MuJoCo scenes (`stage4_mission_canyon.xml` & `stage4_infeasible_canyon.xml`).

World layout (world `map` frame):
  - Upper plateau: x in [-1.0, 4.0], y in [-4.8, 2.0], top at z = 0.0 m.
    Dog spawns at (1.5, 0.0, 0.32), Bird at (0.8, 0.0, 1.8).
  - North lane (Route A, y in [-1.2, +1.2], center y = 0.0):
    Gap A (default 0.80 m wide, x in [4.0, 4.80], drop 0.25 m) -> outside jump envelope (refused).
  - South lane (Route B, y in [-4.2, -1.8], center y = -3.0):
    Gap B (default 0.45 m wide, x in [4.0, 4.45], drop 0.25 m, 0.02 m uneven 20 cm rubble)
    -> inside Plan 5's >=90% measured jump envelope (accepted & jumped).
  - Shared lower target ledge: x in [6.20, 10.2], y in [-4.5, 2.0], top at z = -0.25 m.
    Visual GPS target pad (non-colliding) at (8.2, 0.0, -0.248).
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
from dogbird_training.tasks.stand_jump import stand_jump_entity_cfg, stand_jump_env_cfg  # noqa: E402
from generate_apriltag_texture import generate_tag36h11_id0_png  # noqa: E402

SCENES_DIR = Path(__file__).resolve().parents[1] / "scenes"
DEFAULT_MISSION_OUT = SCENES_DIR / "stage4_mission_canyon.xml"
DEFAULT_INFEASIBLE_OUT = SCENES_DIR / "stage4_infeasible_canyon.xml"


def _add_rubble_patch(
    terrain_body: mujoco.MjsBody,
    prefix: str,
    x_start: float,
    x_end: float,
    y_min: float,
    y_max: float,
    base_z: float,
    roughness: float,
    rng: np.random.Generator,
    cell_size: float = 0.20,
) -> None:
    """Populate a landing zone with 20 cm boxes overlapping by 1e-6 m (no Warp/CPU seam slips)."""
    nx = max(1, int(round((x_end - x_start) / cell_size)))
    ny = max(1, int(round((y_max - y_min) / cell_size)))
    dx = (x_end - x_start) / nx
    dy = (y_max - y_min) / ny
    seam_eps = 1e-6
    pit_bottom = -1.6

    for ix in range(nx):
        cx = x_start + (ix + 0.5) * dx
        for iy in range(ny):
            cy = y_min + (iy + 0.5) * dy
            dz = float(rng.uniform(-roughness, roughness)) if roughness > 0.0 else 0.0
            top_z = base_z + dz
            box_h = max(0.05, top_z - pit_bottom)
            shade = 0.44 + 0.14 * ((dz / max(roughness, 1e-3)) if roughness > 0.0 else 0.0)
            terrain_body.add_geom(
                name=f"{prefix}_rubble_{ix}_{iy}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[cx, cy, pit_bottom + 0.5 * box_h],
                size=[0.5 * dx + seam_eps, 0.5 * dy + seam_eps, 0.5 * box_h],
                rgba=[shade, shade * 0.94, shade * 0.86, 1.0],
            )


def build_stage4_mission_scene(
    out_path: Path = DEFAULT_MISSION_OUT,
    tag_png: Path = DEFAULT_TAG_PNG,
    gap_a_width: float = 0.80,
    gap_b_width: float = 0.45,
    drop: float = 0.25,
    roughness: float = 0.02,
    occluder_lip_z_top: float | None = None,
    occluder_lip_thickness: float = 0.05,
    seed: int = 4,
    model_name: str = "dog_bird_stage4_canyon",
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

    scene.add_texture(
        name="skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.45, 0.65, 0.85],
        rgb2=[0.12, 0.16, 0.22],
        width=512,
        height=512,
    )

    scene.worldbody.add_light(
        pos=[4.0, -1.0, 8.0],
        dir=[0.0, 0.0, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.85, 0.85, 0.85],
    )
    scene.worldbody.add_light(pos=[0.0, -5.0, 5.0], dir=[0.3, 0.4, -0.8], diffuse=[0.35, 0.35, 0.35])

    terrain_body = scene.worldbody.add_body(name="terrain")
    pit_z = -1.6
    takeoff_x = 4.0
    ledge_x_start = 6.20
    landing_z = -drop

    # 1. Deep canyon floor beneath gaps & separating chasm.
    terrain_body.add_geom(
        name="canyon_pit_floor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[5.0, -1.4, pit_z - 0.25],
        size=[6.5, 4.5, 0.25],
        rgba=[0.18, 0.17, 0.16, 1.0],
    )

    # 2. Upper plateau (start + detour corridor): x in [-1.0, 4.0], y in [-4.8, 2.0], top z = 0.0.
    upper_h = 0.0 - pit_z
    terrain_body.add_geom(
        name="upper_plateau",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[1.5, -1.4, pit_z + 0.5 * upper_h],
        size=[2.5, 3.4, 0.5 * upper_h],
        rgba=[0.52, 0.50, 0.47, 1.0],
    )

    # 3. Route A (North lane, y in [-1.2, +1.2]): Gap A (x in [4.0, 4.0 + gap_a_width]) -> landing A.
    gap_a_far = takeoff_x + gap_a_width
    _add_rubble_patch(
        terrain_body,
        prefix="lane_a",
        x_start=gap_a_far,
        x_end=ledge_x_start,
        y_min=-1.2,
        y_max=1.2,
        base_z=landing_z,
        roughness=roughness,
        rng=rng,
    )

    # 4. Route B (South lane, y in [-4.2, -1.8]): Gap B (x in [4.0, 4.0 + gap_b_width]) -> landing B.
    gap_b_far = takeoff_x + gap_b_width
    _add_rubble_patch(
        terrain_body,
        prefix="lane_b",
        x_start=gap_b_far,
        x_end=ledge_x_start,
        y_min=-4.2,
        y_max=-1.8,
        base_z=landing_z,
        roughness=roughness,
        rng=rng,
    )

    # Optional far-side occluder lip on Gap B (for strict 0-hit D435i/L1 visibility testing).
    if occluder_lip_z_top is not None and occluder_lip_thickness > 0.0 and occluder_lip_z_top > landing_z + 1e-3:
        lip_h = occluder_lip_z_top - landing_z
        terrain_body.add_geom(
            name="gap_b_occluder_lip",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[gap_b_far - 0.5 * occluder_lip_thickness, -3.0, landing_z + 0.5 * lip_h],
            size=[0.5 * occluder_lip_thickness, 1.2, 0.5 * lip_h],
            rgba=[0.38, 0.36, 0.32, 1.0],
        )

    # 5. Shared lower target ledge: x in [6.20, 10.2], y in [-4.5, 2.0], top z = -drop.
    lower_h = landing_z - pit_z
    terrain_body.add_geom(
        name="lower_target_ledge",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[8.2, -1.25, pit_z + 0.5 * lower_h],
        size=[2.0 + 1e-6, 3.25, 0.5 * lower_h],
        rgba=[0.48, 0.50, 0.45, 1.0],
    )

    # Visual-only GPS target pad at (8.2, 0.0, landing_z) (non-colliding; no visual detection used).
    scene.worldbody.add_geom(
        name="gps_target_pad",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[8.2, 0.0, landing_z + 0.004],
        size=[0.45, 0.004, 0.0],
        rgba=[0.15, 0.80, 0.30, 0.85],
        contype=0,
        conaffinity=0,
        group=2,
    )

    # 6. Go2 EDU ("dog/") built through mjlab's Entity (exact Plan 2/5 limits & collisions).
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

    # 7. Skydio X2 ("bird/") from Menagerie with gimbal_rgb & stereo_depth.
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

    model = scene.compile()
    stand_jump_env_cfg(play=True).sim.mujoco.apply(model)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(scene.to_xml())
    reloaded = mujoco.MjModel.from_xml_path(str(out_path))
    assert reloaded.njnt == model.njnt
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_MISSION_OUT)
    ap.add_argument("--infeasible-out", type=Path, default=DEFAULT_INFEASIBLE_OUT)
    ap.add_argument("--gap-a-width", type=float, default=0.80)
    ap.add_argument("--gap-b-width", type=float, default=0.45)
    ap.add_argument("--drop", type=float, default=0.25)
    ap.add_argument("--roughness", type=float, default=0.02)
    ap.add_argument("--lip-z-top", type=float, default=None)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--require-blind-landing", action="store_true")
    ap.add_argument("--skip-infeasible", action="store_true")
    args = ap.parse_args()

    p_main = build_stage4_mission_scene(
        out_path=args.out,
        gap_a_width=args.gap_a_width,
        gap_b_width=args.gap_b_width,
        drop=args.drop,
        roughness=args.roughness,
        occluder_lip_z_top=args.lip_z_top,
        seed=args.seed,
        model_name="dog_bird_stage4_canyon",
    )
    rep = check_scene_visibility(
        p_main,
        takeoff_xy=(3.70, -3.0),
        near_edge_x_range=(3.75, 4.02),
        landing_x_range=(4.0 + args.gap_b_width + 0.06, 4.0 + args.gap_b_width + 0.80),
        landing_z=-args.drop,
        landing_z_tol=args.roughness + 0.04,
        bird_scout_xyz=(4.35, -3.0, 1.60),
    )
    print(f"Built Stage 4 mission scene: {p_main} (Gap B visibility: {rep})")
    if args.require_blind_landing:
        if rep.near_edge_lidar_hits < 20:
            raise RuntimeError(f"Near-edge visibility failed: {rep}")
        if rep.landing_lidar_hits > 0 or rep.landing_depth_hits > 0:
            raise RuntimeError(f"Strict blind-landing visibility violated: {rep}")
        if rep.bird_landing_hits < 50:
            raise RuntimeError(f"Bird landing visibility failed: {rep}")

    if not args.skip_infeasible:
        p_inf = build_stage4_mission_scene(
            out_path=args.infeasible_out,
            gap_a_width=args.gap_a_width,
            gap_b_width=args.gap_a_width,  # both routes unjumpable
            drop=args.drop,
            roughness=args.roughness,
            occluder_lip_z_top=args.lip_z_top,
            seed=args.seed + 100,
            model_name="dog_bird_stage4_infeasible",
        )
        print(f"Built Stage 4 infeasible scene: {p_inf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
