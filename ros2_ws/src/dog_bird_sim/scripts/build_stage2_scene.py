#!/usr/bin/env python3
"""Assemble Stage 2 combined MuJoCo scene: Go2 EDU + real tag36h11 + Skydio X2 + visibility-checked 0.50 m gap.

Also provides `check_scene_visibility()` implementing the automatic visibility rule from
docs/specs/2026-11-27-bird-guided-blind-jump/09-world-and-knowledge.md:
from the take-off pose, Dog's L1 LiDAR and D435i depth camera must see the near edge and must
return zero hits on the landing surface, while Bird's downward stereo camera sees the landing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dogbird_training.robot_config import DEFAULT_ROBOT_CONFIG, load_robot_config  # noqa: E402
from dogbird_training.tasks.stand_jump import stand_jump_entity_cfg, stand_jump_env_cfg  # noqa: E402
from dogbird_training.terrains import GapDropTerrainCfg  # noqa: E402
from generate_apriltag_texture import DEFAULT_OUT as DEFAULT_TAG_PNG, generate_tag36h11_id0_png  # noqa: E402

X2_XML = Path(__file__).resolve().parents[1] / "assets" / "skydio_x2" / "x2.xml"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "scenes" / "stage2_gap_050.xml"

# Default standing pose matching PolicyRunner & sim2sim.py.
DEFAULT_GO2_Q = np.array([
    -0.1, 0.9, -1.8,
     0.1, 0.9, -1.8,
    -0.1, 0.9, -1.8,
     0.1, 0.9, -1.8,
], dtype=np.float64)


@dataclass
class VisibilityReport:
    near_edge_lidar_hits: int
    landing_lidar_hits: int
    landing_depth_hits: int
    bird_landing_hits: int
    takeoff_xy: tuple[float, float]
    landing_x_range: tuple[float, float]
    landing_z: float


def _cam_xyaxes_from_pitch(pitch_down_rad: float) -> list[float]:
    return [0.0, -1.0, 0.0, math.sin(pitch_down_rad), 0.0, math.cos(pitch_down_rad)]


def build_stage2_scene(
    out_path: Path = DEFAULT_OUT,
    tag_png: Path = DEFAULT_TAG_PNG,
    gap_width: float = 0.50,
    drop: float = 0.15,
    takeoff_length: float = 4.0,
    occluder_lip_z_top: float | None = None,
    occluder_lip_thickness: float = 0.04,
    roughness: float = 0.0,
    far_lip_height: float = 0.0,
    seed: int = 0,
    model_name: str = "dog_bird_stage2",
) -> Path:
    from mjlab.entity.entity import Entity

    if not tag_png.is_file():
        generate_tag36h11_id0_png(tag_png)

    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)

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
        pos=[3.0, 2.0, 6.0],
        dir=[0.0, 0.0, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.85, 0.85, 0.85],
    )
    scene.worldbody.add_light(pos=[0.0, -3.0, 4.0], dir=[0.3, 0.5, -0.8], diffuse=[0.35, 0.35, 0.35])

    # 1. Gap terrain: flat takeoff x in [0, takeoff_length], gap_width, drop, flat or rough landing.
    t_cfg = GapDropTerrainCfg(
        size=(9.0, 4.0),
        takeoff_length=takeoff_length,
        gap_width_range=(gap_width, gap_width),
        drop_range=(drop, drop),
        roughness_range=(roughness, roughness),
        far_lip_height=far_lip_height,
        drop_mode="difficulty",
    )
    terrain_body = scene.worldbody.add_body(name="terrain")
    t_cfg.function(0.5, scene, np.random.default_rng(seed))

    # Optional low far-side occluder lip at the far edge of the gap (spec 09-world-and-knowledge.md):
    # occludes Dog's chin LiDAR & head D435i from seeing the sunken landing while Bird sees straight down.
    if occluder_lip_z_top is not None and occluder_lip_thickness > 0.0 and occluder_lip_z_top > -drop + 1e-3:
        lip_bottom = -drop
        lip_height = occluder_lip_z_top - lip_bottom
        lip_x_center = takeoff_length + gap_width - 0.5 * occluder_lip_thickness
        terrain_body.add_geom(
            name="far_occluder_lip",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[lip_x_center, 2.0, lip_bottom + 0.5 * lip_height],
            size=[0.5 * occluder_lip_thickness, 2.0, 0.5 * lip_height],
            rgba=[0.42, 0.39, 0.35, 1.0],
        )

    # 2. Go2 EDU ("dog/") built through mjlab's Entity (exact Plan 2 collisions/actuators).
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
    front_pos = cfg.sensor_mounts["front_rgb"]["pos"]
    depth_pos = cfg.sensor_mounts["depth_d435i"]["pos"]
    lidar_pos = cfg.sensor_mounts["lidar_l1"]["pos"]
    lidar_quat = cfg.sensor_mounts["lidar_l1"]["quat"]

    base.add_camera(name="front_rgb", pos=front_pos, xyaxes=_cam_xyaxes_from_pitch(0.0), fovy=75.0)
    base.add_camera(name="depth_d435i", pos=depth_pos, xyaxes=_cam_xyaxes_from_pitch(math.radians(15.0)), fovy=57.0)
    base.add_site(name="lidar_l1", pos=lidar_pos, quat=lidar_quat, size=[0.015, 0.015, 0.015], group=5)

    # 0.125 m x 0.125 m dorsal AprilTag plate (10x10 grid -> exact 0.100 m tag36h11 ID 0 black border).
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
    # Exact tag-center site (+Z up, +X forward on Go2 dorsal surface) for TF & bird_tag_pose.
    base.add_site(
        name="apriltag",
        pos=[0.0, 0.0, 0.064],
        quat=[1.0, 0.0, 0.0, 0.0],
        size=[0.01, 0.01, 0.01],
        group=5,
    )

    dog_frame = scene.worldbody.add_frame(name="dog_mount")
    scene.attach(go2_spec, prefix="dog/", suffix="", frame=dog_frame)

    # 3. Skydio X2 ("bird/") from Menagerie with gimbal_rgb & stereo_depth.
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


def check_scene_visibility(
    xml_path: Path,
    takeoff_xy: tuple[float, float] = (3.70, 2.0),
    takeoff_z: float = 0.32,
    near_edge_x_range: tuple[float, float] = (3.75, 4.02),
    landing_x_range: tuple[float, float] = (4.50, 5.20),
    landing_z: float = -0.40,
    landing_z_tol: float = 0.04,
    bird_scout_xyz: tuple[float, float, float] = (4.35, 2.0, 1.60),
    takeoff_yaw: float = 0.0,
) -> VisibilityReport:
    """Ray-cast Dog L1 LiDAR, Dog D435i depth camera, and Bird stereo depth from take-off/scout poses."""
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)

    # Set Dog at take-off pose & standing joints, Bird at scout pose.
    dog_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "dog/base_link")
    bird_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bird/base_link")
    dog_jnt = m.body_jntadr[dog_body]
    bird_jnt = m.body_jntadr[bird_body]
    dog_qadr = m.jnt_qposadr[dog_jnt]
    bird_qadr = m.jnt_qposadr[bird_jnt]

    cy_q, sy_q = math.cos(0.5 * takeoff_yaw), math.sin(0.5 * takeoff_yaw)
    d.qpos[dog_qadr : dog_qadr + 3] = [takeoff_xy[0], takeoff_xy[1], takeoff_z]
    d.qpos[dog_qadr + 3 : dog_qadr + 7] = [cy_q, 0.0, 0.0, sy_q]
    j_idx = 0
    for j in range(m.njnt):
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if jname.startswith("dog/") and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            d.qpos[m.jnt_qposadr[j]] = DEFAULT_GO2_Q[j_idx]
            j_idx += 1

    d.qpos[bird_qadr : bird_qadr + 3] = list(bird_scout_xyz)
    d.qpos[bird_qadr + 3 : bird_qadr + 7] = [cy_q, 0.0, 0.0, sy_q]
    mujoco.mj_forward(m, d)
    mujoco.mj_camlight(m, d)

    # Identify terrain body ID so we only count terrain hits (ignoring robot self-hits).
    terrain_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    cos_y, sin_y = math.cos(takeoff_yaw), math.sin(takeoff_yaw)

    def _to_local_uv(pt: np.ndarray) -> tuple[float, float]:
        dx = float(pt[0]) - takeoff_xy[0]
        dy = float(pt[1]) - takeoff_xy[1]
        u = takeoff_xy[0] + cos_y * dx + sin_y * dy
        v = -sin_y * dx + cos_y * dy
        return u, v

    def _is_landing_surface(pt: np.ndarray) -> bool:
        u, v = _to_local_uv(pt)
        return (
            landing_x_range[0] <= u <= landing_x_range[1]
            and -1.5 <= v <= 1.5
            and abs(pt[2] - landing_z) <= landing_z_tol
        )

    near_z = takeoff_z - 0.32

    def _is_near_edge(pt: np.ndarray) -> bool:
        u, v = _to_local_uv(pt)
        return (
            near_edge_x_range[0] <= u <= near_edge_x_range[1]
            and -0.8 <= v <= 0.8
            and abs(pt[2] - near_z) <= 0.05
        )

    # 1. Dog L1 LiDAR (360 deg x 90 deg hemisphere in lidar_l1 +Z local frame, 0.05..20 m).
    lidar_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "dog/lidar_l1")
    lidar_pos = d.site_xpos[lidar_sid].copy()
    lidar_rot = d.site_xmat[lidar_sid].reshape(3, 3).copy()
    near_edge_hits = 0
    landing_lidar_hits = 0
    geomid = np.zeros(1, dtype=np.int32)
    for el in np.linspace(0.0, 0.5 * math.pi, 36):
        ce, se = math.cos(el), math.sin(el)
        for az in np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False):
            vec_local = np.array([ce * math.cos(az), ce * math.sin(az), se], dtype=np.float64)
            vec_world = lidar_rot @ vec_local
            dist = mujoco.mj_ray(m, d, lidar_pos, vec_world, geomgroup, 1, dog_body, geomid)
            if 0.05 <= dist <= 20.0 and geomid[0] >= 0 and m.geom_bodyid[geomid[0]] == terrain_body:
                pt = lidar_pos + dist * vec_world
                if _is_near_edge(pt):
                    near_edge_hits += 1
                if _is_landing_surface(pt):
                    landing_lidar_hits += 1

    # 2. Dog D435i depth camera (86 deg x 57 deg frustum, 0.25..4.0 m, MuJoCo -Z forward).
    d435_cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "dog/depth_d435i")
    d435_pos = d.cam_xpos[d435_cid].copy()
    d435_rot = d.cam_xmat[d435_cid].reshape(3, 3).copy()
    landing_depth_hits = 0
    half_x = math.tan(math.radians(86.0 * 0.5))
    half_y = math.tan(math.radians(57.0 * 0.5))
    for u in np.linspace(-half_x, half_x, 40):
        for v in np.linspace(-half_y, half_y, 30):
            vec_local = np.array([u, v, -1.0], dtype=np.float64)
            vec_local /= np.linalg.norm(vec_local)
            vec_world = d435_rot @ vec_local
            dist = mujoco.mj_ray(m, d, d435_pos, vec_world, geomgroup, 1, dog_body, geomid)
            if 0.25 <= dist <= 4.0 and geomid[0] >= 0 and m.geom_bodyid[geomid[0]] == terrain_body:
                pt = d435_pos + dist * vec_world
                if _is_landing_surface(pt):
                    landing_depth_hits += 1

    # 3. Bird stereo depth camera (65 deg fovy, 4:3 aspect, 0.3..6.0 m).
    bird_cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "bird/stereo_depth")
    bird_pos = d.cam_xpos[bird_cid].copy()
    bird_rot = d.cam_xmat[bird_cid].reshape(3, 3).copy()
    bird_landing_hits = 0
    b_half_y = math.tan(math.radians(65.0 * 0.5))
    b_half_x = b_half_y * (4.0 / 3.0)
    for u in np.linspace(-b_half_x, b_half_x, 40):
        for v in np.linspace(-b_half_y, b_half_y, 30):
            vec_local = np.array([u, v, -1.0], dtype=np.float64)
            vec_local /= np.linalg.norm(vec_local)
            vec_world = bird_rot @ vec_local
            dist = mujoco.mj_ray(m, d, bird_pos, vec_world, geomgroup, 1, bird_body, geomid)
            if 0.3 <= dist <= 6.0 and geomid[0] >= 0 and m.geom_bodyid[geomid[0]] == terrain_body:
                pt = bird_pos + dist * vec_world
                if _is_landing_surface(pt):
                    bird_landing_hits += 1

    return VisibilityReport(
        near_edge_lidar_hits=near_edge_hits,
        landing_lidar_hits=landing_lidar_hits,
        landing_depth_hits=landing_depth_hits,
        bird_landing_hits=bird_landing_hits,
        takeoff_xy=takeoff_xy,
        landing_x_range=landing_x_range,
        landing_z=landing_z,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--gap-width", type=float, default=0.50)
    ap.add_argument("--drop", type=float, default=0.15)
    ap.add_argument("--lip-z-top", type=float, default=None)
    args = ap.parse_args()
    p = build_stage2_scene(out_path=args.out, gap_width=args.gap_width, drop=args.drop, occluder_lip_z_top=args.lip_z_top)
    rep = check_scene_visibility(p, landing_z=-args.drop)
    print(f"Built Stage 2 scene: {p}")
    print(f"Visibility report: {rep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
