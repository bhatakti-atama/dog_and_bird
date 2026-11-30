#!/usr/bin/env python3
"""Assemble Stage 1 combined MuJoCo scene: Go2 EDU (dog/) + Skydio X2 (bird/) + 0.50 m gap terrain.

Uses mjlab's `stand_jump_entity_cfg()` for the Go2 so collisions, joint limits, and DC-motor
actuators match Plan 2 training bit-for-bit, attaches Dog cameras at the URDF poses in
`config/robots/go2_edu.yaml`, adds a 12 cm visual AprilTag dorsal plate on `dog/base_link`,
and attaches Menagerie's Skydio X2 under `bird/`.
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

from dogbird_training.robot_config import DEFAULT_ROBOT_CONFIG, load_robot_config  # noqa: E402
from dogbird_training.tasks.stand_jump import stand_jump_entity_cfg, stand_jump_env_cfg  # noqa: E402
from dogbird_training.terrains import GapDropTerrainCfg  # noqa: E402

X2_XML = Path(__file__).resolve().parents[1] / "assets" / "skydio_x2" / "x2.xml"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "scenes" / "stage1_gap_050.xml"


def _cam_xyaxes_from_pitch(pitch_down_rad: float) -> list[float]:
    """MuJoCo camera looks along -Z, +X right, +Y up. Forward (+x body) pitched down by pitch_down_rad."""
    # Right = -y_body = (0, -1, 0)
    # Up = (sin(p), 0, cos(p)) -> Look = Right x Up = (-cos(p), 0, sin(p)) => -Look = (+cos(p), 0, -sin(p))
    return [0.0, -1.0, 0.0, math.sin(pitch_down_rad), 0.0, math.cos(pitch_down_rad)]


def build_stage1_scene(
    out_path: Path = DEFAULT_OUT,
    gap_width: float = 0.50,
    drop: float = 0.15,
    takeoff_length: float = 4.0,
) -> Path:
    from mjlab.entity.entity import Entity

    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)

    scene = mujoco.MjSpec()
    scene.modelname = "dog_bird_stage1"
    scene.visual.global_.offwidth = 640
    scene.visual.global_.offheight = 480
    scene.option.timestep = 0.005
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    scene.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    scene.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL

    # Skybox & lighting for clear RGB camera views.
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
        diffuse=[0.8, 0.8, 0.8],
    )
    scene.worldbody.add_light(pos=[0.0, -3.0, 4.0], dir=[0.3, 0.5, -0.8], diffuse=[0.4, 0.4, 0.4])

    # 1. Gap terrain: flat takeoff (length 4.0 m, x in [0, 4.0]), 0.50 m gap, 0.15 m drop, flat landing.
    t_cfg = GapDropTerrainCfg(
        size=(9.0, 4.0),
        takeoff_length=takeoff_length,
        gap_width_range=(gap_width, gap_width),
        drop_range=(drop, drop),
        roughness_range=(0.0, 0.0),
        drop_mode="coupled",
    )
    scene.worldbody.add_body(name="terrain")
    t_cfg.function(0.5, scene, np.random.default_rng(0))

    # 2. Go2 EDU ("dog/") built through mjlab's Entity (exact Plan 2 collisions/actuators).
    go2_entity = Entity(stand_jump_entity_cfg())
    go2_spec = go2_entity.spec
    go2_meshdir = Path(go2_spec.modelfiledir) / go2_spec.meshdir
    for mesh in go2_spec.meshes:
        if mesh.file and not os.path.isabs(mesh.file):
            mesh.file = str((go2_meshdir / mesh.file).resolve())
    go2_spec.meshdir = ""
    # Remove Go2's own keyframe so top-level scene compiles cleanly with combined qpos.
    for k in list(go2_spec.keys):
        go2_spec.delete(k)

    base = go2_spec.body("base_link")
    # Mount Dog cameras at exact config/robots/go2_edu.yaml poses.
    front_pos = cfg.sensor_mounts["front_rgb"]["pos"]
    depth_pos = cfg.sensor_mounts["depth_d435i"]["pos"]
    lidar_pos = cfg.sensor_mounts["lidar_l1"]["pos"]
    lidar_quat = cfg.sensor_mounts["lidar_l1"]["quat"]

    base.add_camera(name="front_rgb", pos=front_pos, xyaxes=_cam_xyaxes_from_pitch(0.0), fovy=75.0)
    base.add_camera(name="depth_d435i", pos=depth_pos, xyaxes=_cam_xyaxes_from_pitch(math.radians(15.0)), fovy=57.0)
    base.add_site(name="lidar_l1", pos=lidar_pos, quat=lidar_quat, size=[0.015, 0.015, 0.015], group=5)

    # 12 cm dorsal AprilTag plate (visual only, group 2) on Go2's back for Bird tracking.
    base.add_geom(
        name="apriltag_plate",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.062],
        size=[0.06, 0.06, 0.002],
        rgba=[0.95, 0.95, 0.95, 1.0],
        contype=0,
        conaffinity=0,
        mass=0.0,
        group=2,
    )
    base.add_geom(
        name="apriltag_inner",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0642],
        size=[0.042, 0.042, 0.0005],
        rgba=[0.08, 0.08, 0.08, 1.0],
        contype=0,
        conaffinity=0,
        mass=0.0,
        group=2,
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
    # Rename x2 body -> base_link so prefixed frame is bird/base_link (matching AGENTS.md).
    x2_spec.body("x2").name = "base_link"
    x2_spec.body("base_link").pos = [0.0, 0.0, 0.0]

    bird_frame = scene.worldbody.add_frame(name="bird_mount")
    scene.attach(x2_spec, prefix="bird/", suffix="", frame=bird_frame)

    # Verify compilation & set clean initial keyframe (Dog at x=2.0, y=2.0, Bird hovering at x=2.5, y=1.2, z=1.8).
    model = scene.compile()
    stand_jump_env_cfg(play=True).sim.mujoco.apply(model)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    xml_text = scene.to_xml()
    out_path.write_text(xml_text)
    # Smoke-test reloading directly from the written XML file.
    reloaded = mujoco.MjModel.from_xml_path(str(out_path))
    assert reloaded.njnt == model.njnt
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--gap-width", type=float, default=0.50)
    ap.add_argument("--drop", type=float, default=0.15)
    args = ap.parse_args()
    p = build_stage1_scene(out_path=args.out, gap_width=args.gap_width, drop=args.drop)
    print(f"Built Stage 1 scene: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
