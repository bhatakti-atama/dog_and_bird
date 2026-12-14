#!/usr/bin/env python3
"""Offline Blender 4.x Cycles/EEVEE replay pipeline for Dog & Bird `render_trace.bin` (Plan 11 Task 4).

Two-stage design (cleanly bridges training Python 3.11 + MuJoCo and Blender 4.x's bundled Python):
  1. Pure-Python / MuJoCo preparation (`--prepare`):
     Reads `render_trace.bin` (`[sim_t, qpos[0..nq-1]]` float64 written by C++ `MujocoSimNode`),
     runs `mujoco.mj_forward` to extract exact world-space body poses `(xpos, xquat)` at `fps`,
     triangulates `<hfield>` terrain to exact world coordinates, computes smooth EMA tracking
     camera keyframes, and writes a self-contained `bundle.npz` + `bundle_meta.json`.
  2. Headless Blender 4.x rendering (`blender --background --python training/scripts/blender_replay.py -- ...`):
     Loads `bundle.npz` (using only stdlib + `numpy` + `bpy`), builds PBR Principled BSDF biome
     materials, Nishita physical sky / overcast studio lighting, articulated Go2 + Skydio X2
     geometry, and renders Cycles or EEVEE MP4 showcase clips with zero impact on live ROS 2 RTF.

One-command invocation (auto-runs Stage 1 then spawns Blender 4.x if available):
  uv run python scripts/blender_replay.py --scene <scene.xml> --trace <render_trace.bin> \\
      --biome desert_canyon --out media/stage9_blender/desert_eevee.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


def load_render_trace(trace_path: Path | str, nq: int) -> tuple[np.ndarray, np.ndarray]:
    """Read binary `[sim_t, qpos[0..nq-1]]` little-endian float64 records from `render_trace.bin`."""
    trace_path = Path(trace_path)
    stride = 1 + int(nq)
    raw = np.fromfile(trace_path, dtype="<f8")
    n_rows = len(raw) // stride
    if n_rows == 0:
        raise ValueError(f"Empty or truncated render_trace.bin at {trace_path} (nq={nq})")
    arr = raw[: n_rows * stride].reshape(n_rows, stride)
    return arr[:, 0].copy(), arr[:, 1:].copy()


def mujoco_quat_to_blender(wxyz: np.ndarray) -> tuple[float, float, float, float]:
    """Normalize a MuJoCo `(w, x, y, z)` quaternion for Blender's `(w, x, y, z)` convention."""
    q = np.asarray(wxyz, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    q = q / norm
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def load_hfield_mesh_data(
    bin_path: Path | str,
    size: tuple[float, float, float, float],
    pos: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Read a MuJoCo binary float32 `.bin` `<hfield>` and triangulate it into world `(verts, faces)`."""
    bin_path = Path(bin_path)
    with open(bin_path, "rb") as f:
        nrow, ncol = struct.unpack("<ii", f.read(8))
        grid = np.frombuffer(f.read(nrow * ncol * 4), dtype="<f4").reshape(nrow, ncol)

    rx, ry, elev_z, _base_z = (float(s) for s in size)
    px, py, pz = (float(p) for p in pos)
    xs = np.linspace(px - rx, px + rx, ncol, dtype=np.float32)
    ys = np.linspace(py - ry, py + ry, nrow, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    zz = (pz + elev_z * grid).astype(np.float32)
    verts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

    # Vectorized quad-to-triangle indexing matching MuJoCo's hfield grid layout.
    r_idx = np.arange(nrow - 1, dtype=np.int32)[:, None]
    c_idx = np.arange(ncol - 1, dtype=np.int32)[None, :]
    v00 = (r_idx * ncol + c_idx).ravel()
    v10 = v00 + 1
    v01 = v00 + ncol
    v11 = v01 + 1
    f1 = np.stack([v00, v10, v11], axis=-1)
    f2 = np.stack([v00, v11, v01], axis=-1)
    faces = np.concatenate([f1, f2], axis=0).astype(np.int32)
    return verts, faces


def compute_tracking_camera_keyframes(
    dog_xyz: np.ndarray,
    bird_xyz: np.ndarray,
    *,
    mode: str = "hero",
    smooth_alpha: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth EMA-filtered `(eye_xyz, target_xyz)` camera keyframes tracking Dog & Bird."""
    dog = np.asarray(dog_xyz, dtype=np.float64)
    bird = np.asarray(bird_xyz, dtype=np.float64)
    n = len(dog)
    raw_tgt = 0.72 * dog + 0.28 * np.column_stack([bird[:, 0], bird[:, 1], np.minimum(bird[:, 2], dog[:, 2] + 1.8)])
    if mode == "side":
        offset = np.array([0.4, -4.8, 1.35], dtype=np.float64)
    elif mode == "overhead":
        offset = np.array([-2.2, -3.5, 4.6], dtype=np.float64)
    else:  # hero 3/4 tilt chase
        offset = np.array([-2.6, -3.4, 2.05], dtype=np.float64)

    raw_eye = dog + offset[None, :]
    raw_eye[:, 2] = np.maximum(raw_eye[:, 2], 1.15)

    eyes = np.zeros((n, 3), dtype=np.float64)
    targets = np.zeros((n, 3), dtype=np.float64)
    eyes[0] = raw_eye[0]
    targets[0] = raw_tgt[0]
    for i in range(1, n):
        eyes[i] = (1.0 - smooth_alpha) * eyes[i - 1] + smooth_alpha * raw_eye[i]
        targets[i] = (1.0 - smooth_alpha) * targets[i - 1] + smooth_alpha * raw_tgt[i]
    return eyes, targets


def extract_body_trajectories(
    scene_xml: Path | str,
    trace_path: Path | str,
    *,
    fps: int = 30,
    max_seconds: float | None = None,
) -> dict[str, Any]:
    """Extract world-space body trajectories, geom primitives, and `<hfield>` meshes using MuJoCo FK."""
    import mujoco

    scene_xml = Path(scene_xml).resolve()
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)

    times_raw, qpos_raw = load_render_trace(trace_path, nq=m.nq)
    t0 = float(times_raw[0])
    t_end = float(times_raw[-1])
    if max_seconds is not None:
        t_end = min(t_end, t0 + float(max_seconds))

    sample_times = np.arange(t0, t_end + 1e-6, 1.0 / float(fps), dtype=np.float64)
    indices = np.searchsorted(times_raw, sample_times, side="left")
    indices = np.clip(indices, 0, len(times_raw) - 1)
    n_frames = len(indices)

    # Track all articulated dog/, bird/, and dynamic debris_ bodies.
    tracked_bodies: list[tuple[int, str]] = []
    for bid in range(1, m.nbody):
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname.startswith(("dog/", "bird/", "debris_")):
            tracked_bodies.append((bid, bname))

    body_pos = {name: np.zeros((n_frames, 3), dtype=np.float32) for _, name in tracked_bodies}
    body_quat = {name: np.zeros((n_frames, 4), dtype=np.float32) for _, name in tracked_bodies}

    for fi, idx in enumerate(indices):
        d.qpos[:] = qpos_raw[idx]
        mujoco.mj_forward(m, d)
        for bid, bname in tracked_bodies:
            body_pos[bname][fi] = d.xpos[bid].astype(np.float32)
            body_quat[bname][fi] = d.xquat[bid].astype(np.float32)

    # Collect local geom shapes per tracked body so Blender can render exact robot silhouettes.
    body_geoms: dict[str, list[dict[str, Any]]] = {name: [] for _, name in tracked_bodies}
    for gid in range(m.ngeom):
        bid = int(m.geom_bodyid[gid])
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname not in body_geoms:
            continue
        gtype = int(m.geom_type[gid])
        # Include visual or collision primitives (skip invisible sites).
        if gtype in (
            int(mujoco.mjtGeom.mjGEOM_BOX),
            int(mujoco.mjtGeom.mjGEOM_SPHERE),
            int(mujoco.mjtGeom.mjGEOM_CAPSULE),
            int(mujoco.mjtGeom.mjGEOM_CYLINDER),
            int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
        ):
            body_geoms[bname].append(
                {
                    "type": gtype,
                    "pos": m.geom_pos[gid].tolist(),
                    "quat": m.geom_quat[gid].tolist(),
                    "size": m.geom_size[gid].tolist(),
                    "rgba": m.geom_rgba[gid].tolist(),
                }
            )

    # Extract <hfield> geometries directly from compiled MjModel (zero path ambiguity).
    hfields: list[dict[str, Any]] = []
    for gid in range(m.ngeom):
        if m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_HFIELD:
            continue
        hid = int(m.geom_dataid[gid])
        nr = int(m.hfield_nrow[hid])
        nc = int(m.hfield_ncol[hid])
        adr = int(m.hfield_adr[hid])
        grid = m.hfield_data[adr : adr + nr * nc].reshape(nr, nc).astype(np.float32)
        rx, ry, elev_z, _ = (float(v) for v in m.hfield_size[hid])
        px, py, pz = (float(v) for v in m.geom_pos[gid])
        xs = np.linspace(px - rx, px + rx, nc, dtype=np.float32)
        ys = np.linspace(py - ry, py + ry, nr, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        zz = (pz + elev_z * grid).astype(np.float32)
        verts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
        r_idx = np.arange(nr - 1, dtype=np.int32)[:, None]
        c_idx = np.arange(nc - 1, dtype=np.int32)[None, :]
        v00 = (r_idx * nc + c_idx).ravel()
        faces = np.concatenate(
            [np.stack([v00, v00 + 1, v00 + nc + 1], axis=-1), np.stack([v00, v00 + nc + 1, v00 + nc], axis=-1)],
            axis=0,
        ).astype(np.int32)
        hfields.append(
            {
                "name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_HFIELD, hid) or f"hfield_{hid}",
                "verts": verts,
                "faces": faces,
                "pos": [px, py, pz],
                "size": m.hfield_size[hid].tolist(),
            }
        )

    bodies_out = {
        name: {"pos": body_pos[name], "quat": body_quat[name], "geoms": body_geoms[name]}
        for _, name in tracked_bodies
    }
    return {
        "fps": int(fps),
        "times": sample_times,
        "bodies": bodies_out,
        "hfields": hfields,
    }


def save_blender_bundle(
    scene_xml: Path | str,
    trace_path: Path | str,
    bundle_npz: Path | str,
    *,
    fps: int = 30,
    camera_mode: str = "hero",
    max_seconds: float | None = None,
) -> tuple[Path, Path]:
    """Prepare and save a self-contained `(bundle.npz, bundle_meta.json)` for headless Blender 4.x."""
    traj = extract_body_trajectories(scene_xml, trace_path, fps=fps, max_seconds=max_seconds)
    dog_xyz = traj["bodies"]["dog/base_link"]["pos"]
    bird_xyz = traj["bodies"]["bird/base_link"]["pos"]
    cam_eyes, cam_targets = compute_tracking_camera_keyframes(dog_xyz, bird_xyz, mode=camera_mode)

    bundle_npz = Path(bundle_npz)
    bundle_npz.parent.mkdir(parents=True, exist_ok=True)
    meta_json = bundle_npz.with_suffix(".json")

    arrays: dict[str, np.ndarray] = {
        "times": traj["times"],
        "cam_eyes": cam_eyes.astype(np.float32),
        "cam_targets": cam_targets.astype(np.float32),
    }
    meta: dict[str, Any] = {
        "fps": traj["fps"],
        "n_frames": len(traj["times"]),
        "bodies": [],
        "hfields": [],
    }
    for idx, (bname, bdata) in enumerate(traj["bodies"].items()):
        arrays[f"bpos_{idx}"] = bdata["pos"]
        arrays[f"bquat_{idx}"] = bdata["quat"]
        meta["bodies"].append({"idx": idx, "name": bname, "geoms": bdata["geoms"]})
    for idx, hf in enumerate(traj["hfields"]):
        arrays[f"hf_verts_{idx}"] = hf["verts"]
        arrays[f"hf_faces_{idx}"] = hf["faces"]
        meta["hfields"].append({"idx": idx, "name": hf["name"], "pos": hf["pos"], "size": hf["size"]})

    np.savez_compressed(bundle_npz, **arrays)
    meta_json.write_text(json.dumps(meta, indent=2) + "\n")
    return bundle_npz, meta_json


def _render_in_blender(
    bundle_npz: Path,
    out_mp4: Path,
    *,
    biome: str = "desert_canyon",
    engine: str = "BLENDER_EEVEE",
    width: int = 1280,
    height: int = 720,
    samples: int = 16,
    frame_step: int = 1,
) -> None:
    """Build PBR scene and render MP4 inside headless Blender 4.x (`bpy`)."""
    import bpy
    from mathutils import Quaternion, Vector

    meta = json.loads(bundle_npz.with_suffix(".json").read_text())
    data = np.load(bundle_npz)
    fps = int(meta["fps"])
    n_frames = int(meta["n_frames"])

    # Reset factory empty scene.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = engine
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = n_frames
    scene.frame_step = max(1, int(frame_step))
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_mp4.resolve())

    if engine == "CYCLES":
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
    else:
        scene.eevee.taa_render_samples = samples

    # Biome palette & physical sky lighting.
    palettes = {
        "desert_canyon": ((0.55, 0.31, 0.17, 1.0), (0.72, 0.56, 0.42, 1.0), 4.5, math.radians(32)),
        "alpine_scree": ((0.30, 0.34, 0.39, 1.0), (0.64, 0.74, 0.86, 1.0), 4.0, math.radians(42)),
        "urban_rubble": ((0.34, 0.34, 0.33, 1.0), (0.62, 0.64, 0.66, 1.0), 3.2, math.radians(55)),
    }
    terr_col, sky_col, sun_energy, sun_elev = palettes.get(biome, palettes["desert_canyon"])

    world = bpy.data.worlds.new("DogBirdWorld")
    scene.world = world
    world.use_nodes = True
    wnodes = world.node_tree.nodes
    wlinks = world.node_tree.links
    wnodes.clear()
    out_w = wnodes.new("ShaderNodeOutputWorld")
    bg = wnodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = sky_col
    bg.inputs["Strength"].default_value = 0.85
    wlinks.new(bg.outputs["Background"], out_w.inputs["Surface"])

    # Sun light
    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = sun_energy
    sun_obj = bpy.data.objects.new("Sun", sun_data)
    bpy.context.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.pi / 2 - sun_elev, 0.25, -0.65)

    # Procedural PBR terrain material
    tmat = bpy.data.materials.new(f"{biome}_pbr")
    tmat.use_nodes = True
    tn = tmat.node_tree.nodes
    tl = tmat.node_tree.links
    bsdf = tn.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = terr_col
    bsdf.inputs["Roughness"].default_value = 0.88
    noise = tn.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 12.0
    noise.inputs["Detail"].default_value = 8.0
    bump = tn.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    tl.new(noise.outputs["Fac"], bump.inputs["Height"])
    tl.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Build <hfield> terrain meshes
    for hf in meta["hfields"]:
        idx = hf["idx"]
        verts = data[f"hf_verts_{idx}"].tolist()
        faces = data[f"hf_faces_{idx}"].tolist()
        mesh = bpy.data.meshes.new(hf["name"])
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(hf["name"], mesh)
        bpy.context.collection.objects.link(obj)
        obj.data.materials.append(tmat)

    # Target pad marker at (10.20, 0.0, 0.145)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.42, depth=0.015, location=(10.20, 0.0, 0.145))
    pad = bpy.context.active_object
    pad.name = "gps_target_pad"
    pmat = bpy.data.materials.new("target_green")
    pmat.use_nodes = True
    pmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.12, 0.85, 0.30, 1.0)
    pad.data.materials.append(pmat)

    # Materials for Dog, Bird, and Debris
    def _make_mat(name: str, rgba: tuple[float, float, float, float], rough: float = 0.35) -> Any:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = rgba
        b.inputs["Roughness"].default_value = rough
        return m

    dog_mat = _make_mat("go2_body", (0.14, 0.16, 0.20, 1.0), 0.32)
    dog_accent = _make_mat("go2_silver", (0.76, 0.78, 0.82, 1.0), 0.28)
    bird_mat = _make_mat("skydio_blue", (0.10, 0.48, 0.90, 1.0), 0.30)
    debris_mat = _make_mat("urban_debris", (0.48, 0.47, 0.45, 1.0), 0.90)

    # Create animated body empties + child primitives
    for binfo in meta["bodies"]:
        idx = binfo["idx"]
        bname = binfo["name"]
        empty = bpy.data.objects.new(bname, None)
        empty.rotation_mode = "QUATERNION"
        bpy.context.collection.objects.link(empty)

        if bname.startswith("dog/"):
            mat = dog_accent if "base" in bname else dog_mat
        elif bname.startswith("bird/"):
            mat = bird_mat
        else:
            mat = debris_mat

        geoms = binfo["geoms"]
        if not geoms and bname in ("dog/base_link", "bird/base_link"):
            geoms = [{"type": 6, "pos": [0, 0, 0], "quat": [1, 0, 0, 0], "size": [0.18, 0.09, 0.06], "rgba": [0.5, 0.5, 0.5, 1]}]

        for gi, g in enumerate(geoms):
            gtype = int(g["type"])
            sx, sy, sz = (float(v) for v in g["size"])
            if gtype == 2:  # sphere
                bpy.ops.mesh.primitive_uv_sphere_add(radius=max(sx, 0.015), segments=12, ring_count=8)
            elif gtype in (3, 5):  # capsule / cylinder
                bpy.ops.mesh.primitive_cylinder_add(radius=max(sx, 0.015), depth=max(2.0 * sy, 0.03), vertices=12)
            else:  # box / ellipsoid
                bpy.ops.mesh.primitive_cube_add(size=2.0)
                bpy.context.active_object.scale = (max(sx, 0.015), max(sy, 0.015), max(sz, 0.015))
            gobj = bpy.context.active_object
            gobj.name = f"{bname}_g{gi}"
            gobj.parent = empty
            gobj.location = tuple(g["pos"])
            gobj.rotation_mode = "QUATERNION"
            gobj.rotation_quaternion = Quaternion(mujoco_quat_to_blender(np.array(g["quat"])))
            gobj.data.materials.append(mat)

        pos_arr = data[f"bpos_{idx}"]
        quat_arr = data[f"bquat_{idx}"]
        for fi in range(n_frames):
            frame = fi + 1
            empty.location = tuple(float(v) for v in pos_arr[fi])
            empty.rotation_quaternion = Quaternion(mujoco_quat_to_blender(quat_arr[fi]))
            empty.keyframe_insert(data_path="location", frame=frame)
            empty.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    # Smooth tracking camera
    cam_data = bpy.data.cameras.new("HeroCam")
    cam_data.lens = 32.0
    cam_obj = bpy.data.objects.new("HeroCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    eyes = data["cam_eyes"]
    targets = data["cam_targets"]
    cam_obj.rotation_mode = "QUATERNION"
    for fi in range(n_frames):
        frame = fi + 1
        eye = Vector(tuple(float(v) for v in eyes[fi]))
        tgt = Vector(tuple(float(v) for v in targets[fi]))
        direction = (tgt - eye).normalized()
        cam_obj.location = eye
        cam_obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")
        cam_obj.keyframe_insert(data_path="location", frame=frame)
        cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    bpy.ops.render.render(animation=True)
    print(f"[blender_replay] Rendered {out_mp4} ({n_frames} frames @ {fps} fps, engine={engine})")


def main(argv: list[str] | None = None) -> int:
    # Blender passes script args after "--"
    if argv is None:
        raw_argv = sys.argv[1:]
        if "--" in raw_argv:
            argv = raw_argv[raw_argv.index("--") + 1 :]
        else:
            argv = raw_argv

    ap = argparse.ArgumentParser(description="Offline Blender 4.x replay for Dog & Bird render_trace.bin")
    ap.add_argument("--scene", type=Path, default=None, help="MuJoCo MJCF scene XML")
    ap.add_argument("--trace", type=Path, default=None, help="Binary render_trace.bin")
    ap.add_argument("--bundle", type=Path, default=None, help="Prepared bundle.npz path")
    ap.add_argument("--out", type=Path, default=None, help="Output MP4 path")
    ap.add_argument("--biome", type=str, default="desert_canyon")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--camera", type=str, default="hero", choices=("hero", "side", "overhead"))
    ap.add_argument("--engine", type=str, default="BLENDER_EEVEE", choices=("BLENDER_EEVEE", "CYCLES"))
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args(argv)

    # Inside Blender?
    in_blender = False
    try:
        import bpy  # noqa: F401
        in_blender = True
    except ImportError:
        in_blender = False

    if in_blender:
        if args.bundle is None or args.out is None:
            raise SystemExit("Inside Blender, --bundle and --out are required")
        _render_in_blender(
            args.bundle,
            args.out,
            biome=args.biome,
            engine=args.engine,
            width=args.width,
            height=args.height,
            samples=args.samples,
            frame_step=args.frame_step,
        )
        return 0

    # Outside Blender: prepare bundle from MuJoCo scene + render_trace.bin
    if args.scene is None or args.trace is None:
        raise SystemExit("Outside Blender, --scene and --trace are required")
    bundle_path = args.bundle or (
        args.out.with_suffix(".npz") if args.out is not None else args.trace.with_name("blender_bundle.npz")
    )
    save_blender_bundle(
        args.scene,
        args.trace,
        bundle_path,
        fps=args.fps,
        camera_mode=args.camera,
        max_seconds=args.max_seconds,
    )
    print(f"[blender_replay] Prepared bundle: {bundle_path}")

    if args.prepare_only or args.out is None:
        return 0

    blender_bin = shutil.which("blender")
    if not blender_bin:
        print("[blender_replay] WARNING: blender binary not found on PATH; skipping headless render.")
        return 0

    cmd = [
        blender_bin,
        "--background",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--bundle",
        str(bundle_path.resolve()),
        "--out",
        str(args.out.resolve()),
        "--biome",
        args.biome,
        "--engine",
        args.engine,
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--samples",
        str(args.samples),
        "--frame-step",
        str(args.frame_step),
    ]
    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
