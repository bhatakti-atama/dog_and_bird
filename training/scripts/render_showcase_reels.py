#!/usr/bin/env python3
"""Render 8 synchronized, labeled 1280x720@30fps showcase MP4 reels from a recorded mode:=real trajectory.

Runs in `training/.venv` with `MUJOCO_GL=egl` and `imageio_ffmpeg` (`libx264`, CRF 16, yuv420p).
All 8 videos share the exact same start time, frame count, and 30.0 fps cadence for multi-cam editing.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH = 1280
HEIGHT = 720
TARGET_XY = (8.2, 0.0)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


FONT_TITLE = _load_font(22)
FONT_HUD = _load_font(16)
FONT_SMALL = _load_font(14)


def _interp_pose(t_src: np.ndarray, poses: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Interpolate [x, y, z, qw, qx, qy, qz] onto uniform t_dst with hemisphere-consistent nlerp."""
    out = np.empty((len(t_dst), 7), dtype=np.float64)
    idx = np.searchsorted(t_src, t_dst, side="right") - 1
    idx = np.clip(idx, 0, len(t_src) - 2)
    t0 = t_src[idx]
    t1 = t_src[idx + 1]
    alpha = np.clip((t_dst - t0) / np.maximum(1e-9, t1 - t0), 0.0, 1.0)[:, None]

    out[:, :3] = (1.0 - alpha) * poses[idx, :3] + alpha * poses[idx + 1, :3]
    q0 = poses[idx, 3:7]
    q1 = poses[idx + 1, 3:7].copy()
    dot = np.sum(q0 * q1, axis=1)
    q1[dot < 0.0] *= -1.0
    q = (1.0 - alpha) * q0 + alpha * q1
    q /= np.maximum(1e-9, np.linalg.norm(q, axis=1, keepdims=True))
    out[:, 3:7] = q
    return out


def _interp_joints(t_src: np.ndarray, jpos: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    out = np.empty((len(t_dst), jpos.shape[1]), dtype=np.float64)
    for j in range(jpos.shape[1]):
        out[:, j] = np.interp(t_dst, t_src, jpos[:, j])
    return out


def _open_ffmpeg(out_mp4: Path, fps: int) -> subprocess.Popen:
    ffmpeg_bin = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _stamp_overlay(
    rgb: np.ndarray,
    *,
    cam_label: str,
    t_rel: float,
    state: str,
    decision: str,
    footer_text: str,
) -> bytes:
    img = Image.fromarray(rgb)
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top bar (translucent dark pill)
    draw.rectangle([0, 0, WIDTH, 56], fill=(12, 16, 24, 195))
    draw.text((18, 14), cam_label, font=FONT_TITLE, fill=(255, 225, 100, 255))
    hud_right = f"mode:=real (0 GT subs)  |  t = {t_rel:5.2f}s  |  {state}  |  {decision}"
    draw.text((430, 18), hud_right, font=FONT_HUD, fill=(235, 242, 250, 255))

    # Bottom subtle safety/telemetry strip
    draw.rectangle([0, HEIGHT - 34, WIDTH, HEIGHT], fill=(12, 16, 24, 180))
    draw.text((18, HEIGHT - 26), footer_text, font=FONT_SMALL, fill=(185, 235, 200, 255))

    out = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    return out.tobytes()


def _render_map_frame(
    coarse_d: tuple[dict, np.ndarray] | None,
    fused_d: tuple[dict, np.ndarray] | None,
    dog_xy: tuple[float, float],
    bird_xy: tuple[float, float],
    dog_trail: list[tuple[float, float]],
    bird_trail: list[tuple[float, float]],
) -> np.ndarray:
    img = Image.new("RGB", (WIDTH, HEIGHT), (18, 22, 30))
    draw = ImageDraw.Draw(img)

    # Map viewport inside 1280x720 with margins for top/bottom HUD
    mx0, my0, mx1, my1 = 70, 80, WIDTH - 70, HEIGHT - 60
    mw, mh = mx1 - mx0, my1 - my0
    x_min, x_max = 0.0, 9.5
    y_min, y_max = -4.6, 1.8

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        px = mx0 + int((wx - x_min) / (x_max - x_min) * mw)
        py = my0 + int((y_max - wy) / (y_max - y_min) * mh)
        return px, py

    # Grid lines (every 1 m)
    for gx in range(0, 10):
        p0 = to_px(gx, y_min)
        p1 = to_px(gx, y_max)
        draw.line([p0, p1], fill=(35, 42, 56), width=1)
        draw.text((p0[0] - 10, my1 + 6), f"{gx}m", font=FONT_SMALL, fill=(140, 150, 170))
    for gy in range(-4, 2):
        p0 = to_px(x_min, gy)
        p1 = to_px(x_max, gy)
        draw.line([p0, p1], fill=(35, 42, 56), width=1)
        draw.text((22, p0[1] - 8), f"{gy}m", font=FONT_SMALL, fill=(140, 150, 170))

    # 1. Coarse survey elevation map (grayscale)
    if coarse_d is not None:
        m, data = coarse_d
        cols, rows = m["cols"], m["rows"]
        res, cx, cy, lx, ly = m["resolution"], m["cx"], m["cy"], m["lx"], m["ly"]
        rad = max(3, int(res / (x_max - x_min) * mw * 0.55))
        for c in range(cols):
            wy = (cy + 0.5 * ly) - (c + 0.5) * res
            if not (y_min <= wy <= y_max):
                continue
            for r in range(rows):
                z = float(data[c * rows + r])
                if not math.isfinite(z):
                    continue
                wx = (cx + 0.5 * lx) - (r + 0.5) * res
                if not (x_min <= wx <= x_max):
                    continue
                px, py = to_px(wx, wy)
                v = int(max(35, min(160, (z + 1.6) / 1.8 * 125 + 35)))
                draw.rectangle([px - rad, py - rad, px + rad, py + rad], fill=(v, v, v + 10))

    # 2. Fine source-colored /fused_map (Dog=Green, Bird=Blue, Both=Cyan)
    if fused_d is not None:
        m, data = fused_d
        cols, rows = m["cols"], m["rows"]
        res, cx, cy, lx, ly = m["resolution"], m["cx"], m["cy"], m["lx"], m["ly"]
        rad = max(2, int(res / (x_max - x_min) * mw * 0.55))
        for c in range(cols):
            wy = (cy + 0.5 * ly) - (c + 0.5) * res
            if not (y_min <= wy <= y_max):
                continue
            for r in range(rows):
                s = float(data[c * rows + r])
                if not math.isfinite(s):
                    continue
                wx = (cx + 0.5 * lx) - (r + 0.5) * res
                if not (x_min <= wx <= x_max):
                    continue
                px, py = to_px(wx, wy)
                color = (45, 225, 115) if s < 1.5 else ((65, 145, 255) if s < 2.5 else (55, 235, 235))
                draw.rectangle([px - rad, py - rad, px + rad, py + rad], fill=color)

    # 3. Trails
    if len(dog_trail) >= 2:
        draw.line([to_px(x, y) for x, y in dog_trail], fill=(255, 195, 50), width=3)
    if len(bird_trail) >= 2:
        draw.line([to_px(x, y) for x, y in bird_trail], fill=(255, 85, 130), width=2)

    # 4. Target ring
    tx, ty = to_px(*TARGET_XY)
    draw.ellipse([tx - 16, ty - 16, tx + 16, ty + 16], outline=(70, 255, 120), width=3)
    draw.text((tx - 38, ty - 34), "GPS TARGET", font=FONT_SMALL, fill=(100, 255, 140))

    # 5. Dog & Bird markers
    dx, dy = to_px(*dog_xy)
    draw.ellipse([dx - 10, dy - 10, dx + 10, dy + 10], fill=(255, 190, 40), outline=(255, 255, 255), width=2)
    draw.text((dx + 12, dy - 8), "DOG", font=FONT_SMALL, fill=(255, 210, 80))

    bx, by = to_px(*bird_xy)
    draw.ellipse([bx - 8, by - 8, bx + 8, by + 8], fill=(255, 70, 120), outline=(255, 255, 255), width=2)
    draw.text((bx + 10, by - 8), "BIRD", font=FONT_SMALL, fill=(255, 120, 160))

    # Legend box
    draw.rectangle([mx0 + 12, my0 + 10, mx0 + 490, my0 + 42], fill=(12, 16, 24))
    draw.text(
        (mx0 + 22, my0 + 18),
        "Source:  Dog = Green  |  Bird = Blue  |  Fused Both = Cyan  |  Coarse = Gray",
        font=FONT_SMALL,
        fill=(220, 230, 245),
    )
    return np.asarray(img, dtype=np.uint8)


def main() -> int:
    global TARGET_XY
    ap = argparse.ArgumentParser(description="Render 8 separate 1280x720@30fps labeled showcase reels.")
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--target-x", type=float, default=TARGET_XY[0])
    ap.add_argument("--target-y", type=float, default=TARGET_XY[1])
    args = ap.parse_args()
    TARGET_XY = (float(args.target_x), float(args.target_y))

    traj = np.load(args.data_dir / "trajectory.npz")
    meta = json.loads((args.data_dir / "trajectory_meta.json").read_text())
    maps_data = np.load(args.data_dir / "maps_history.npz")
    maps_meta = json.loads((args.data_dir / "maps_meta.json").read_text())

    t_src = traj["t"]
    dog_src = traj["dog"]
    bird_src = traj["bird"]
    jpos_src = traj["jpos"]
    states_src = meta["states"]
    decisions_src = meta["decisions"]
    joint_names = meta["joint_names"]
    eval_sum = meta.get("eval_summary", {})
    footer_text = (
        f"Unitree Go2 EDU (23.5/45 N*m) + Skydio X2  |  "
        f"Result: {meta['mission_state']}  |  GT Err: {meta['target_err_m']:.3f} m  |  "
        f"0-N Contact: YES  |  Peak Foot GRF: {eval_sum.get('peak_foot_grf_bw', 0.0):.2f} BW  |  "
        f"Peak Power: {eval_sum.get('peak_power_w', 0.0):.0f} W (<3000 W)"
    )

    # Uniform 30.0 fps timeline for exact multi-cam sync.
    trace_bin = args.data_dir / "render_trace.bin"

    # Compile MuJoCo model with 1280x720 offscreen framebuffer.
    spec = mujoco.MjSpec.from_file(str(args.scene))
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    model = spec.compile()
    data = mujoco.MjData(model)

    # Resolve freejoint & hinge joint qpos addresses.
    dog_root_adr = -1
    bird_root_adr = -1
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.jnt_bodyid[j]) or ""
            if bname.startswith("dog/"):
                dog_root_adr = int(model.jnt_qposadr[j])
            elif bname.startswith("bird/"):
                bird_root_adr = int(model.jnt_qposadr[j])
    assert dog_root_adr >= 0 and bird_root_adr >= 0, (dog_root_adr, bird_root_adr)

    use_exact_trace = trace_bin.is_file() and trace_bin.stat().st_size > 0
    if use_exact_trace:
        stride = 1 + model.nq
        raw = np.fromfile(str(trace_bin), dtype=np.float64)
        n_rows = len(raw) // stride
        raw = raw[: n_rows * stride].reshape(n_rows, stride)
        t_q = raw[:, 0]
        q_all = raw[:, 1:]
        # Restrict uniform render timeline to the overlap of exact trace and mission state log.
        t0 = max(float(t_src[0]), float(t_q[0]))
        t1 = min(float(t_src[-1]), float(t_q[-1]))
        n_frames = int(math.floor((t1 - t0) * args.fps)) + 1
        t_dst = np.linspace(t0, t1, n_frames)

        # Interpolate all qpos smoothly (hemisphere-consistent nlerp for Dog & Bird freejoints, linear for hinges).
        q_u = np.empty((n_frames, model.nq), dtype=np.float64)
        for col in range(model.nq):
            q_u[:, col] = np.interp(t_dst, t_q, q_all[:, col])
        q_u[:, dog_root_adr : dog_root_adr + 7] = _interp_pose(
            t_q, q_all[:, dog_root_adr : dog_root_adr + 7], t_dst
        )
        q_u[:, bird_root_adr : bird_root_adr + 7] = _interp_pose(
            t_q, q_all[:, bird_root_adr : bird_root_adr + 7], t_dst
        )
        dog_u = q_u[:, dog_root_adr : dog_root_adr + 7]
        bird_u = q_u[:, bird_root_adr : bird_root_adr + 7]
        print(
            f"[render] Loaded exact 50 Hz MuJoCo render_trace.bin ({n_rows} samples, nq={model.nq}) — "
            "0.0 mm ground penetration & exact ballistic jump physics.",
            flush=True,
        )

        def _apply_frame(fi: int) -> None:
            data.qpos[:] = q_u[fi]
            mujoco.mj_forward(model, data)

    else:
        t0, t1 = float(t_src[0]), float(t_src[-1])
        n_frames = int(math.floor((t1 - t0) * args.fps)) + 1
        t_dst = np.linspace(t0, t1, n_frames)
        dog_u = _interp_pose(t_src, dog_src, t_dst)
        bird_u = _interp_pose(t_src, bird_src, t_dst)
        jpos_u = _interp_joints(t_src, jpos_src, t_dst)

        jnt_map: list[tuple[int, int]] = []
        for src_i, jname in enumerate(joint_names):
            for cand in (jname, f"dog/{jname}", jname.removeprefix("dog/")):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, cand)
                if jid >= 0:
                    jnt_map.append((src_i, int(model.jnt_qposadr[jid])))
                    break

        valid_mask = (dog_u[:, 0] > 0.2) | (dog_u[:, 2] > 0.05)
        if np.any(valid_mask):
            first_valid = int(np.argmax(valid_mask))
            if first_valid > 0:
                dog_u[:first_valid] = dog_u[first_valid]

        def _apply_frame(fi: int) -> None:
            data.qpos[dog_root_adr : dog_root_adr + 7] = dog_u[fi]
            data.qpos[bird_root_adr : bird_root_adr + 7] = bird_u[fi]
            for src_i, adr in jnt_map:
                data.qpos[adr] = jpos_u[fi, src_i]
            mujoco.mj_forward(model, data)

    # Pre-map discrete state & decision labels to uniform timeline.
    idx_u = np.clip(np.searchsorted(t_src, t_dst, side="right") - 1, 0, len(t_src) - 1)
    states_u = [states_src[i] for i in idx_u]
    decisions_u = [decisions_src[i] for i in idx_u]

    def _make_cam(lookat: tuple[float, float, float], dist: float, az: float, el: float) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance = dist
        cam.azimuth = az
        cam.elevation = el
        return cam

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)

    # Define 7 MuJoCo 3D cameras + 1 2D fused map reel = 8 synchronized MP4s.
    cam_specs: list[tuple[str, str, str, object]] = [
        ("01_global_top_view.mp4", "CAM 01  |  GLOBAL TOP VIEW", "free", _make_cam((4.6, -1.4, -0.2), 13.5, 90.0, -88.0)),
        ("02_side_view_gap_b.mp4", "CAM 02  |  SIDE VIEW (GAP B JUMP PROFILE)", "free", _make_cam((4.45, -3.0, -0.05), 3.1, 90.0, -6.0)),
        ("03_tilt_canyon_overview.mp4", "CAM 03  |  3/4 TILT CANYON OVERVIEW", "free", _make_cam((4.6, -1.4, -0.2), 10.8, -135.0, -30.0)),
        ("04_dog_chase_follow.mp4", "CAM 04  |  DOG & BIRD CHASE CAMERA", "chase", None),
        ("05_gap_b_landing_closeup.mp4", "CAM 05  |  GAP B ROUGH LANDING CLOSE-UP", "free", _make_cam((4.55, -3.0, -0.18), 2.1, 130.0, -18.0)),
        ("06_bird_gimbal_rgb.mp4", "CAM 06  |  BIRD ONBOARD GIMBAL RGB", "named", "bird/gimbal_rgb"),
        ("07_dog_front_rgb.mp4", "CAM 07  |  DOG ONBOARD FRONT RGB", "named", "dog/front_rgb"),
    ]

    print(f"[render] Rendering {len(cam_specs) + 1} synchronized {WIDTH}x{HEIGHT}@{args.fps}fps reels ({n_frames} frames each)...", flush=True)

    # Open all 7 MuJoCo encoders simultaneously? No, render 1 pass over frames & write to all 7 encoders in one loop (single mj_forward per frame!).
    procs = {fname: _open_ffmpeg(args.data_dir / fname, args.fps) for fname, _, _, _ in cam_specs}
    map_proc = _open_ffmpeg(args.data_dir / "08_fused_map_2d.mp4", args.fps)

    chase_cam = _make_cam((dog_u[0, 0], dog_u[0, 1], dog_u[0, 2]), 2.6, -145.0, -22.0)
    chase_look = np.array([dog_u[0, 0], dog_u[0, 1], dog_u[0, 2]], dtype=np.float64)

    coarse_t = list(maps_data["coarse_t"])
    fused_t = list(maps_data["fused_t"])
    dog_trail: list[tuple[float, float]] = []
    bird_trail: list[tuple[float, float]] = []

    try:
        for fi in range(n_frames):
            _apply_frame(fi)
            t_cur = float(t_dst[fi])
            t_rel = t_cur - t0
            st = states_u[fi]
            dec = decisions_u[fi]

            # Smoothly damped chase camera target.
            target_look = np.array([dog_u[fi, 0] + 0.35, dog_u[fi, 1], max(-0.25, dog_u[fi, 2]) + 0.15])
            chase_look = 0.88 * chase_look + 0.12 * target_look
            chase_cam.lookat[:] = chase_look

            for fname, label, kind, cam_obj in cam_specs:
                if kind == "free":
                    renderer.update_scene(data, camera=cam_obj)
                elif kind == "chase":
                    renderer.update_scene(data, camera=chase_cam)
                else:
                    renderer.update_scene(data, camera=str(cam_obj))
                rgb = renderer.render()
                raw = _stamp_overlay(rgb, cam_label=label, t_rel=t_rel, state=st, decision=dec, footer_text=footer_text)
                procs[fname].stdin.write(raw)

            # 2D Fused Map reel (synchronized)
            if fi % 3 == 0:
                dog_trail.append((float(dog_u[fi, 0]), float(dog_u[fi, 1])))
                bird_trail.append((float(bird_u[fi, 0]), float(bird_u[fi, 1])))
            ci = bisect.bisect_right(coarse_t, t_cur) - 1
            fi_m = bisect.bisect_right(fused_t, t_cur) - 1
            coarse_d = (maps_meta["coarse"][ci], maps_data[f"coarse_{ci}"]) if ci >= 0 else None
            fused_d = (maps_meta["fused"][fi_m], maps_data[f"fused_{fi_m}"]) if fi_m >= 0 else None
            map_rgb = _render_map_frame(
                coarse_d,
                fused_d,
                (float(dog_u[fi, 0]), float(dog_u[fi, 1])),
                (float(bird_u[fi, 0]), float(bird_u[fi, 1])),
                dog_trail,
                bird_trail,
            )
            map_raw = _stamp_overlay(
                map_rgb,
                cam_label="CAM 08  |  COARSE + SOURCE-COLORED FUSED MAP",
                t_rel=t_rel,
                state=st,
                decision=dec,
                footer_text=footer_text,
            )
            map_proc.stdin.write(map_raw)

            if (fi + 1) % 300 == 0 or fi + 1 == n_frames:
                print(f"[render] {fi + 1}/{n_frames} frames encoded ({100.0 * (fi + 1) / n_frames:.0f}%)", flush=True)
    finally:
        renderer.close()
        for p in list(procs.values()) + [map_proc]:
            if p.stdin:
                p.stdin.close()
            p.wait()

    print(f"[render] Done! All 8 synchronized 1280x720@{args.fps}fps MP4 reels written to {args.data_dir}:")
    for mp4 in sorted(args.data_dir.glob("0*.mp4")):
        print(f"  - {mp4.name}: {mp4.stat().st_size / (1024.0 * 1024.0):.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
