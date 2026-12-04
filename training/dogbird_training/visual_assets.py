"""Shared procedural canyon textures, lighting, and non-colliding rock visuals for Dog & Bird.

Used consistently by both simulation/training scene builders and 8-camera HD showcase rendering.
All decorative scenery uses `contype=0, conaffinity=0, group=2` so physics, Warp parity, and
visibility ray-casts (which query group 0 only) are completely unaffected.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image


def _tileable_fbm(size: int, octaves: tuple[tuple[int, float], ...], rng: np.random.Generator) -> np.ndarray:
    """Generate a seamless tileable 2D fractal-Brownian-motion field in [0, 1]."""
    grid = np.zeros((size, size), dtype=np.float64)
    y_idx = np.arange(size, dtype=np.float64)
    x_idx = np.arange(size, dtype=np.float64)
    for freq, amp in octaves:
        coarse = rng.uniform(0.0, 1.0, size=(freq, freq))
        u = (x_idx / size) * freq
        v = (y_idx / size) * freq
        x0 = np.floor(u).astype(int) % freq
        x1 = (x0 + 1) % freq
        y0 = np.floor(v).astype(int) % freq
        y1 = (y0 + 1) % freq
        fx = u - np.floor(u)
        fy = v - np.floor(v)
        # Smoothstep interpolation for seamless tile boundaries.
        sx = fx * fx * (3.0 - 2.0 * fx)
        sy = fy * fy * (3.0 - 2.0 * fy)
        c00 = coarse[np.ix_(y0, x0)]
        c10 = coarse[np.ix_(y0, x1)]
        c01 = coarse[np.ix_(y1, x0)]
        c11 = coarse[np.ix_(y1, x1)]
        top = c00 * (1.0 - sx[None, :]) + c10 * sx[None, :]
        bot = c01 * (1.0 - sx[None, :]) + c11 * sx[None, :]
        grid += amp * (top * (1.0 - sy[:, None]) + bot * sy[:, None])
    lo, hi = float(grid.min()), float(grid.max())
    return (grid - lo) / max(1e-9, hi - lo)


def _save_rock_texture(
    path: Path,
    base_rgb: tuple[float, float, float],
    accent_rgb: tuple[float, float, float],
    *,
    strata_strength: float = 0.25,
    speckle_strength: float = 0.14,
    size: int = 256,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    n_low = _tileable_fbm(size, ((4, 0.55), (8, 0.30), (16, 0.15)), rng)
    n_hi = _tileable_fbm(size, ((32, 0.6), (64, 0.4)), rng)
    # Subtle geological strata along y.
    yy = np.linspace(0.0, 2.0 * np.pi * 3.0, size, endpoint=False)[:, None]
    strata = 0.5 + 0.5 * np.sin(yy + 2.2 * n_low)
    blend = np.clip(0.55 * n_low + strata_strength * strata + speckle_strength * (n_hi - 0.5), 0.0, 1.0)

    base = np.array(base_rgb, dtype=np.float64)[None, None, :]
    accent = np.array(accent_rgb, dtype=np.float64)[None, None, :]
    img = base * (1.0 - blend[:, :, None]) + accent * blend[:, :, None]
    # Add fine pebble micro-contrast.
    img += (n_hi[:, :, None] - 0.5) * 18.0
    arr = np.clip(img, 0.0, 255.0).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, optimize=True)
    return path


def generate_canyon_textures(out_dir: Path, seed: int = 42) -> dict[str, Path]:
    """Deterministically generate tileable desert-canyon rock textures."""
    out_dir = Path(out_dir)
    specs = {
        "canyon_sandstone": ((168, 134, 102), (124, 92, 68), 0.28, 0.15, seed + 0),
        "canyon_rubble": ((142, 118, 96), (92, 78, 66), 0.15, 0.26, seed + 1),
        "canyon_basalt": ((62, 58, 56), (34, 32, 34), 0.18, 0.20, seed + 2),
        "canyon_terracotta": ((186, 104, 68), (132, 68, 44), 0.32, 0.16, seed + 3),
    }
    paths: dict[str, Path] = {}
    for name, (c0, c1, strata, spec_s, s) in specs.items():
        p = out_dir / f"{name}.png"
        _save_rock_texture(p, c0, c1, strata_strength=strata, speckle_strength=spec_s, seed=s)
        paths[name] = p
    return paths


def add_canyon_visual_assets(
    scene: mujoco.MjSpec,
    textures_dir: Path,
    *,
    add_decorative_rim: bool = True,
    seed: int = 42,
) -> dict[str, str]:
    """Attach desert-canyon skybox, lighting, textured rock materials, and non-colliding rim cliffs."""
    tex_paths = generate_canyon_textures(textures_dir, seed=seed)

    scene.add_texture(
        name="skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.42, 0.64, 0.88],
        rgb2=[0.84, 0.68, 0.54],
        width=512,
        height=512,
    )

    # Warm golden-hour directional sun + cool sky fill light.
    scene.worldbody.add_light(
        pos=[3.0, -3.5, 9.0],
        dir=[0.18, 0.22, -0.96],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.95, 0.89, 0.80],
        specular=[0.18, 0.16, 0.14],
    )
    scene.worldbody.add_light(
        pos=[8.0, 5.0, 6.0],
        dir=[-0.35, -0.45, -0.82],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.30, 0.36, 0.44],
        specular=[0.04, 0.04, 0.05],
    )

    mat_names: dict[str, str] = {}
    for key, png_path in tex_paths.items():
        tex_name = f"{key}_tex"
        mat_name = f"{key}_mat"
        scene.add_texture(
            name=tex_name,
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str(png_path.resolve()),
        )
        m = scene.add_material(name=mat_name)
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex_name
        m.texuniform = True
        m.texrepeat = [1.4, 1.4]
        m.specular = 0.06
        m.shininess = 0.10
        m.reflectance = 0.0
        mat_names[key] = mat_name

    if add_decorative_rim:
        rng = np.random.default_rng(seed + 99)
        decor = scene.worldbody.add_body(name="canyon_scenery")
        # Distant canyon rim mesas (strictly non-colliding group 2, set well outside all showcase camera eyes).
        # CAM 03 eye is at ~(11.2, +5.2, +5.2) looking toward (-X, -Y); CAM 02 eye is at (4.45, -6.1, 0.3).
        # Keeping near-side rims behind the camera eyes and placing tall scenic mesas on the far (-X, -Y) horizon
        # frames the canyon dramatically with zero foreground occlusion in any camera.
        rim_specs = [
            # Far south canyon cliff wall (behind CAM 02 eye at y=-6.1, scenic backdrop for CAM 03)
            ("rim_s1", [1.0, -10.2, 0.70], [3.2, 1.8, 2.2], mat_names["canyon_sandstone"]),
            ("rim_s2", [6.8, -10.8, 1.15], [3.4, 2.0, 2.7], mat_names["canyon_terracotta"]),
            ("rim_s3", [12.4, -10.0, 0.85], [3.0, 1.8, 2.4], mat_names["canyon_sandstone"]),
            # Far west backdrop mesas (scenic horizon for CAM 03 & chase cam)
            ("rim_w1", [-6.8, -3.5, 0.85], [1.8, 4.5, 2.4], mat_names["canyon_sandstone"]),
            ("rim_w2", [-6.2, 2.8, 1.10], [1.8, 3.8, 2.6], mat_names["canyon_terracotta"]),
            # Far north & east outer mesas (well behind CAM 03 eye at (11.2, +5.2))
            ("rim_n1", [2.0, 9.8, 0.45], [3.2, 1.6, 1.6], mat_names["canyon_terracotta"]),
            ("rim_n2", [8.4, 10.2, 0.55], [3.4, 1.6, 1.7], mat_names["canyon_sandstone"]),
            ("rim_e1", [16.2, -1.5, 0.65], [1.8, 6.0, 1.9], mat_names["canyon_terracotta"]),
        ]
        for name, pos, size, mat in rim_specs:
            decor.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                material=mat,
                contype=0,
                conaffinity=0,
                group=2,
            )
        # Scattered non-colliding boulders along the outer margins for visual depth.
        for i in range(16):
            side = 1.0 if (i % 2 == 0) else -1.0
            bx = float(rng.uniform(-0.5, 10.8))
            by = float(rng.uniform(2.1, 2.9)) if side > 0 else float(rng.uniform(-5.2, -4.5))
            r = float(rng.uniform(0.18, 0.42))
            decor.add_geom(
                name=f"canyon_boulder_{i}",
                type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                pos=[bx, by, -0.15 + 0.4 * r],
                size=[r * 1.25, r * 0.95, r * 0.72],
                material=mat_names["canyon_rubble" if i % 3 else "canyon_terracotta"],
                contype=0,
                conaffinity=0,
                group=2,
            )

    return mat_names
