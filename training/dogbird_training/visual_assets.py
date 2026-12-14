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


_BIOME_TEXTURE_SPECS: dict[str, dict[str, tuple[tuple[int, int, int], tuple[int, int, int], float, float, int]]] = {
    "desert_canyon": {
        "primary": ((168, 134, 102), (124, 92, 68), 0.28, 0.15, 0),
        "rubble": ((142, 118, 96), (92, 78, 66), 0.15, 0.26, 1),
        "pit": ((62, 58, 56), (34, 32, 34), 0.18, 0.20, 2),
        "accent": ((186, 104, 68), (132, 68, 44), 0.32, 0.16, 3),
    },
    "alpine_scree": {
        "primary": ((132, 138, 146), (86, 94, 104), 0.14, 0.28, 10),
        "rubble": ((112, 118, 126), (72, 78, 86), 0.10, 0.34, 11),
        "pit": ((48, 54, 62), (28, 32, 38), 0.12, 0.22, 12),
        "accent": ((208, 216, 224), (156, 166, 178), 0.20, 0.22, 13),
    },
    "urban_rubble": {
        "primary": ((146, 144, 140), (104, 102, 98), 0.08, 0.30, 20),
        "rubble": ((122, 118, 114), (82, 78, 76), 0.06, 0.36, 21),
        "pit": ((54, 54, 56), (30, 30, 32), 0.08, 0.22, 22),
        "accent": ((164, 92, 72), (112, 64, 52), 0.16, 0.24, 23),
    },
}


def generate_biome_textures(
    out_dir: Path,
    biome: str = "desert_canyon",
    seed: int = 42,
) -> dict[str, Path]:
    """Deterministically generate tileable rock/concrete textures for any Plan 11 biome."""
    if biome not in _BIOME_TEXTURE_SPECS:
        raise ValueError(f"Unknown biome {biome!r}; expected one of {tuple(_BIOME_TEXTURE_SPECS)}")
    out_dir = Path(out_dir)
    paths: dict[str, Path] = {}
    for role, (c0, c1, strata, spec_s, offset) in _BIOME_TEXTURE_SPECS[biome].items():
        p = out_dir / f"{biome}_{role}.png"
        _save_rock_texture(p, c0, c1, strata_strength=strata, speckle_strength=spec_s, seed=seed + offset)
        paths[role] = p
    return paths


def add_biome_visual_assets(
    scene: mujoco.MjSpec,
    textures_dir: Path,
    biome: str = "desert_canyon",
    *,
    add_decorative_rim: bool = True,
    seed: int = 42,
) -> dict[str, str]:
    """Attach biome skybox, lighting, textured materials, and non-colliding scenery (group=2)."""
    if biome not in _BIOME_TEXTURE_SPECS:
        raise ValueError(f"Unknown biome {biome!r}; expected one of {tuple(_BIOME_TEXTURE_SPECS)}")
    tex_paths = generate_biome_textures(textures_dir, biome=biome, seed=seed)

    if biome == "desert_canyon":
        sky_rgb1, sky_rgb2 = [0.42, 0.64, 0.88], [0.84, 0.68, 0.54]
        sun_diff, fill_diff = [0.95, 0.89, 0.80], [0.30, 0.36, 0.44]
    elif biome == "alpine_scree":
        sky_rgb1, sky_rgb2 = [0.36, 0.56, 0.84], [0.82, 0.87, 0.92]
        sun_diff, fill_diff = [0.92, 0.95, 1.00], [0.34, 0.40, 0.48]
    else:  # urban_rubble
        sky_rgb1, sky_rgb2 = [0.58, 0.62, 0.68], [0.78, 0.78, 0.76]
        sun_diff, fill_diff = [0.86, 0.86, 0.84], [0.40, 0.42, 0.44]

    scene.add_texture(
        name="skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=sky_rgb1,
        rgb2=sky_rgb2,
        width=512,
        height=512,
    )
    scene.worldbody.add_light(
        pos=[3.0, -3.5, 9.0],
        dir=[0.18, 0.22, -0.96],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=sun_diff,
        specular=[0.16, 0.16, 0.15],
    )
    scene.worldbody.add_light(
        pos=[8.0, 5.0, 6.0],
        dir=[-0.35, -0.45, -0.82],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=fill_diff,
        specular=[0.04, 0.04, 0.05],
    )

    mat_names: dict[str, str] = {}
    for role, png_path in tex_paths.items():
        tex_name = f"{biome}_{role}_tex"
        mat_name = f"{biome}_{role}_mat"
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
        mat_names[role] = mat_name

    if add_decorative_rim:
        rng = np.random.default_rng(seed + 199)
        decor = scene.worldbody.add_body(name=f"{biome}_scenery")
        rim_specs = [
            ("rim_s1", [1.0, -10.2, 0.70], [3.2, 1.8, 2.2], mat_names["primary"]),
            ("rim_s2", [6.8, -10.8, 1.15], [3.4, 2.0, 2.7], mat_names["accent"]),
            ("rim_s3", [12.4, -10.0, 0.85], [3.0, 1.8, 2.4], mat_names["primary"]),
            ("rim_w1", [-6.8, -3.5, 0.85], [1.8, 4.5, 2.4], mat_names["primary"]),
            ("rim_w2", [-6.2, 2.8, 1.10], [1.8, 3.8, 2.6], mat_names["accent"]),
            ("rim_n1", [2.0, 9.8, 0.45], [3.2, 1.6, 1.6], mat_names["accent"]),
            ("rim_n2", [8.4, 10.2, 0.55], [3.4, 1.6, 1.7], mat_names["primary"]),
            ("rim_e1", [16.2, -1.5, 0.65], [1.8, 6.0, 1.9], mat_names["accent"]),
        ]
        for name, pos, size, mat in rim_specs:
            decor.add_geom(
                name=f"{biome}_{name}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                material=mat,
                contype=0,
                conaffinity=0,
                group=2,
            )
        geom_type = (
            mujoco.mjtGeom.mjGEOM_BOX if biome == "urban_rubble" else mujoco.mjtGeom.mjGEOM_ELLIPSOID
        )
        for i in range(16):
            side = 1.0 if (i % 2 == 0) else -1.0
            bx = float(rng.uniform(-0.5, 10.8))
            by = float(rng.uniform(2.1, 2.9)) if side > 0 else float(rng.uniform(-5.2, -4.5))
            r = float(rng.uniform(0.18, 0.42))
            decor.add_geom(
                name=f"{biome}_prop_{i}",
                type=geom_type,
                pos=[bx, by, -0.15 + 0.4 * r],
                size=[r * 1.25, r * 0.95, r * 0.72],
                material=mat_names["rubble" if i % 3 else "accent"],
                contype=0,
                conaffinity=0,
                group=2,
            )

    return mat_names


def bake_tiered_hfield_texture(
    out_path: Path,
    elev: np.ndarray,
    biome: str = "desert_canyon",
    *,
    resolution_m: float = 0.04,
    px_per_cell: int = 4,
    seed: int = 42,
) -> Path:
    """Bake a world-aligned 3-tier (4 cm -> 8 cm -> 16 cm) rocky RGB texture for a MuJoCo <hfield>.

    Combines:
      - Tier 1 (4 cm blocks): fine pebble/gravel grain + micro-edge contrast
      - Tier 2 (8 cm blocks = 2x2 avg of 4 cm + 8 cm noise): stone clump tone + crevice seams
      - Tier 3 (16 cm blocks = 2x2 avg of 8 cm + 16 cm noise): macro rock slab patches
      - Elevation- and slope-driven shading: stratified steep cliff walls, dark shadowed canyon pits,
        directional hillshade, and subtle terrace-height tonal contrast.

    Flipped vertically (`np.flipud`) so PNG row 0 (+Y) matches MuJoCo's <hfield> UV convention.
    """
    from dogbird_training.terrains import tiered_block_pyramid

    if biome not in _BIOME_TEXTURE_SPECS:
        raise ValueError(f"Unknown biome {biome!r}; expected one of {tuple(_BIOME_TEXTURE_SPECS)}")

    nrow, ncol = elev.shape
    rng = np.random.default_rng(seed + 707)
    t1_4cm, t2_8cm, t3_16cm = tiered_block_pyramid(nrow, ncol, rng)

    # Biome palettes: (flat_light, flat_dark, cliff_rgb, pit_rgb, accent_rgb)
    palettes = {
        "desert_canyon": (
            np.array([196.0, 152.0, 108.0]),  # sun-baked ochre sandstone
            np.array([128.0, 86.0, 58.0]),    # weathered ironstone
            np.array([104.0, 62.0, 42.0]),    # dark stratified cliff wall
            np.array([44.0, 34.0, 30.0]),     # deep canyon pit floor
            np.array([214.0, 134.0, 86.0]),   # warm terracotta slab highlights
        ),
        "alpine_scree": (
            np.array([154.0, 162.0, 172.0]),  # pale granite scree
            np.array([86.0, 94.0, 106.0]),    # dark slate talus
            np.array([62.0, 68.0, 78.0]),     # steep alpine cliff face
            np.array([28.0, 34.0, 42.0]),     # shadowed chasm floor
            np.array([212.0, 220.0, 228.0]),  # frosted quartz / snow dust
        ),
        "urban_rubble": (
            np.array([158.0, 156.0, 150.0]),  # light weathered concrete
            np.array([96.0, 94.0, 90.0]),     # fractured asphalt/aggregate
            np.array([72.0, 70.0, 68.0]),     # broken rebar/concrete wall
            np.array([34.0, 34.0, 36.0]),     # dark pit rubble
            np.array([172.0, 96.0, 74.0]),    # crushed brick accent
        ),
    }
    c_light, c_dark, c_cliff, c_pit, c_accent = palettes[biome]

    # Compute terrain slope & directional hillshade at 4 cm resolution
    gy, gx = np.gradient(elev.astype(np.float64), resolution_m)
    slope = np.hypot(gx, gy)
    # Sun direction roughly from (+0.45, -0.55, +0.70)
    nz = 1.0 / np.sqrt(1.0 + gx * gx + gy * gy)
    nx, ny = -gx * nz, -gy * nz
    hillshade = np.clip(0.68 + 0.38 * (nx * 0.45 + ny * (-0.55) + nz * 0.70), 0.42, 1.18)

    # Upsample to 1 cm/px (px_per_cell=4) so block edges, crevices, and gravel grain are razor-sharp
    H, W = nrow * px_per_cell, ncol * px_per_cell
    u_t1 = np.repeat(np.repeat(t1_4cm, px_per_cell, axis=0), px_per_cell, axis=1)
    u_t2 = np.repeat(np.repeat(t2_8cm, px_per_cell, axis=0), px_per_cell, axis=1)
    u_t3 = np.repeat(np.repeat(t3_16cm, px_per_cell, axis=0), px_per_cell, axis=1)
    u_elev = np.repeat(np.repeat(elev.astype(np.float32), px_per_cell, axis=0), px_per_cell, axis=1)
    u_slope = np.repeat(np.repeat(slope.astype(np.float32), px_per_cell, axis=0), px_per_cell, axis=1)
    u_shade = np.repeat(np.repeat(hillshade.astype(np.float32), px_per_cell, axis=0), px_per_cell, axis=1)

    # Fine 1 cm micro-grit inside each 4 cm block
    micro_grit = rng.uniform(-1.0, 1.0, size=(H, W)).astype(np.float32)

    # Subtle crevice darkening on 8 cm and 16 cm block boundaries (gives crisp tiled-stone readability)
    yy_px = np.arange(H)[:, None]
    xx_px = np.arange(W)[None, :]
    seam_8cm = ((yy_px % (2 * px_per_cell) == 0) | (xx_px % (2 * px_per_cell) == 0)).astype(np.float32)
    seam_16cm = ((yy_px % (4 * px_per_cell) == 0) | (xx_px % (4 * px_per_cell) == 0)).astype(np.float32)
    crevice = 1.0 - 0.05 * seam_8cm - 0.08 * seam_16cm

    # 3-tier color blend: 4 cm pebble tone + 8 cm stone tone + 16 cm macro slab tone
    tier_mix = np.clip(0.50 + 0.18 * u_t1 + 0.24 * u_t2 + 0.30 * u_t3, 0.0, 1.0)
    rgb = c_dark[None, None, :] * (1.0 - tier_mix[:, :, None]) + c_light[None, None, :] * tier_mix[:, :, None]

    # Inject warm/accent rock patches driven by Tier 3 (16 cm) + Tier 2 (8 cm)
    accent_mask = np.clip((u_t3 * 0.65 + u_t2 * 0.35 - 0.22) * 1.6, 0.0, 0.55)
    rgb = rgb * (1.0 - accent_mask[:, :, None]) + c_accent[None, None, :] * accent_mask[:, :, None]

    # Elevation strata bands on steep cliff walls
    cliff_mask = np.clip((u_slope - 0.55) / 1.20, 0.0, 1.0)
    strata_band = 0.86 + 0.24 * np.sin(u_elev * 28.0 + u_t3 * 1.5)
    cliff_col = c_cliff[None, None, :] * strata_band[:, :, None]
    rgb = rgb * (1.0 - cliff_mask[:, :, None]) + cliff_col * cliff_mask[:, :, None]

    # Subtle terrace-height tonal lift (upper plateau slightly warmer/brighter than lower terrace)
    terrace_lift = np.clip(1.0 + 0.18 * u_elev, 0.86, 1.06)
    rgb *= terrace_lift[:, :, None]

    # Darken deep canyon pit floor so chasms pop cleanly
    pit_mask = np.clip((-0.55 - u_elev) / 0.45, 0.0, 1.0)
    pit_tex = c_pit[None, None, :] * (0.85 + 0.25 * tier_mix[:, :, None])
    rgb = rgb * (1.0 - pit_mask[:, :, None]) + pit_tex * pit_mask[:, :, None]

    # Apply directional hillshade, tiered crevices, and 1 cm grit
    rgb = rgb * u_shade[:, :, None] * crevice[:, :, None] + micro_grit[:, :, None] * 9.0
    arr = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    # Flip Y so PNG row 0 (+Y) matches MuJoCo <hfield> texture mapping
    arr = np.flipud(arr)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(out_path, optimize=True)
    return out_path
