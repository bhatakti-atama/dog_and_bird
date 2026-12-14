"""Export standalone gap-terrain MJCF scenes (no robot) for tools in other environments.

parkour_mjlab runs on mjlab 1.2.0 / MuJoCo 3.5.0 in its own environment; it only reads
these plain MJCF files, so the two environments never share packages.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from dogbird_training.terrains import (
    ContinuousHfieldBiomeCfg,
    FallRecoveryTerrainCfg,
    GapDropTerrainCfg,
    NarrowBeamTerrainCfg,
    RunUpGapTerrainCfg,
    StepUpLedgeTerrainCfg,
    generate_biome_hfield_grid,
    write_hfield_bin,
)

SWEEP_GAP_WIDTHS = tuple(round(0.10 * i, 2) for i in range(1, 11))  # 0.10 ... 1.00 m
SWEEP_DROPS = (0.05, 0.15, 0.25, 0.40)


def export_gap_scene(
    gap_width: float,
    drop: float,
    roughness: float,
    seed: int,
    path: Path,
    far_lip_height: float = 0.0,
    foothold_cell: float = 0.20,
    takeoff_roughness: float = 0.0,
) -> Path:
    """Write one GapDropTerrainCfg patch with fixed values, in a body named 'terrain'."""
    cfg = replace(
        GapDropTerrainCfg(),
        gap_width_range=(gap_width, gap_width),
        drop_range=(drop, drop),
        roughness_range=(roughness, roughness),
        takeoff_roughness_range=(takeoff_roughness, takeoff_roughness),
        takeoff_rubble_patch_size=(1.8, 1.8) if takeoff_roughness > 0.0 else None,
        far_lip_height=far_lip_height,
        foothold_cell=foothold_cell,
    )
    spec = mujoco.MjSpec()
    spec.modelname = f"gap_w{gap_width:.2f}_d{drop:.2f}"
    spec.worldbody.add_body(name="terrain")
    cfg.function(0.0, spec, np.random.default_rng(seed))
    spec.worldbody.add_light(pos=[cfg.size[0] / 2, cfg.size[1] / 2, 6.0], dir=[0, 0, -1])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(spec.to_xml())
    return path


def export_hfield_gap_scene(
    biome: str,
    gap_width: float,
    delta_z: float,
    roughness: float,
    seed: int,
    path: Path,
    takeoff_roughness: float = 0.0,
    far_hurdle_height: float = 0.0,
    resolution_m: float = 0.04,
    takeoff_length: float = 4.0,
    size: tuple[float, float] = (10.0, 4.0),
    pit_depth: float = 2.0,
) -> Path:
    """Write a standalone 4 cm continuous <hfield> biome MJCF scene + sibling .bin heightfield."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    elev, z_min, z_max = generate_biome_hfield_grid(
        biome=biome,
        size=size,
        resolution_m=resolution_m,
        takeoff_length=takeoff_length,
        gap_width=gap_width,
        delta_z=delta_z,
        roughness=roughness,
        takeoff_roughness=takeoff_roughness,
        far_hurdle_height=far_hurdle_height,
        pit_depth=pit_depth,
        rng=np.random.default_rng(seed),
    )
    z_span = max(z_max - z_min, 1e-3)
    norm = np.clip((elev - z_min) / z_span, 0.0, 1.0).astype(np.float32)
    bin_path = write_hfield_bin(path.with_name(f"{path.stem}_hfield.bin"), norm)

    spec = mujoco.MjSpec()
    spec.modelname = f"hfield_{biome}_w{gap_width:.2f}_dz{delta_z:+.2f}"
    spec.add_hfield(
        name="biome_hfield",
        file=str(bin_path.resolve()),
        size=[size[0] / 2.0, size[1] / 2.0, z_span, 0.15],
    )
    body = spec.worldbody.add_body(name="terrain")
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="biome_hfield",
        pos=[size[0] / 2.0, size[1] / 2.0, z_min],
        rgba=[0.58, 0.50, 0.42, 1.0],
        group=0,
    )
    spec.worldbody.add_light(pos=[size[0] / 2.0, size[1] / 2.0, 6.0], dir=[0, 0, -1])
    path.write_text(spec.to_xml())
    return path


def export_step_up_scene(
    rise: float,
    roughness: float,
    seed: int,
    path: Path,
    gap_width: float = 0.0,
    takeoff_roughness: float = 0.0,
    foothold_cell: float = 0.20,
) -> Path:
    """Write one StepUpLedgeTerrainCfg patch with fixed values, in a body named 'terrain'."""
    cfg = StepUpLedgeTerrainCfg(
        gap_width_range=(gap_width, gap_width),
        rise_range=(rise, rise),
        roughness_range=(roughness, roughness),
        takeoff_roughness_range=(takeoff_roughness, takeoff_roughness),
        rubble_patch_size=(1.8, 1.8) if roughness > 0.0 else None,
        takeoff_rubble_patch_size=(1.8, 1.8) if takeoff_roughness > 0.0 else None,
        foothold_cell=foothold_cell,
    )
    spec = mujoco.MjSpec()
    spec.modelname = f"stepup_r{rise:.2f}_w{gap_width:.2f}"
    spec.worldbody.add_body(name="terrain")
    cfg.function(0.0, spec, np.random.default_rng(seed))
    spec.worldbody.add_light(pos=[cfg.size[0] / 2, cfg.size[1] / 2, 6.0], dir=[0, 0, -1])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(spec.to_xml())
    return path


def export_hfield_gap_scene(
    biome: str,
    gap_width: float,
    delta_z: float,
    roughness: float,
    seed: int,
    path: Path,
    takeoff_roughness: float = 0.0,
    far_hurdle_height: float = 0.0,
    resolution_m: float = 0.04,
    takeoff_length: float = 4.0,
    size: tuple[float, float] = (10.0, 4.0),
    pit_depth: float = 2.0,
) -> Path:
    """Write a standalone 4 cm continuous <hfield> biome MJCF scene + sibling .bin heightfield."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    elev, z_min, z_max = generate_biome_hfield_grid(
        biome=biome,
        size=size,
        resolution_m=resolution_m,
        takeoff_length=takeoff_length,
        gap_width=gap_width,
        delta_z=delta_z,
        roughness=roughness,
        takeoff_roughness=takeoff_roughness,
        far_hurdle_height=far_hurdle_height,
        pit_depth=pit_depth,
        rng=np.random.default_rng(seed),
    )
    z_span = max(z_max - z_min, 1e-3)
    norm = np.clip((elev - z_min) / z_span, 0.0, 1.0).astype(np.float32)
    bin_path = write_hfield_bin(path.with_name(f"{path.stem}_hfield.bin"), norm)

    spec = mujoco.MjSpec()
    spec.modelname = f"hfield_{biome}_w{gap_width:.2f}_dz{delta_z:+.2f}"
    spec.add_hfield(
        name="biome_hfield",
        file=str(bin_path.resolve()),
        size=[size[0] / 2.0, size[1] / 2.0, z_span, 0.15],
    )
    body = spec.worldbody.add_body(name="terrain")
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="biome_hfield",
        pos=[size[0] / 2.0, size[1] / 2.0, z_min],
        rgba=[0.58, 0.50, 0.42, 1.0],
        group=0,
    )
    spec.worldbody.add_light(pos=[size[0] / 2.0, size[1] / 2.0, 6.0], dir=[0, 0, -1])
    path.write_text(spec.to_xml())
    return path


def export_sweep(out_dir: Path) -> list[Path]:
    """The sweep grid: 10 gap widths x 4 drops, roughness 0. Named gap_w{w:.2f}_d{d:.2f}.xml."""
    out_dir = Path(out_dir)
    return [
        export_gap_scene(w, d, 0.0, seed=0, path=out_dir / f"gap_w{w:.2f}_d{d:.2f}.xml")
        for w in SWEEP_GAP_WIDTHS
        for d in SWEEP_DROPS
    ]


def export_rough_sweep(
    out_dir: Path,
    gap_widths: tuple[float, ...] = (0.40, 0.50, 0.60),
    drops: tuple[float, ...] = (0.15, 0.25, 0.40),
    roughnesses: tuple[float, ...] = (0.00, 0.04, 0.08),
    far_lip_heights: tuple[float, ...] = (0.00, 0.06),
    foothold_cell: float = 0.20,
    seed: int = 0,
) -> list[Path]:
    """Export rough-landing gap scenes (skips invalid cells where roughness >= drop or lip >= drop)."""
    out_dir = Path(out_dir)
    paths: list[Path] = []
    idx = 0
    for w in gap_widths:
        for d in drops:
            for r in roughnesses:
                if r >= d - 1e-6:
                    continue
                for lip in far_lip_heights:
                    if lip >= d - 1e-6:
                        continue
                    fname = f"gap_w{w:.2f}_d{d:.2f}_r{r:.2f}_l{lip:.2f}.xml"
                    paths.append(
                        export_gap_scene(
                            w,
                            d,
                            r,
                            seed=seed + idx,
                            path=out_dir / fname,
                            far_lip_height=lip,
                            foothold_cell=foothold_cell,
                        )
                    )
                    idx += 1
    return paths


def export_narrow_beam_scene(
    beam_width: float,
    beam_length: float,
    roughness: float,
    seed: int,
    path: Path,
) -> Path:
    """Write one NarrowBeamTerrainCfg patch with fixed values, in a body named 'terrain'."""
    cfg = NarrowBeamTerrainCfg(
        beam_length_range=(beam_length, beam_length),
        beam_width_range=(beam_width, beam_width),
        beam_roughness_range=(roughness, roughness),
    )
    spec = mujoco.MjSpec()
    spec.modelname = f"beam_w{beam_width:.2f}_l{beam_length:.2f}"
    spec.worldbody.add_body(name="terrain")
    cfg.function(0.0, spec, np.random.default_rng(seed))
    spec.worldbody.add_light(pos=[cfg.size[0] / 2, cfg.size[1] / 2, 6.0], dir=[0, 0, -1])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(spec.to_xml())
    return path


def export_hfield_gap_scene(
    biome: str,
    gap_width: float,
    delta_z: float,
    roughness: float,
    seed: int,
    path: Path,
    takeoff_roughness: float = 0.0,
    far_hurdle_height: float = 0.0,
    resolution_m: float = 0.04,
    takeoff_length: float = 4.0,
    size: tuple[float, float] = (10.0, 4.0),
    pit_depth: float = 2.0,
) -> Path:
    """Write a standalone 4 cm continuous <hfield> biome MJCF scene + sibling .bin heightfield."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    elev, z_min, z_max = generate_biome_hfield_grid(
        biome=biome,
        size=size,
        resolution_m=resolution_m,
        takeoff_length=takeoff_length,
        gap_width=gap_width,
        delta_z=delta_z,
        roughness=roughness,
        takeoff_roughness=takeoff_roughness,
        far_hurdle_height=far_hurdle_height,
        pit_depth=pit_depth,
        rng=np.random.default_rng(seed),
    )
    z_span = max(z_max - z_min, 1e-3)
    norm = np.clip((elev - z_min) / z_span, 0.0, 1.0).astype(np.float32)
    bin_path = write_hfield_bin(path.with_name(f"{path.stem}_hfield.bin"), norm)

    spec = mujoco.MjSpec()
    spec.modelname = f"hfield_{biome}_w{gap_width:.2f}_dz{delta_z:+.2f}"
    spec.add_hfield(
        name="biome_hfield",
        file=str(bin_path.resolve()),
        size=[size[0] / 2.0, size[1] / 2.0, z_span, 0.15],
    )
    body = spec.worldbody.add_body(name="terrain")
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="biome_hfield",
        pos=[size[0] / 2.0, size[1] / 2.0, z_min],
        rgba=[0.58, 0.50, 0.42, 1.0],
        group=0,
    )
    spec.worldbody.add_light(pos=[size[0] / 2.0, size[1] / 2.0, 6.0], dir=[0, 0, -1])
    path.write_text(spec.to_xml())
    return path


def export_runup_gap_scene(
    gap_width: float,
    delta_z: float,
    roughness: float,
    far_hurdle_height: float,
    seed: int,
    path: Path,
    takeoff_roughness: float = 0.0,
) -> Path:
    """Write one RunUpGapTerrainCfg patch with fixed values, in a body named 'terrain'."""
    cfg = RunUpGapTerrainCfg(
        gap_width_range=(gap_width, gap_width),
        delta_z_range=(delta_z, delta_z),
        delta_z_mode="difficulty",
        roughness_range=(roughness, roughness),
        takeoff_roughness_range=(takeoff_roughness, takeoff_roughness),
        far_hurdle_height_range=(far_hurdle_height, far_hurdle_height),
        hurdle_prob=1.0 if far_hurdle_height > 0.0 else 0.0,
        rubble_patch_size=(1.8, 1.8) if (roughness > 0.0 or far_hurdle_height > 0.0) else None,
        takeoff_rubble_patch_size=(2.2, 1.8) if takeoff_roughness > 0.0 else None,
    )
    spec = mujoco.MjSpec()
    spec.modelname = f"runup_w{gap_width:.2f}_dz{delta_z:+.2f}_h{far_hurdle_height:.2f}"
    spec.worldbody.add_body(name="terrain")
    cfg.function(0.0, spec, np.random.default_rng(seed))
    spec.worldbody.add_light(pos=[cfg.size[0] / 2, cfg.size[1] / 2, 6.0], dir=[0, 0, -1])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(spec.to_xml())
    return path


def export_hfield_gap_scene(
    biome: str,
    gap_width: float,
    delta_z: float,
    roughness: float,
    seed: int,
    path: Path,
    takeoff_roughness: float = 0.0,
    far_hurdle_height: float = 0.0,
    resolution_m: float = 0.04,
    takeoff_length: float = 4.0,
    size: tuple[float, float] = (10.0, 4.0),
    pit_depth: float = 2.0,
) -> Path:
    """Write a standalone 4 cm continuous <hfield> biome MJCF scene + sibling .bin heightfield."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    elev, z_min, z_max = generate_biome_hfield_grid(
        biome=biome,
        size=size,
        resolution_m=resolution_m,
        takeoff_length=takeoff_length,
        gap_width=gap_width,
        delta_z=delta_z,
        roughness=roughness,
        takeoff_roughness=takeoff_roughness,
        far_hurdle_height=far_hurdle_height,
        pit_depth=pit_depth,
        rng=np.random.default_rng(seed),
    )
    z_span = max(z_max - z_min, 1e-3)
    norm = np.clip((elev - z_min) / z_span, 0.0, 1.0).astype(np.float32)
    bin_path = write_hfield_bin(path.with_name(f"{path.stem}_hfield.bin"), norm)

    spec = mujoco.MjSpec()
    spec.modelname = f"hfield_{biome}_w{gap_width:.2f}_dz{delta_z:+.2f}"
    spec.add_hfield(
        name="biome_hfield",
        file=str(bin_path.resolve()),
        size=[size[0] / 2.0, size[1] / 2.0, z_span, 0.15],
    )
    body = spec.worldbody.add_body(name="terrain")
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="biome_hfield",
        pos=[size[0] / 2.0, size[1] / 2.0, z_min],
        rgba=[0.58, 0.50, 0.42, 1.0],
        group=0,
    )
    spec.worldbody.add_light(pos=[size[0] / 2.0, size[1] / 2.0, 6.0], dir=[0, 0, -1])
    path.write_text(spec.to_xml())
    return path


def export_fall_recovery_scene(
    roughness: float,
    seed: int,
    path: Path,
) -> Path:
    """Write one FallRecoveryTerrainCfg patch with fixed values, in a body named 'terrain'."""
    cfg = FallRecoveryTerrainCfg(roughness_range=(roughness, roughness))
    spec = mujoco.MjSpec()
    spec.modelname = f"fall_recovery_r{roughness:.2f}"
    spec.worldbody.add_body(name="terrain")
    cfg.function(0.0, spec, np.random.default_rng(seed))
    spec.worldbody.add_light(pos=[cfg.size[0] / 2, cfg.size[1] / 2, 6.0], dir=[0, 0, -1])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(spec.to_xml())
    return path


def export_hfield_gap_scene(
    biome: str,
    gap_width: float,
    delta_z: float,
    roughness: float,
    seed: int,
    path: Path,
    takeoff_roughness: float = 0.0,
    far_hurdle_height: float = 0.0,
    resolution_m: float = 0.04,
    takeoff_length: float = 4.0,
    size: tuple[float, float] = (10.0, 4.0),
    pit_depth: float = 2.0,
) -> Path:
    """Write a standalone 4 cm continuous <hfield> biome MJCF scene + sibling .bin heightfield."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    elev, z_min, z_max = generate_biome_hfield_grid(
        biome=biome,
        size=size,
        resolution_m=resolution_m,
        takeoff_length=takeoff_length,
        gap_width=gap_width,
        delta_z=delta_z,
        roughness=roughness,
        takeoff_roughness=takeoff_roughness,
        far_hurdle_height=far_hurdle_height,
        pit_depth=pit_depth,
        rng=np.random.default_rng(seed),
    )
    z_span = max(z_max - z_min, 1e-3)
    norm = np.clip((elev - z_min) / z_span, 0.0, 1.0).astype(np.float32)
    bin_path = write_hfield_bin(path.with_name(f"{path.stem}_hfield.bin"), norm)

    spec = mujoco.MjSpec()
    spec.modelname = f"hfield_{biome}_w{gap_width:.2f}_dz{delta_z:+.2f}"
    spec.add_hfield(
        name="biome_hfield",
        file=str(bin_path.resolve()),
        size=[size[0] / 2.0, size[1] / 2.0, z_span, 0.15],
    )
    body = spec.worldbody.add_body(name="terrain")
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="biome_hfield",
        pos=[size[0] / 2.0, size[1] / 2.0, z_min],
        rgba=[0.58, 0.50, 0.42, 1.0],
        group=0,
    )
    spec.worldbody.add_light(pos=[size[0] / 2.0, size[1] / 2.0, 6.0], dir=[0, 0, -1])
    path.write_text(spec.to_xml())
    return path
