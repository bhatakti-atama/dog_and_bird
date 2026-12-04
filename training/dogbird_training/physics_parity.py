"""Check that MuJoCo Warp (training) and CPU MuJoCo (the demo) land the Go2 the same way.

The robot is built through mjlab's Entity, so it carries the same actuators, collision
settings, and default pose as in training. Both backends apply the gap task's MujocoCfg
to the compiled model, exactly as mjlab's Simulation does.
"""

from __future__ import annotations

import os
from typing import Literal

import mujoco
import numpy as np

from dogbird_training.terrains import GapDropTerrainCfg

DROP_HEIGHT = 0.3
"""Height of the Go2's default standing pose above the nominal landing top, in metres."""


def _lerp(lo_hi: tuple[float, float], t: float) -> float:
    return lo_hi[0] + t * (lo_hi[1] - lo_hi[0])


def scene_with_landing(seed: int, difficulty: float) -> str:
    """MJCF XML of the Go2 plus one GapDropTerrainCfg patch, robot above the landing."""
    from mjlab.entity.entity import Entity
    from src.assets.robots.unitree_go2.go2_constants import get_go2_robot_cfg

    spec = Entity(get_go2_robot_cfg()).spec
    # Absolute mesh path, so the XML string compiles from anywhere.
    spec.meshdir = os.path.join(spec.modelfiledir, spec.meshdir)

    terrain_cfg = GapDropTerrainCfg()
    spec.worldbody.add_body(name="terrain")
    terrain_cfg.function(difficulty, spec, np.random.default_rng(seed))

    size_x, size_y = terrain_cfg.size
    x_land = terrain_cfg.takeoff_length + _lerp(terrain_cfg.gap_width_range, difficulty)
    drop = _lerp(terrain_cfg.drop_range, difficulty)
    key = spec.keys[0]
    qpos = np.array(key.qpos, dtype=float)
    stand_z = qpos[2]  # the default pose's base height above flat ground
    qpos[:3] = [(x_land + size_x) / 2, size_y / 2, -drop + stand_z + DROP_HEIGHT]
    key.qpos = qpos
    return spec.to_xml()


def scene_with_step_up_ledge(
    seed: int = 0,
    rise: float = 0.20,
    roughness: float = 0.02,
    takeoff_roughness: float = 0.015,
) -> str:
    """MJCF XML of the Go2 above a rough StepUpLedgeTerrainCfg elevated landing."""
    from mjlab.entity.entity import Entity
    from src.assets.robots.unitree_go2.go2_constants import get_go2_robot_cfg
    from dogbird_training.terrains import StepUpLedgeTerrainCfg

    spec = Entity(get_go2_robot_cfg()).spec
    spec.meshdir = os.path.join(spec.modelfiledir, spec.meshdir)

    terrain_cfg = StepUpLedgeTerrainCfg(
        rise_range=(rise, rise),
        gap_width_range=(0.0, 0.0),
        roughness_range=(roughness, roughness),
        takeoff_roughness_range=(takeoff_roughness, takeoff_roughness),
        rubble_patch_size=(1.8, 1.8),
        takeoff_rubble_patch_size=(1.8, 1.8),
    )
    spec.worldbody.add_body(name="terrain")
    terrain_cfg.function(0.0, spec, np.random.default_rng(seed))

    size_x, size_y = terrain_cfg.size
    x_land = terrain_cfg.takeoff_length
    key = spec.keys[0]
    qpos = np.array(key.qpos, dtype=float)
    stand_z = qpos[2]
    qpos[:3] = [x_land + 0.60, size_y / 2, rise + stand_z + DROP_HEIGHT]
    key.qpos = qpos
    return spec.to_xml()


def _model_and_initial_data(model_xml_string: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    from dogbird_training.tasks.gap_smoke import gap_smoke_env_cfg

    m = mujoco.MjModel.from_xml_string(model_xml_string)
    gap_smoke_env_cfg().sim.mujoco.apply(m)  # training's timestep, solver, and flags
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    # Hold every joint at the default pose: position-actuator targets = keyframe qpos.
    for i in range(m.nu):
        joint = m.actuator_trnid[i, 0]
        d.ctrl[i] = d.qpos[m.jnt_qposadr[joint]]
    mujoco.mj_forward(m, d)
    return m, d


def drop_settle(
    model_xml_string: str, backend: Literal["cpu", "warp"], steps: int
) -> np.ndarray:
    """Drop the Go2 onto the landing, hold the default pose, return the final base position."""
    m, d = _model_and_initial_data(model_xml_string)
    if backend == "cpu":
        for _ in range(steps):
            mujoco.mj_step(m, d)
        return d.qpos[:3].copy()
    if backend == "warp":
        import mujoco_warp as mjw

        wm = mjw.put_model(m)
        wd = mjw.put_data(m, d, nworld=1)
        for _ in range(steps):
            mjw.step(wm, wd)
        return wd.qpos.numpy()[0, :3].copy()
    raise ValueError(f"unknown backend {backend!r}")


def scene_for_edge_strike(seed: int = 0, difficulty: float = 0.8) -> str:
    """MJCF XML placing the Go2 in free air inside the gap just before the landing edge."""
    from mjlab.entity.entity import Entity
    from src.assets.robots.unitree_go2.go2_constants import get_go2_robot_cfg

    spec = Entity(get_go2_robot_cfg()).spec
    spec.meshdir = os.path.join(spec.modelfiledir, spec.meshdir)

    terrain_cfg = GapDropTerrainCfg(gap_width_range=(0.70, 0.90), roughness_range=(0.0, 0.0))
    spec.worldbody.add_body(name="terrain")
    terrain_cfg.function(difficulty, spec, np.random.default_rng(seed))

    size_x, size_y = terrain_cfg.size
    x_land = terrain_cfg.takeoff_length + _lerp(terrain_cfg.gap_width_range, difficulty)
    drop = _lerp(terrain_cfg.drop_range, difficulty)
    key = spec.keys[0]
    qpos = np.array(key.qpos, dtype=float)
    # Spawn cleanly in free air (no t=0 penetration) so front calves/knees strike the landing edge.
    qpos[:3] = [x_land - 0.30, size_y / 2.0, -drop + 0.16]
    key.qpos = qpos
    return spec.to_xml()


def edge_strike_window(
    model_xml_string: str,
    backend: Literal["cpu", "warp"],
    vx: float = 1.5,
    steps: int = 50,
) -> tuple[np.ndarray, int]:
    """Launch Go2 horizontally into a landing edge and record base xyz over a short window (0.25 s).

    Returns (traj_xyz [steps, 3], num_contact_steps).
    """
    m, d = _model_and_initial_data(model_xml_string)
    assert d.ncon == 0, f"Initial state must be penetration-free, got {d.ncon} contacts at t=0"
    d.qvel[0] = vx
    mujoco.mj_forward(m, d)
    traj = np.zeros((steps, 3), dtype=np.float64)
    contact_steps = 0
    if backend == "cpu":
        for i in range(steps):
            mujoco.mj_step(m, d)
            traj[i] = d.qpos[:3]
            if d.ncon > 0:
                contact_steps += 1
        return traj, contact_steps
    if backend == "warp":
        import mujoco_warp as mjw

        wm = mjw.put_model(m)
        wd = mjw.put_data(m, d, nworld=1)
        for i in range(steps):
            mjw.step(wm, wd)
            traj[i] = wd.qpos.numpy()[0, :3]
            if int(wd.nacon.numpy()[0]) > 0:
                contact_steps += 1
        return traj, contact_steps
    raise ValueError(f"unknown backend {backend!r}")
