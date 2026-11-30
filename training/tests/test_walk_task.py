"""Unit tests for DogBird-GO2-Walk (Plan 3, Task 1)."""

from __future__ import annotations

import dogbird_training.tasks  # noqa: F401
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from dogbird_training.tasks.walk import ROUGH_WALK_TASK_ID, TASK_ID


def test_walk_task_registered_with_dc_motors():
    env_cfg = load_env_cfg(TASK_ID)
    rl_cfg = load_rl_cfg(TASK_ID)

    assert rl_cfg.experiment_name == "go2_walk"
    assert env_cfg.sim.mujoco.timestep == 0.005
    assert env_cfg.decimation == 4
    assert env_cfg.commands["twist"].rel_standing_envs == 0.15

    robot = env_cfg.scene.entities["robot"]
    # Must use our DC-motor actuators (not Unitree's velocity-unlimited BuiltinPositionActuatorCfg).
    for act in robot.articulation.actuators:
        assert not isinstance(act, BuiltinPositionActuatorCfg)
        assert getattr(act, "velocity_limit", None) is not None


def test_walk_task_actor_obs_is_proprioceptive_only():
    for tid in (TASK_ID, ROUGH_WALK_TASK_ID):
        env_cfg = load_env_cfg(tid)
        terms = list(env_cfg.observations["actor"].terms.keys())
        assert terms == [
            "base_ang_vel",
            "projected_gravity",
            "command",
            "phase",
            "joint_pos",
            "joint_vel",
            "actions",
        ], f"{tid} unexpected actor terms: {terms}"


def test_rough_walk_task_uses_dc_motors_and_rough_terrain():
    env_cfg = load_env_cfg(ROUGH_WALK_TASK_ID)
    rl_cfg = load_rl_cfg(ROUGH_WALK_TASK_ID)
    assert rl_cfg.experiment_name == "go2_walk_rough"
    assert env_cfg.scene.terrain.terrain_generator is not None
    assert env_cfg.commands["twist"].rel_standing_envs == 0.15
    for act in env_cfg.scene.entities["robot"].articulation.actuators:
        assert not isinstance(act, BuiltinPositionActuatorCfg)
        assert getattr(act, "velocity_limit", None) is not None
