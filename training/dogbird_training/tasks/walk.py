"""DogBird-GO2-Walk: Go2 flat velocity-tracking walking policy with real DC-motor limits.

Uses Unitree's `unitree_go2_flat_env_cfg` (47-float proprioceptive actor obs, 12-float action,
dt = 0.005 s, decimation = 4) with `go2_entity_cfg()` so walking and jumping share identical
real-robot torque, velocity, and joint limits from `config/robots/go2_edu.yaml`.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from src.tasks.velocity.config.go2.env_cfgs import unitree_go2_flat_env_cfg, unitree_go2_rough_env_cfg
from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_ppo_runner_cfg
from src.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from dogbird_training.robot import go2_entity_cfg
from dogbird_training.tasks import jump_mdp
from dogbird_training.tasks.stand_jump import StandJumpPpoAlgorithmCfg
from dogbird_training.terrains import FallRecoveryTerrainCfg, NarrowBeamTerrainCfg

TASK_ID = "DogBird-GO2-Walk"
SYM_TASK_ID = "DogBird-GO2-Walk-Sym"
ROUGH_WALK_TASK_ID = "DogBird-GO2-Walk-Rough"
RUN_BEAM_TASK_ID = "DogBird-GO2-RunBeam"


def walk_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = unitree_go2_flat_env_cfg(play=play)
    cfg.scene.entities = {"robot": go2_entity_cfg()}
    cfg.sim.nconmax = 24
    cfg.sim.njmax = 300
    cfg.sim.mujoco.ccd_iterations = 50

    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    # Train more zero-velocity standing episodes so the Dog stops cleanly at the take-off edge.
    twist_cmd.rel_standing_envs = 0.15
    if not play:
        twist_cmd.ranges.lin_vel_x = (-0.6, 1.0)
        twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
        twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)
    return cfg


def walk_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = unitree_go2_ppo_runner_cfg()
    cfg.experiment_name = "go2_walk"
    cfg.save_interval = 100
    cfg.max_iterations = 3000
    return cfg


def walk_sym_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = walk_rl_cfg()
    alg_fields = {
        name: getattr(cfg.algorithm, name)
        for name in RslRlPpoAlgorithmCfg.__dataclass_fields__
    }
    alg_fields["entropy_coef"] = 0.005
    cfg.algorithm = StandJumpPpoAlgorithmCfg(
        **alg_fields,
        symmetry_cfg={
            "use_data_augmentation": True,
            "use_mirror_loss": True,
            "mirror_loss_coeff": 1.0,
            "data_augmentation_func": "dogbird_training.tasks.symmetry:walk_symmetry",
        },
    )
    return cfg


def walk_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Rough-terrain Go2 walker with identical 47-float proprioceptive actor obs & real DC motors."""
    cfg = unitree_go2_rough_env_cfg(play=play)
    cfg.scene.entities = {"robot": go2_entity_cfg()}
    cfg.scene.num_envs = 2048
    cfg.sim.nconmax = 24
    cfg.sim.njmax = 300
    cfg.sim.mujoco.ccd_iterations = 50

    # Keep the exact 47-float proprioceptive actor obs layout (drop height_scan if present).
    for k in list(cfg.observations["actor"].terms.keys()):
        if k not in ("base_ang_vel", "projected_gravity", "command", "phase", "joint_pos", "joint_vel", "actions"):
            cfg.observations["actor"].terms.pop(k)

    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.rel_standing_envs = 0.15
    if not play:
        twist_cmd.ranges.lin_vel_x = (-0.6, 1.0)
        twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
        twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)
    return cfg


def walk_rough_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = walk_rl_cfg()
    cfg.experiment_name = "go2_walk_rough"
    cfg.save_interval = 100
    cfg.max_iterations = 1500
    return cfg


def run_beam_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Dynamic rough running (1.5–2.2 m/s) with identical 47-float proprioceptive actor ABI.

    Warm-started from `walk_rough_v2` so it drops straight into C++ PolicyRunner without ABI changes.
    """
    cfg = walk_rough_env_cfg(play=play)
    cfg.scene.num_envs = 8192
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(10.0, 4.0),
        num_rows=6,
        num_cols=4,
        border_width=2.0,
        curriculum=not play,
        sub_terrains={
            "rough_0": FallRecoveryTerrainCfg(size=(10.0, 4.0), roughness_range=(0.0, 0.02), rubble_patch_size=(2.4, 2.0)),
            "rough_1": FallRecoveryTerrainCfg(size=(10.0, 4.0), roughness_range=(0.0, 0.025), rubble_patch_size=(2.4, 2.0)),
            "rough_2": FallRecoveryTerrainCfg(size=(10.0, 4.0), roughness_range=(0.0, 0.03), rubble_patch_size=(2.4, 2.0)),
            "rough_3": FallRecoveryTerrainCfg(size=(10.0, 4.0), roughness_range=(0.0, 0.03), rubble_patch_size=(2.4, 2.0)),
        },
    )
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.rel_standing_envs = 0.15
    if not play:
        twist_cmd.ranges.lin_vel_x = (-0.5, 2.0)
        twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
        twist_cmd.ranges.ang_vel_z = (-1.2, 1.2)
    # Strongly reward 1.5–2.0 m/s athletic running while enforcing upright z = 0.33 m stance (no spider-crouch).
    if "track_linear_velocity" in cfg.rewards:
        cfg.rewards["track_linear_velocity"].weight = 6.0
        cfg.rewards["track_linear_velocity"].params["std"] = 0.65
    if "pose" in cfg.rewards:
        cfg.rewards["pose"].weight = 0.45
    if "action_rate_l2" in cfg.rewards:
        cfg.rewards["action_rate_l2"].weight = -0.015
    if "foot_gait" in cfg.rewards:
        cfg.rewards["foot_gait"].weight = 0.15
    cfg.rewards["base_height_l2"] = RewardTermCfg(
        func=jump_mdp.base_height_l2,
        weight=-25.0,
        params={"target_height": 0.33, "crouch_mult": 2.5},
    )
    cfg.rewards["power_over_limit"] = RewardTermCfg(
        func=jump_mdp.mechanical_power_excess,
        weight=-5.0,
        params={"limit_w": 2400.0},
    )
    return cfg


def run_beam_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = walk_sym_rl_cfg()
    cfg.experiment_name = "go2_run_beam"
    cfg.save_interval = 100
    cfg.max_iterations = 2500
    return cfg


register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=walk_env_cfg(),
    play_env_cfg=walk_env_cfg(play=True),
    rl_cfg=walk_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id=SYM_TASK_ID,
    env_cfg=walk_env_cfg(),
    play_env_cfg=walk_env_cfg(play=True),
    rl_cfg=walk_sym_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id=ROUGH_WALK_TASK_ID,
    env_cfg=walk_rough_env_cfg(),
    play_env_cfg=walk_rough_env_cfg(play=True),
    rl_cfg=walk_rough_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id=RUN_BEAM_TASK_ID,
    env_cfg=run_beam_env_cfg(),
    play_env_cfg=run_beam_env_cfg(play=True),
    rl_cfg=run_beam_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
