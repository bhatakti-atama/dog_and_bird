"""DogBird-GO2-FallRecovery: Autonomous self-righting policy from side-roll or inverted tumbles.

Uses the exact 47-float proprioceptive actor observation layout of `DogBird-GO2-Walk`
(command = [0, 0, 0], phase = [0, 0]) so C++ `PolicyRunner` dispatches `recover_v1`
with zero additional sensor plumbing.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import rewards as envs_rewards
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from src.tasks.velocity import mdp as unitree_mdp
from src.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from dogbird_training.tasks import jump_mdp
from dogbird_training.tasks.walk import walk_rough_env_cfg, walk_sym_rl_cfg
from dogbird_training.terrains import FallRecoveryTerrainCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

TASK_ID = "DogBird-GO2-FallRecovery"


def upright_progress(env: ManagerBasedRlEnv, asset_name: str = "robot") -> torch.Tensor:
    """Smooth uprightness reward: linear from -1 (inverted) to +1 (upright), plus sharp upright bonus."""
    robot = env.scene[asset_name]
    gz = robot.data.projected_gravity_b[:, 2]  # -1.0 when perfectly upright, +1.0 when inverted
    linear = 0.5 * (1.0 - gz)  # [0, 1]
    sharp = torch.exp(-(((1.0 + gz) / 0.15) ** 2))
    return linear + 2.0 * sharp


def stand_height_when_upright(
    env: ManagerBasedRlEnv,
    asset_name: str = "robot",
    target_z: float = 0.34,
) -> torch.Tensor:
    """Reward reaching nominal standing height once righted (proj_g_z < -0.5)."""
    robot = env.scene[asset_name]
    gz = robot.data.projected_gravity_b[:, 2]
    z = robot.data.root_link_pos_w[:, 2]
    gate = (gz < -0.5).float()
    return gate * torch.exp(-(((z - target_z) / 0.08) ** 2))


def stand_pose_when_upright(env: ManagerBasedRlEnv, asset_name: str = "robot") -> torch.Tensor:
    """Reward returning joints to nominal standing pose once upright."""
    robot = env.scene[asset_name]
    gz = robot.data.projected_gravity_b[:, 2]
    q_err = robot.data.joint_pos - robot.data.default_joint_pos
    gate = (gz < -0.75).float()
    return gate * torch.exp(-torch.sum(q_err * q_err, dim=-1) / 1.5)


def fall_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = walk_rough_env_cfg(play=play)
    cfg.scene.num_envs = 4096
    cfg.episode_length_s = 6.0

    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(6.0, 6.0),
        num_rows=4,
        num_cols=4,
        border_width=2.0,
        curriculum=False,
        sub_terrains={
            f"rec_{i}": FallRecoveryTerrainCfg(
                size=(6.0, 6.0),
                roughness_range=(0.0, 0.05),
                rubble_patch_size=(2.4, 2.4),
            )
            for i in range(4)
        },
    )

    # Zero-velocity command (pure self-righting & stand-up)
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.rel_standing_envs = 1.0
    twist_cmd.ranges.lin_vel_x = (0.0, 0.0)
    twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
    twist_cmd.ranges.ang_vel_z = (0.0, 0.0)

    # Spawn fallen cleanly above rough rubble (avoids deep initial penetration NaNs in Warp)
    cfg.events.pop("push_robot", None)
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-0.4, 0.4),
        "y": (-0.4, 0.4),
        "z": (0.02, 0.12),
        "roll": (-math.pi, math.pi),
        "pitch": (-1.2, 1.2),
        "yaw": (-math.pi, math.pi),
    }

    # No fell_over termination — the robot starts fallen!
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=unitree_mdp.time_out, time_out=True),
    }

    unitree_rewards = cfg.rewards
    cfg.rewards = {
        "upright_progress": RewardTermCfg(func=upright_progress, weight=4.0),
        "stand_height": RewardTermCfg(func=stand_height_when_upright, weight=3.0),
        "stand_pose": RewardTermCfg(func=stand_pose_when_upright, weight=2.5),
        "action_rate_l2": unitree_rewards["action_rate_l2"],
        "joint_acc_l2": unitree_rewards["joint_acc_l2"],
        "joint_pos_limits": unitree_rewards["joint_pos_limits"],
        "torque_l2": RewardTermCfg(func=envs_rewards.joint_torques_l2, weight=-1.0e-5),
        "power_over_limit": RewardTermCfg(
            func=jump_mdp.mechanical_power_excess,
            weight=-5.0,
            params={"limit_w": 2600.0},
        ),
    }
    cfg.rewards["action_rate_l2"].weight = -0.04
    cfg.rewards["joint_pos_limits"].weight = -2.0
    cfg.curriculum = {}
    return cfg


def fall_recovery_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = walk_sym_rl_cfg()
    cfg.experiment_name = "go2_fall_recovery"
    cfg.save_interval = 100
    cfg.max_iterations = 2000
    return cfg


register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=fall_recovery_env_cfg(),
    play_env_cfg=fall_recovery_env_cfg(play=True),
    rl_cfg=fall_recovery_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
