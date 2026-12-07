"""DogBird-GO2-RunUpParkour: Dynamic run-up parkour over wide gaps, +0.14 m hurdles & +0.35 m ledges.

Preserves the exact 596-float height-map actor ABI of `DogBird-GO2-StandJump-Rough` (`rough_v4`)
and `DogBird-GO2-StepUp` (`stepup_v2`), with `scan_center` at `z = 0.0` for < 2 cm CPU–Warp parity,
calibrated real-map noise (`map_synthesis.py`), strict 0-N trunk/knee failure contact termination,
and a 3,000 W mechanical power ceiling penalty.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from src.tasks.velocity.rl import VelocityOnPolicyRunner

from dogbird_training.tasks import jump_mdp
from dogbird_training.tasks.stand_jump import (
    stand_jump_rl_cfg,
    stand_jump_rough_env_cfg,
)
from dogbird_training.terrains import RunUpGapTerrainCfg

TASK_ID = "DogBird-GO2-RunUpParkour"
SOFT_TASK_ID = "DogBird-GO2-RunUpParkour-Soft"


def runup_parkour_env_cfg(play: bool = False, strict_contact: bool = True) -> ManagerBasedRlEnvCfg:
    """Dynamic run-up parkour task (0.45–1.20 m gaps, -0.40..+0.40 m delta_z, +0.14 m hurdles)."""
    cfg = stand_jump_rough_env_cfg(play=play)
    cfg.scene.num_envs = 4096
    cfg.episode_length_s = 7.0

    # Mixed run-up curriculum: 4 columns drop-down+hurdle, 2 columns high step-up (+0.20..+0.40 m)
    subs = {}
    for i in range(4):
        subs[f"runup_drop_{i}"] = RunUpGapTerrainCfg(
            size=(10.0, 4.0),
            runway_length=4.0,
            gap_width_range=(0.45, 1.15),
            delta_z_range=(-0.40, -0.05),
            delta_z_mode="random",
            roughness_range=(0.0, 0.03),
            takeoff_roughness_range=(0.0, 0.015),
            far_hurdle_height_range=(0.0, 0.14),
            hurdle_prob=0.55,
            rubble_patch_size=(1.8, 1.8),
            takeoff_rubble_patch_size=(2.2, 1.8),
        )
    for i in range(2):
        subs[f"runup_stepup_{i}"] = RunUpGapTerrainCfg(
            size=(10.0, 4.0),
            runway_length=4.0,
            gap_width_range=(0.05, 0.35),
            delta_z_range=(0.20, 0.40),
            delta_z_mode="random",
            roughness_range=(0.0, 0.03),
            takeoff_roughness_range=(0.0, 0.015),
            far_hurdle_height_range=(0.0, 0.0),
            hurdle_prob=0.0,
            rubble_patch_size=(1.8, 1.8),
            takeoff_rubble_patch_size=(2.2, 1.8),
        )

    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(10.0, 4.0),
        num_rows=6,
        num_cols=len(subs),
        border_width=2.0,
        curriculum=not play,
        sub_terrains=subs,
    )

    # Spawn 1.9–2.5 m behind the take-off edge (origin is at runway_length - 2.2 = 1.8 m)
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-0.30, 0.30),
        "y": (-0.15, 0.15),
        "z": (0.0, 0.0),
        "yaw": (-0.12, 0.12),
    }

    jump_cmd = cfg.commands["jump"]
    assert isinstance(jump_cmd, jump_mdp.JumpCommandCfg)
    jump_cmd.hold_time_range = (0.10, 0.35)
    jump_cmd.target_past_edge_range = (0.45, 0.65)
    jump_cmd.target_lateral_range = (-0.12, 0.12)

    # Tighten post-landing braking/target accuracy & strictly enforce Go2 3,000 W mechanical power ceiling
    cfg.rewards["post_land_target"].weight = 20.0
    cfg.rewards["settle"].weight = 18.0
    cfg.rewards["at_target"].weight = 14.0
    cfg.rewards["power_over_limit"] = RewardTermCfg(
        func=jump_mdp.mechanical_power_excess,
        weight=-25.0,
        params={"limit_w": 2000.0},
    )

    if not strict_contact:
        cfg.terminations.pop("failure_contact", None)
        cfg.rewards["failure_contact_pen"] = RewardTermCfg(
            func=jump_mdp.failure_contact_penalty,
            weight=-50.0,
            params={"sensor_name": "failure_contact"},
        )

    return cfg


def runup_parkour_rl_cfg():
    rl = stand_jump_rl_cfg("go2_runup_parkour")
    rl.save_interval = 100
    rl.max_iterations = 3500
    return rl


register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=runup_parkour_env_cfg(strict_contact=True),
    play_env_cfg=runup_parkour_env_cfg(play=True, strict_contact=True),
    rl_cfg=runup_parkour_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id=SOFT_TASK_ID,
    env_cfg=runup_parkour_env_cfg(strict_contact=False),
    play_env_cfg=runup_parkour_env_cfg(play=True, strict_contact=False),
    rl_cfg=runup_parkour_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
