"""DogBird-GO2-HfieldParkour: Multi-biome 4 cm continuous <hfield> parkour tasks (Plan 11 Task 2).

Registers:
- `DogBird-GO2-HfieldParkour`: Multi-biome run-up hurdle & high step-up across desert_canyon,
  alpine_scree, and urban_rubble 4 cm continuous <hfield>s.
- `DogBird-GO2-HfieldStandDrop`: Multi-biome standing drop-down fine-tune task (`rough_v4` warm-start).
- `DogBird-GO2-HfieldStepUp`: Multi-biome standing step-up fine-tune task (`stepup_v2` warm-start).

All tasks preserve the exact 596-float height-map actor ABI, `scan_center` at `z = 0.0`, real
Go2 EDU actuator limits (`config/robots/go2_edu.yaml`), strict 0-N failure-contact termination,
and Go2's 3,000 W mechanical power ceiling penalty.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from src.tasks.velocity.rl import VelocityOnPolicyRunner

from dogbird_training.tasks import jump_mdp
from dogbird_training.tasks.runup_parkour import runup_parkour_env_cfg, runup_parkour_rl_cfg
from dogbird_training.tasks.stand_jump import stand_jump_rl_cfg, stand_jump_rough_env_cfg
from dogbird_training.terrains import BIOME_NAMES, ContinuousHfieldBiomeCfg

HFIELD_PARKOUR_TASK_ID = "DogBird-GO2-HfieldParkour"
HFIELD_STAND_DROP_TASK_ID = "DogBird-GO2-HfieldStandDrop"
HFIELD_STEPUP_TASK_ID = "DogBird-GO2-HfieldStepUp"


def hfield_stand_drop_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Standing drop-down fine-tuning across all 3 continuous 4 cm <hfield> biomes."""
    cfg = stand_jump_rough_env_cfg(play=play)
    cfg.scene.num_envs = 2048

    # Use 0.12 m grid spacing in MuJoCo Warp training (0.04 m overflows Warp's hardcoded 50-triangle
    # per-geom limit when Go2's torso contacts the hfield); CPU/ROS 2/Blender worlds use full 0.04 m.
    subs = {
        f"drop_{biome}": ContinuousHfieldBiomeCfg(
            biome=biome,  # type: ignore[arg-type]
            size=(8.0, 4.0),
            resolution_m=0.12,
            takeoff_length=3.0,
            spawn_before_edge=0.5,
            gap_width_range=(0.25, 0.60),
            delta_z_range=(-0.40, -0.05),
            delta_z_mode="random",
            roughness_range=(0.01, 0.035),
            takeoff_roughness_range=(0.005, 0.02),
        )
        for biome in BIOME_NAMES
    }
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 4.0),
        num_rows=5,
        num_cols=len(subs),
        border_width=2.0,
        curriculum=not play,
        sub_terrains=subs,
    )
    cfg.rewards["power_over_limit"] = RewardTermCfg(
        func=jump_mdp.mechanical_power_excess,
        weight=-25.0,
        params={"limit_w": 2650.0},
    )
    cfg.rewards["settle"].weight = 14.0
    cfg.rewards["post_land_target"].weight = 14.0
    return cfg


def hfield_stepup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Standing step-up fine-tuning across all 3 continuous 4 cm <hfield> biomes."""
    cfg = stand_jump_rough_env_cfg(play=play)
    cfg.scene.num_envs = 2048

    subs = {
        f"stepup_{biome}": ContinuousHfieldBiomeCfg(
            biome=biome,  # type: ignore[arg-type]
            size=(8.0, 4.0),
            resolution_m=0.12,
            takeoff_length=3.0,
            spawn_before_edge=0.5,
            gap_width_range=(0.02, 0.16),
            delta_z_range=(0.12, 0.26),
            delta_z_mode="random",
            roughness_range=(0.01, 0.03),
            takeoff_roughness_range=(0.005, 0.02),
        )
        for biome in BIOME_NAMES
    }
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 4.0),
        num_rows=5,
        num_cols=len(subs),
        border_width=2.0,
        curriculum=not play,
        sub_terrains=subs,
    )
    cfg.rewards["power_over_limit"] = RewardTermCfg(
        func=jump_mdp.mechanical_power_excess,
        weight=-25.0,
        params={"limit_w": 2650.0},
    )
    cfg.rewards["settle"].weight = 14.0
    cfg.rewards["post_land_target"].weight = 14.0
    return cfg


def hfield_parkour_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Multi-biome continuous 4 cm <hfield> run-up parkour (hurdle + high step-up)."""
    cfg = runup_parkour_env_cfg(play=play, strict_contact=True)
    cfg.scene.num_envs = 2048

    subs: dict[str, ContinuousHfieldBiomeCfg] = {}
    for biome in BIOME_NAMES:
        subs[f"hurdle_{biome}"] = ContinuousHfieldBiomeCfg(
            biome=biome,  # type: ignore[arg-type]
            size=(10.0, 4.0),
            resolution_m=0.12,
            takeoff_length=4.0,
            spawn_before_edge=2.2,
            gap_width_range=(0.55, 1.00),
            delta_z_range=(-0.35, -0.10),
            delta_z_mode="random",
            roughness_range=(0.01, 0.03),
            takeoff_roughness_range=(0.005, 0.02),
            far_hurdle_height_range=(0.0, 0.14),
            hurdle_prob=0.65,
        )
        subs[f"stepup_{biome}"] = ContinuousHfieldBiomeCfg(
            biome=biome,  # type: ignore[arg-type]
            size=(10.0, 4.0),
            resolution_m=0.12,
            takeoff_length=4.0,
            spawn_before_edge=2.2,
            gap_width_range=(0.10, 0.55),
            delta_z_range=(0.20, 0.40),
            delta_z_mode="random",
            roughness_range=(0.01, 0.03),
            takeoff_roughness_range=(0.005, 0.02),
            far_hurdle_height_range=(0.0, 0.0),
            hurdle_prob=0.0,
        )

    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(10.0, 4.0),
        num_rows=5,
        num_cols=len(subs),
        border_width=2.0,
        curriculum=not play,
        sub_terrains=subs,
    )
    return cfg


def hfield_stand_drop_rl_cfg():
    cfg = stand_jump_rl_cfg()
    cfg.experiment_name = "go2_hfield_stand_drop"
    return cfg


def hfield_stepup_rl_cfg():
    cfg = stand_jump_rl_cfg()
    cfg.experiment_name = "go2_hfield_stepup"
    return cfg


def hfield_parkour_rl_cfg():
    cfg = runup_parkour_rl_cfg()
    cfg.experiment_name = "go2_hfield_parkour"
    return cfg


register_mjlab_task(
    task_id=HFIELD_PARKOUR_TASK_ID,
    env_cfg=hfield_parkour_env_cfg(play=False),
    play_env_cfg=hfield_parkour_env_cfg(play=True),
    rl_cfg=hfield_parkour_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id=HFIELD_STAND_DROP_TASK_ID,
    env_cfg=hfield_stand_drop_env_cfg(play=False),
    play_env_cfg=hfield_stand_drop_env_cfg(play=True),
    rl_cfg=hfield_stand_drop_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id=HFIELD_STEPUP_TASK_ID,
    env_cfg=hfield_stepup_env_cfg(play=False),
    play_env_cfg=hfield_stepup_env_cfg(play=True),
    rl_cfg=hfield_stepup_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
