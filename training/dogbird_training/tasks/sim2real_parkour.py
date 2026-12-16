"""Plan 12 Task 2: Sim-to-Real Hardened Parkour Task (Banked ±15 deg + Chained Stones + Latency/Torque/Friction DR).

Maintains the exact 596-float ONNX actor observation ABI and Go2 hardware actuator limits.
Excludes torso payload randomization per Plan 12 locked user decision.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import register_mjlab_task

from dogbird_training.tasks import jump_mdp
from dogbird_training.tasks.stand_jump import (
    stand_jump_rough_env_cfg,
    stand_jump_rl_cfg,
    stepup_env_cfg,
)
from dogbird_training.terrains import BankedChainedTerrainCfg, GapDropTerrainCfg


def sim2real_parkour_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Standing drop-down + banked (±15 deg) + chained stepping-stone jump task with sim-to-real DR."""
    cfg = stand_jump_rough_env_cfg(play=play)
    cfg.scene.num_envs = 2048

    # Replace joint_pos action with 0-2 tick (0-40 ms @ 50 Hz) delayed action buffer.
    old_act = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = jump_mdp.DelayedJointPositionActionCfg(
        entity_name=old_act.entity_name,
        actuator_names=old_act.actuator_names,
        scale=old_act.scale,
        use_default_offset=old_act.use_default_offset,
        delay_steps_range=(0, 2) if not play else (1, 1),
    )

    # Sim-to-real DR: foot friction [0.35, 1.15] (absolute mu) & motor torque/PD gain [0.90, 1.10] (no payload DR).
    cfg.events["foot_friction"] = EventTermCfg(
        func=dr.geom_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=(".*_foot_collision",)),
            "ranges": (0.35, 1.15),
            "operation": "abs",
            "distribution": "uniform",
        },
    )
    cfg.events["motor_torque_gain"] = EventTermCfg(
        func=dr.pd_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", actuator_ids=slice(None)),
            "kp_range": (0.90, 1.10),
            "kd_range": (0.90, 1.10),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # Analytic box/hybrid sub-terrains: mix rough drop-downs, ±15 deg banked slabs, and chained stepping stones.
    assert cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
    tg = cfg.scene.terrain.terrain_generator
    tg.num_rows = 4
    tg.num_cols = 8
    tg.curriculum = False
    cfg.curriculum = {}
    cfg.scene.terrain.max_init_terrain_level = None

    tg.sub_terrains = {
        "rough_drop_0": GapDropTerrainCfg(
            gap_width_range=(0.25, 0.55),
            drop_range=(0.05, 0.35),
            drop_mode="random",
            roughness_range=(0.0, 0.025),
            takeoff_roughness_range=(0.0, 0.02),
            rubble_patch_size=(1.8, 1.8),
            takeoff_rubble_patch_size=(1.6, 1.8),
        ),
        "rough_drop_1": GapDropTerrainCfg(
            gap_width_range=(0.30, 0.60),
            drop_range=(0.10, 0.40),
            drop_mode="random",
            roughness_range=(0.01, 0.025),
            takeoff_roughness_range=(0.0, 0.02),
            rubble_patch_size=(1.8, 1.8),
            takeoff_rubble_patch_size=(1.6, 1.8),
        ),
        "banked_pos_0": BankedChainedTerrainCfg(
            gap_width_range=(0.25, 0.55),
            delta_z_range=(-0.35, -0.05),
            bank_roll_deg_range=(5.0, 15.0),
            num_stones=1,
        ),
        "banked_neg_0": BankedChainedTerrainCfg(
            gap_width_range=(0.25, 0.55),
            delta_z_range=(-0.35, -0.05),
            bank_roll_deg_range=(-15.0, -5.0),
            num_stones=1,
        ),
        "banked_pos_1": BankedChainedTerrainCfg(
            gap_width_range=(0.20, 0.50),
            delta_z_range=(-0.25, 0.05),
            bank_roll_deg_range=(8.0, 15.0),
            num_stones=1,
        ),
        "banked_neg_1": BankedChainedTerrainCfg(
            gap_width_range=(0.20, 0.50),
            delta_z_range=(-0.25, 0.05),
            bank_roll_deg_range=(-15.0, -8.0),
            num_stones=1,
        ),
        "chained_flat": BankedChainedTerrainCfg(
            gap_width_range=(0.30, 0.50),
            delta_z_range=(-0.25, 0.05),
            bank_roll_deg_range=(-5.0, 5.0),
            num_stones=2,
            stone_length_range=(0.95, 1.25),
            second_gap_width_range=(0.35, 0.55),
        ),
        "chained_banked": BankedChainedTerrainCfg(
            gap_width_range=(0.25, 0.50),
            delta_z_range=(-0.25, -0.05),
            bank_roll_deg_range=(-15.0, 15.0),
            num_stones=2,
            stone_length_range=(1.00, 1.30),
            second_gap_width_range=(0.35, 0.50),
        ),
    }

    # Diagonal lateral targets for banked/chained parkour
    cfg.commands["jump"].target_lateral_range = (-0.25, 0.25)

    # Keep synthesized real-map noise active during training
    if not play:
        cfg.observations["actor"].terms["height_grid"] = ObservationTermCfg(
            func=jump_mdp.synthesized_height_grid,
            params={"sensor_name": "jump_scan", "command_name": "jump"},
        )
        cfg.observations["actor"].terms["height_uncertainty"] = ObservationTermCfg(
            func=jump_mdp.synthesized_height_uncertainty,
            params={"sensor_name": "jump_scan", "command_name": "jump"},
        )

    return cfg


def sim2real_parkour_rl_cfg():
    return stand_jump_rl_cfg(experiment_name="go2_sim2real_parkour")


register_mjlab_task(
    task_id="DogBird-GO2-Sim2Real-Parkour",
    env_cfg=sim2real_parkour_env_cfg(play=False),
    play_env_cfg=sim2real_parkour_env_cfg(play=True),
    rl_cfg=sim2real_parkour_rl_cfg(),
)


def sim2real_stepup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Sim-to-real hardened standing step-up task (0-1 tick delay, torque [0.90, 1.10], friction [0.35, 1.15])."""
    cfg = stepup_env_cfg(play=play)
    old_act = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = jump_mdp.DelayedJointPositionActionCfg(
        entity_name=old_act.entity_name,
        actuator_names=old_act.actuator_names,
        scale=old_act.scale,
        use_default_offset=old_act.use_default_offset,
        delay_steps_range=(0, 1) if not play else (1, 1),
    )
    cfg.events["foot_friction"] = EventTermCfg(
        func=dr.geom_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=(".*_foot_collision",)),
            "ranges": (0.35, 1.15),
            "operation": "abs",
            "distribution": "uniform",
        },
    )
    cfg.events["motor_torque_gain"] = EventTermCfg(
        func=dr.pd_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", actuator_ids=slice(None)),
            "kp_range": (0.90, 1.10),
            "kd_range": (0.90, 1.10),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    return cfg


def sim2real_stepup_rl_cfg():
    return stand_jump_rl_cfg(experiment_name="go2_sim2real_stepup")


register_mjlab_task(
    task_id="DogBird-GO2-Sim2Real-StepUp",
    env_cfg=sim2real_stepup_env_cfg(play=False),
    play_env_cfg=sim2real_stepup_env_cfg(play=True),
    rl_cfg=sim2real_stepup_rl_cfg(),
)
