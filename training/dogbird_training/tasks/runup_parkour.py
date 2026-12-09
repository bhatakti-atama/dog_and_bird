"""DogBird-GO2-RunUpParkour: Dynamic run-up parkour over wide gaps, +0.14 m hurdles & +0.35 m ledges.

Preserves the exact 596-float height-map actor ABI of `DogBird-GO2-StandJump-Rough` (`rough_v4`)
and `DogBird-GO2-StepUp` (`stepup_v2`), with `scan_center` at `z = 0.0` for < 2 cm CPU–Warp parity,
calibrated real-map noise (`map_synthesis.py`), strict 0-N trunk/knee failure contact termination,
and a 3,000 W mechanical power ceiling penalty.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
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
DYN_JUMP_TASK_ID = "DogBird-GO2-DynJump"
RUNUP_HURDLE_TASK_ID = "DogBird-GO2-RunUpHurdle"
RUNUP_STEPUP_TASK_ID = "DogBird-GO2-RunUpStepUp"


def runup_parkour_env_cfg(play: bool = False, strict_contact: bool = True) -> ManagerBasedRlEnvCfg:
    """Dynamic run-up parkour task (0.45–1.20 m gaps, -0.40..+0.40 m delta_z, +0.14 m hurdles)."""
    cfg = stand_jump_rough_env_cfg(play=play)
    cfg.scene.num_envs = 4096
    cfg.episode_length_s = 7.0

    # Balanced 3 drop+hurdle + 3 high step-up (+0.20..+0.42 m) columns so both Jump 1 hurdle & Jump 2 +0.38 m ledge nail 0-N.
    subs = {}
    for i in range(3):
        subs[f"runup_drop_{i}"] = RunUpGapTerrainCfg(
            size=(10.0, 4.0),
            runway_length=4.0,
            gap_width_range=(0.45, 1.15),
            delta_z_range=(-0.40, -0.05),
            delta_z_mode="random",
            roughness_range=(0.0, 0.03),
            takeoff_roughness_range=(0.01, 0.02),
            far_hurdle_height_range=(0.0, 0.14),
            hurdle_prob=0.55,
            rubble_patch_size=(1.8, 1.8),
            takeoff_rubble_patch_size=(2.2, 1.8),
        )
    for i in range(3):
        subs[f"runup_stepup_{i}"] = RunUpGapTerrainCfg(
            size=(10.0, 4.0),
            runway_length=4.0,
            gap_width_range=(0.05, 0.35),
            delta_z_range=(0.20, 0.42),
            delta_z_mode="random",
            roughness_range=(0.0, 0.03),
            takeoff_roughness_range=(0.01, 0.02),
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
    jump_cmd.takeoff_length = 4.0
    jump_cmd.subterrain_size = (10.0, 4.0)
    jump_cmd.spawn_before_edge = 2.2
    jump_cmd.hold_time_range = (0.10, 0.35)
    jump_cmd.target_past_edge_range = (0.45, 0.65)
    jump_cmd.target_lateral_range = (-0.12, 0.12)

    # Plan 10a: ±10 cm longitudinal height-map edge-shift DR during training (disabled in play/parity).
    if not play:
        cfg.observations["actor"].terms["height_grid"].params["edge_shift_x_range"] = (-0.10, 0.10)
        cfg.observations["actor"].terms["height_uncertainty"].params["edge_shift_x_range"] = (-0.10, 0.10)

    # Tighten post-landing braking/target accuracy & strictly enforce Go2 3,000 W mechanical power ceiling
    cfg.rewards["post_land_target"].weight = 20.0
    cfg.rewards["settle"].weight = 18.0
    cfg.rewards["at_target"].weight = 14.0
    # Strong upright & flat running posture during the 2.2 m approach + hard anti-crouch termination (< 0.24 m).
    cfg.rewards["approach_base_height"] = RewardTermCfg(
        func=jump_mdp.approach_base_height_l2,
        weight=-120.0,
        params={"command_name": "jump", "target_height": 0.33, "edge_clearance_m": 0.45, "crouch_mult": 3.0},
    )
    cfg.rewards["approach_upright_pose"] = RewardTermCfg(
        func=jump_mdp.approach_upright_pose,
        weight=4.0,
        params={"command_name": "jump", "target_height": 0.33, "edge_clearance_m": 0.45, "tilt_std": 0.08},
    )
    cfg.rewards["approach_flat_orientation"] = RewardTermCfg(
        func=jump_mdp.approach_flat_orientation_l2,
        weight=-45.0,
        params={"command_name": "jump", "edge_clearance_m": 0.45},
    )
    cfg.rewards["hip_neutral"] = RewardTermCfg(
        func=jump_mdp.hip_neutral,
        weight=2.0,
        params={"command_name": "jump"},
    )
    cfg.terminations["crouch_in_approach"] = TerminationTermCfg(
        func=jump_mdp.crouch_in_approach,
        params={"command_name": "jump", "min_height_m": 0.24, "edge_clearance_m": 0.55},
    )
    cfg.rewards["power_over_limit"] = RewardTermCfg(
        func=jump_mdp.mechanical_power_excess,
        weight=-25.0,
        params={"limit_w": 2650.0},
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
    rl.num_steps_per_env = 24
    rl.algorithm.entropy_coef = 0.0005
    if rl.algorithm.symmetry_cfg is not None:
        rl.algorithm.symmetry_cfg = dict(rl.algorithm.symmetry_cfg)
        rl.algorithm.symmetry_cfg["mirror_loss_coeff"] = 0.25
    rl.save_interval = 100
    rl.max_iterations = 3500
    return rl


def runup_hurdle_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Dedicated upright run-up drop + occluder hurdle specialist (100% of envs on Jump 1 regime)."""
    cfg = runup_parkour_env_cfg(play=play, strict_contact=True)
    subs = {}
    for i in range(6):
        subs[f"runup_hurdle_{i}"] = RunUpGapTerrainCfg(
            size=(10.0, 4.0),
            runway_length=4.0,
            gap_width_range=(0.45, 1.15),
            delta_z_range=(-0.40, -0.05),
            delta_z_mode="random",
            roughness_range=(0.0, 0.03),
            takeoff_roughness_range=(0.01, 0.02),
            far_hurdle_height_range=(0.0, 0.14),
            hurdle_prob=0.70,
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
    return cfg


def runup_stepup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Dedicated upright run-up step-up specialist (100% of envs on +0.20..+0.42 m rough ledges)."""
    cfg = runup_parkour_env_cfg(play=play, strict_contact=True)
    # 6 columns of flush-riser rough step-up ledges produce >= 32 initial contacts in mjwarp.put_data.
    cfg.sim.nconmax = 48
    cfg.sim.njmax = 360
    subs = {}
    for i in range(6):
        subs[f"runup_stepup_{i}"] = RunUpGapTerrainCfg(
            size=(10.0, 4.0),
            runway_length=4.0,
            gap_width_range=(0.05, 0.35),
            delta_z_range=(0.20, 0.42),
            delta_z_mode="random",
            roughness_range=(0.0, 0.03),
            takeoff_roughness_range=(0.01, 0.02),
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
    return cfg


def runup_hurdle_rl_cfg():
    rl = runup_parkour_rl_cfg()
    rl.experiment_name = "go2_runup_hurdle"
    rl.algorithm.entropy_coef = 0.0002
    return rl


def runup_stepup_rl_cfg():
    rl = runup_parkour_rl_cfg()
    rl.experiment_name = "go2_runup_stepup"
    return rl


def dyn_jump_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Mid-stride momentum-preserving dynamic jumper (ANYmal-Parkour-style Run -> Jump handoff).

    Spawns 0.55–1.05 m before the take-off edge with randomized forward entry velocity
    (0.8–2.0 m/s) and stride joint poses/velocities so it seamlessly absorbs a live
    handoff from `run_v5` without stopping, clears 0.90 m + 0.14 m occluder hurdles
    and +0.38 m rough ledges with strict 0-N contact, and brakes cleanly on target.
    """
    cfg = stand_jump_rough_env_cfg(play=play)
    cfg.scene.num_envs = 2048
    cfg.episode_length_s = 4.5

    subs = {}
    for i in range(4):
        subs[f"dyn_drop_{i}"] = RunUpGapTerrainCfg(
            size=(8.0, 4.0),
            runway_length=2.5,
            spawn_before_edge=0.90,
            gap_width_range=(0.50, 1.15),
            delta_z_range=(-0.40, -0.05),
            delta_z_mode="random",
            roughness_range=(0.0, 0.03),
            takeoff_roughness_range=(0.01, 0.02),
            far_hurdle_height_range=(0.0, 0.14),
            hurdle_prob=0.60,
            rubble_patch_size=(1.8, 1.8),
            takeoff_rubble_patch_size=(1.6, 1.8),
        )
    for i in range(2):
        subs[f"dyn_stepup_{i}"] = RunUpGapTerrainCfg(
            size=(8.0, 4.0),
            runway_length=2.5,
            spawn_before_edge=0.90,
            gap_width_range=(0.05, 0.35),
            delta_z_range=(0.20, 0.42),
            delta_z_mode="random",
            roughness_range=(0.0, 0.03),
            takeoff_roughness_range=(0.01, 0.02),
            far_hurdle_height_range=(0.0, 0.0),
            hurdle_prob=0.0,
            rubble_patch_size=(1.8, 1.8),
            takeoff_rubble_patch_size=(1.6, 1.8),
        )

    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 4.0),
        num_rows=6,
        num_cols=len(subs),
        border_width=2.0,
        curriculum=not play,
        sub_terrains=subs,
    )

    # Spawn 0.55–1.05 m before take-off edge ALREADY running upright at 1.0–1.85 m/s mid-stride.
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-0.25, 0.25),
        "y": (-0.15, 0.15),
        "z": (0.00, 0.04),
        "roll": (-0.06, 0.06),
        "pitch": (-0.08, 0.08),
        "yaw": (-0.10, 0.10),
    }
    cfg.events["reset_base"].params["velocity_range"] = {
        "x": (1.00, 1.85),
        "y": (-0.15, 0.15),
        "z": (-0.10, 0.10),
        "roll": (-0.15, 0.15),
        "pitch": (-0.20, 0.20),
        "yaw": (-0.25, 0.25),
    }
    if "reset_robot_joints" in cfg.events:
        cfg.events["reset_robot_joints"].params["position_range"] = (-0.10, 0.10)
        cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.6, 0.6)

    jump_cmd = cfg.commands["jump"]
    assert isinstance(jump_cmd, jump_mdp.JumpCommandCfg)
    jump_cmd.takeoff_length = 2.5
    jump_cmd.subterrain_size = (8.0, 4.0)
    jump_cmd.spawn_before_edge = 0.90
    jump_cmd.hold_time_range = (0.0, 0.0)
    jump_cmd.target_past_edge_range = (0.45, 0.65)
    jump_cmd.target_lateral_range = (-0.12, 0.12)

    # No wait-before-go termination since Go2 enters mid-stride at full running speed.
    cfg.terminations.pop("moved_before_go", None)

    if not play:
        cfg.observations["actor"].terms["height_grid"].params["edge_shift_x_range"] = (-0.10, 0.10)
        cfg.observations["actor"].terms["height_uncertainty"].params["edge_shift_x_range"] = (-0.10, 0.10)

    cfg.rewards["post_land_target"].weight = 22.0
    cfg.rewards["settle"].weight = 20.0
    cfg.rewards["at_target"].weight = 16.0
    cfg.rewards["power_over_limit"] = RewardTermCfg(
        func=jump_mdp.mechanical_power_excess,
        weight=-25.0,
        params={"limit_w": 2650.0},
    )
    return cfg


def dyn_jump_rl_cfg():
    rl = stand_jump_rl_cfg("go2_dyn_jump")
    rl.num_steps_per_env = 24
    rl.algorithm.entropy_coef = 0.001
    rl.save_interval = 100
    rl.max_iterations = 2500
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

register_mjlab_task(
    task_id=DYN_JUMP_TASK_ID,
    env_cfg=dyn_jump_env_cfg(),
    play_env_cfg=dyn_jump_env_cfg(play=True),
    rl_cfg=dyn_jump_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id=RUNUP_HURDLE_TASK_ID,
    env_cfg=runup_hurdle_env_cfg(),
    play_env_cfg=runup_hurdle_env_cfg(play=True),
    rl_cfg=runup_hurdle_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id=RUNUP_STEPUP_TASK_ID,
    env_cfg=runup_stepup_env_cfg(),
    play_env_cfg=runup_stepup_env_cfg(play=True),
    rl_cfg=runup_stepup_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
