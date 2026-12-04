"""The stand-jump tasks: a vertical jump and a broad jump on flat ground, then the gap.

Plan 2 Revision 1 trains in stages, each warm-starting the next; all three share the
observation, action and network:
- DogBird-GO2-JumpVertical: flat ground; jump as high as possible, land back at the start.
- DogBird-GO2-JumpDistance: flat ground; land past a virtual far edge (curriculum 0.0-1.5 m).
- DogBird-GO2-StandJump: a standing jump across a gap onto a flat, lower platform.

Plan 2's task. A perfect height map (ray casts against the true terrain), real motor limits
(dogbird_training.robot), a hold-then-go jump command with a landing target, and the spec's
failure rule (any trunk or knee contact) as a termination. Built on Unitree's Go2 rough task
for its proprioceptive observations, actions, domain randomisation and sensors.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import rewards as envs_rewards
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlPpoAlgorithmCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from src.tasks.velocity import mdp as unitree_mdp
from src.tasks.velocity.config.go2.env_cfgs import unitree_go2_rough_env_cfg
from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_ppo_runner_cfg
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from dogbird_training.jump_rules import FAILURE_GEOM_PATTERN
from dogbird_training.robot import go2_entity_cfg
from dogbird_training.tasks import jump_mdp
from dogbird_training.terrains import FlatJumpTerrainCfg, GapDropTerrainCfg, StepUpLedgeTerrainCfg

TASK_ID = "DogBird-GO2-StandJump"
FULL_GRID_TASK_ID = "DogBird-GO2-StandJump-FullGrid"
ROUGH_TASK_ID = "DogBird-GO2-StandJump-Rough"
ROUGH_SOFT_TASK_ID = "DogBird-GO2-StandJump-Rough-Soft"
UNIFIED_TASK_ID = "DogBird-GO2-StandJump-Unified"
UNIFIED_SOFT_TASK_ID = "DogBird-GO2-StandJump-Unified-Soft"
STEPUP_TASK_ID = "DogBird-GO2-StepUp"
STEPUP_SOFT_TASK_ID = "DogBird-GO2-StepUp-Soft"
SOFT_TASK_ID = "DogBird-GO2-StandJump-Soft"
VERTICAL_TASK_ID = "DogBird-GO2-JumpVertical"
DISTANCE_TASK_ID = "DogBird-GO2-JumpDistance"
DISTANCE_ROWS = 16
"""Virtual gap 0.0-1.5 m in 0.1 m steps."""
NUM_ENVS = 4096
EPISODE_LENGTH_S = 6.0
SCAN_CENTER_AHEAD_M = 0.7
"""The height grid is centred this far ahead of base_link: it covers 0.5 m behind the base to
1.9 m ahead, so from the spawn pose it sees the near edge, a 1.0 m gap, and the landing."""
TERRAIN_COLUMNS = 10
"""mjlab's curriculum mode makes one column per sub-terrain *type*, so the gap terrain is
registered this many times. Each copy draws its own random drops."""


def stand_jump_entity_cfg(scan_z_offset: float = 0.0):
    """The DC-motor Go2 with a `scan_center` site on the base for the height grid."""
    cfg = go2_entity_cfg()
    base_spec_fn = cfg.spec_fn

    def spec_fn():
        spec = base_spec_fn()
        spec.body("base_link").add_site(name="scan_center", pos=[SCAN_CENTER_AHEAD_M, 0.0, scan_z_offset])
        return spec

    cfg.spec_fn = spec_fn
    return cfg


def stand_jump_terrain(**overrides) -> GapDropTerrainCfg:
    params = dict(
        gap_width_range=(0.10, 1.00),
        drop_range=(0.05, 0.40),
        roughness_range=(0.0, 0.0),
        drop_mode="random",
        random_drop_max_by_difficulty=(0.10, 0.40),
    )
    params.update(overrides)
    return replace(GapDropTerrainCfg(), **params)


def _terrain_generator(stage: str) -> TerrainGeneratorCfg:
    if stage == "gap":
        rows, cols = 10, TERRAIN_COLUMNS
        subs = {f"gap_drop_{i}": stand_jump_terrain() for i in range(cols)}
    elif stage == "distance":
        # Flat ground has no per-column randomness; 1 column keeps geom count at 16 (not 160),
        # avoiding a ~5.9 GB Warp epa_pr OOM at 4096 envs.
        rows, cols = DISTANCE_ROWS, 1
        subs = {"flat_0": FlatJumpTerrainCfg(virtual_gap_range=(0.0, 1.5))}
    elif stage == "vertical":
        rows, cols = 1, 1
        subs = {"flat_0": FlatJumpTerrainCfg(virtual_gap_range=(0.0, 0.0))}
    else:
        raise ValueError(f"unknown stage {stage!r}")
    return TerrainGeneratorCfg(
        size=(8.0, 4.0), num_rows=rows, num_cols=cols, border_width=2.0,
        curriculum=True, sub_terrains=subs,
    )


def stand_jump_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _jump_env_cfg("gap", play, strict_contact=True)


def stand_jump_full_grid_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Full gap x drop grid (no drop cap on short gaps) to cover Plan 2's OOD short-gap/deep-drop cells."""
    cfg = _jump_env_cfg("gap", play, strict_contact=True)
    assert cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
    cfg.scene.terrain.terrain_generator.sub_terrains = {
        f"gap_drop_{i}": stand_jump_terrain(random_drop_max_by_difficulty=None)
        for i in range(TERRAIN_COLUMNS)
    }
    return cfg


def _configure_rough_env(cfg: ManagerBasedRlEnvCfg, play: bool) -> ManagerBasedRlEnvCfg:
    """Apply Plan 5 rough-landing terrain (full gap x drop, 0-8 cm rubble, far lips) + calibrated map synthesis."""
    assert cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
    rough_cols = 4
    cfg.scene.num_envs = 2048
    cfg.scene.terrain.terrain_generator.num_rows = 8
    cfg.scene.terrain.terrain_generator.num_cols = rough_cols
    # Disable demoting curriculum when warm-starting from gap_v4: uniformly cover 0.10..0.70 m gaps
    # across all 4 roughness/lip columns simultaneously so wide-gap skills are never forgotten.
    cfg.scene.terrain.terrain_generator.curriculum = False
    cfg.curriculum = {}
    # Columns span flat (preserves 95-100% flat & Stage 2 real-map accuracy) through 5 cm rubble + far lips
    # (10 cm peak-to-peak; 8 cm = 16 cm peak-to-peak exceeds Go2's ~14 cm knee clearance under strict 0-N).
    col_specs = (
        ((0.0, 0.0), 0.0),
        ((0.02, 0.03), 0.0),
        ((0.04, 0.05), 0.05),
        ((0.04, 0.05), 0.07),
    )
    cfg.scene.terrain.terrain_generator.sub_terrains = {
        f"gap_drop_{i}": stand_jump_terrain(
            gap_width_range=(0.10, 0.70),
            random_drop_max_by_difficulty=None,
            roughness_range=r_range,
            far_lip_height=lip_h,
            clamp_far_lip_to_drop=True,
            clamp_roughness_to_drop=True,
            rubble_patch_size=(1.8, 1.8),
        )
        for i, (r_range, lip_h) in enumerate(col_specs)
    }
    cfg.sim.njmax = 300
    cfg.sim.nconmax = 24
    # Stronger pre-go stillness prevents moved_before_go creep on noisy real maps.
    cfg.rewards["hold_still"].weight = -4.0
    # Encourage planting all 4 feet firmly on uneven rubble after landing (prevents 3-leg timeouts).
    cfg.rewards["feet_planted"] = RewardTermCfg(
        func=jump_mdp.feet_planted, weight=3.0, params={"command_name": "jump"}
    )
    # Actor receives calibrated fused-map synthesis (noise, cliff smear, dropout holes, uncertainty);
    # critic keeps privileged clean height_scan + zero uncertainty (same 596 / 605 dims as gap_v4).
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


def stand_jump_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Plan 5 strict 0-N rough-landing task with calibrated fused-map synthesis."""
    return _configure_rough_env(_jump_env_cfg("gap", play, strict_contact=True), play=play)


def stand_jump_rough_soft_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Plan 5 soft-contact curriculum phase for rough landings (jump_success stays strict 0-N)."""
    return _configure_rough_env(_jump_env_cfg("gap", play, strict_contact=play), play=play)


def _configure_unified_env(cfg: ManagerBasedRlEnvCfg, play: bool) -> ManagerBasedRlEnvCfg:
    """Plan 8 unified task: 50% rough drop-down gaps + 50% rough step-up ledges, all with rough takeoffs."""
    cfg.scene.num_envs = 1024
    cfg.scene.terrain.terrain_generator.num_rows = 4
    cfg.scene.terrain.terrain_generator.num_cols = 8
    cfg.scene.terrain.terrain_generator.curriculum = False
    cfg.curriculum = {}
    cfg.scene.terrain.max_init_terrain_level = None

    sub_terrains: dict[str, Any] = {}
    drop_specs = (
        ((0.00, 0.00), 0.00, (0.00, 0.015), (0.10, 0.55)),
        ((0.01, 0.02), 0.00, (0.01, 0.02), (0.10, 0.55)),
        ((0.015, 0.025), 0.00, (0.01, 0.02), (0.10, 0.55)),
        ((0.02, 0.035), 0.00, (0.01, 0.02), (0.10, 0.50)),
    )
    for i, (r_range, lip_h, tr_range, w_range) in enumerate(drop_specs):
        sub_terrains[f"gap_drop_{i}"] = stand_jump_terrain(
            gap_width_range=w_range,
            random_drop_max_by_difficulty=None,
            roughness_range=r_range,
            takeoff_roughness_range=tr_range,
            far_lip_height=lip_h,
            clamp_far_lip_to_drop=True,
            clamp_roughness_to_drop=True,
            rubble_patch_size=(1.4, 1.4),
            takeoff_rubble_patch_size=(1.2, 1.4),
        )

    stepup_specs = (
        ((0.00, 0.00), (0.14, 0.20), (0.00, 0.00), (0.00, 0.015)),
        ((0.00, 0.00), (0.15, 0.22), (0.01, 0.02), (0.01, 0.02)),
        ((0.00, 0.00), (0.16, 0.23), (0.01, 0.02), (0.01, 0.02)),
        ((0.00, 0.00), (0.15, 0.22), (0.015, 0.025), (0.01, 0.02)),
    )
    for i, (w_range, rise_range, r_range, tr_range) in enumerate(stepup_specs):
        sub_terrains[f"step_up_{i}"] = StepUpLedgeTerrainCfg(
            gap_width_range=w_range,
            rise_range=rise_range,
            rise_mode="difficulty",
            roughness_range=r_range,
            takeoff_roughness_range=tr_range,
            rubble_patch_size=(1.4, 1.4),
            takeoff_rubble_patch_size=(1.2, 1.4),
        )

    cfg.scene.terrain.terrain_generator.sub_terrains = sub_terrains
    cfg.sim.njmax = 300
    cfg.sim.nconmax = 24
    cfg.sim.mujoco.ccd_iterations = 50
    # Keep scan_center at z=0.0 in base_link (exact match to rough_v4, sim2sim.py, and C++ PolicyRunner;
    # non-zero z in base_link swings X by z*sin(pitch) during takeoff and breaks <2 cm CPU-Warp parity).
    cfg.events["reset_base"].params["pose_range"]["x"] = (0.05, 0.22)
    cfg.rewards["hold_still"].weight = -4.0
    cfg.rewards["settle"].weight = 10.0
    cfg.rewards["stand_pose"].weight = 4.0
    cfg.rewards["feet_planted"] = RewardTermCfg(
        func=jump_mdp.feet_planted, weight=8.0, params={"command_name": "jump"}
    )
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


def stand_jump_unified_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Plan 8 strict 0-N unified drop-down + step-up jump task (596-float ONNX ABI)."""
    return _configure_unified_env(_jump_env_cfg("gap", play, strict_contact=True), play=play)


def stand_jump_unified_soft_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Plan 8 soft-contact warm-up phase for unified drop-down + step-up jumps (eval stays strict 0-N)."""
    return _configure_unified_env(_jump_env_cfg("gap", play, strict_contact=play), play=play)


def _configure_stepup_env(cfg: ManagerBasedRlEnvCfg, play: bool) -> ManagerBasedRlEnvCfg:
    """Plan 8 dedicated standing step-up ledge task (exact 596-float ONNX ABI, 100% step-up terrains)."""
    cfg.scene.num_envs = 1024
    cfg.scene.terrain.terrain_generator.num_rows = 4
    cfg.scene.terrain.terrain_generator.num_cols = 8
    cfg.scene.terrain.terrain_generator.curriculum = False
    cfg.curriculum = {}
    cfg.scene.terrain.max_init_terrain_level = None

    stepup_specs = (
        ((0.00, 0.00), (0.14, 0.20), (0.00, 0.00), (0.00, 0.015)),
        ((0.00, 0.00), (0.14, 0.20), (0.01, 0.02), (0.01, 0.02)),
        ((0.00, 0.00), (0.15, 0.22), (0.00, 0.015), (0.01, 0.02)),
        ((0.00, 0.00), (0.15, 0.22), (0.01, 0.02), (0.01, 0.02)),
        ((0.00, 0.00), (0.18, 0.22), (0.01, 0.02), (0.01, 0.02)),
        ((0.00, 0.00), (0.16, 0.24), (0.01, 0.02), (0.01, 0.02)),
        ((0.00, 0.00), (0.15, 0.22), (0.015, 0.025), (0.01, 0.02)),
        ((0.00, 0.00), (0.15, 0.20), (0.015, 0.025), (0.01, 0.02)),
    )
    sub_terrains: dict[str, Any] = {}
    for i, (w_range, rise_range, r_range, tr_range) in enumerate(stepup_specs):
        sub_terrains[f"step_up_{i}"] = StepUpLedgeTerrainCfg(
            gap_width_range=w_range,
            rise_range=rise_range,
            rise_mode="difficulty",
            roughness_range=r_range,
            takeoff_roughness_range=tr_range,
            rubble_patch_size=(1.4, 1.4),
            takeoff_rubble_patch_size=(1.2, 1.4),
        )
    cfg.scene.terrain.terrain_generator.sub_terrains = sub_terrains
    cfg.sim.njmax = 300
    cfg.sim.nconmax = 24
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.events["reset_base"].params["pose_range"]["x"] = (0.06, 0.20)
    cfg.rewards["hold_still"].weight = -4.0
    cfg.rewards["settle"].weight = 10.0
    cfg.rewards["stand_pose"].weight = 4.0
    cfg.rewards["feet_planted"] = RewardTermCfg(
        func=jump_mdp.feet_planted, weight=8.0, params={"command_name": "jump"}
    )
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


def stepup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Plan 8 strict 0-N dedicated step-up ledge jump task (596-float ONNX ABI)."""
    return _configure_stepup_env(_jump_env_cfg("gap", play, strict_contact=True), play=play)


def stepup_soft_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Plan 8 soft-contact warm-up for dedicated step-up ledge jump task."""
    return _configure_stepup_env(_jump_env_cfg("gap", play, strict_contact=play), play=play)


def stand_jump_soft_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Phase-1 gap training: penalizes trunk/knee contact instead of instant death; jump_success stays strict 0-N."""
    return _jump_env_cfg("gap", play, strict_contact=play)


def jump_distance_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _jump_env_cfg("distance", play, strict_contact=True)


def jump_vertical_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _jump_env_cfg("vertical", play, strict_contact=True)


def _jump_env_cfg(stage: str, play: bool, strict_contact: bool = True) -> ManagerBasedRlEnvCfg:
    cfg = unitree_go2_rough_env_cfg(play=False)
    cfg.scene.num_envs = NUM_ENVS
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.scene.entities = {"robot": stand_jump_entity_cfg()}
    # Plan 2 terrains use 1-3 boxes per sub-terrain; Unitree's flat-task buffer sizes fit
    # 4096 envs on the RTX 3080 (~5.9 GB) with wide constraint headroom (nefc <= ~12/300).
    # Plan 5's 20 cm rough-cell landings must re-check njmax and num_envs.
    cfg.sim.nconmax = 24
    cfg.sim.njmax = 300
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.contact_sensor_maxmatch = 64

    # --- terrain ---
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_generator = _terrain_generator(stage)
    cfg.scene.terrain.max_init_terrain_level = 5 if (stage == "gap" and strict_contact) else 0

    # --- sensors: keep the feet contacts; replace Unitree's scans and non-foot contacts ---
    sensors = {s.name: s for s in cfg.scene.sensors or ()}
    jump_scan = RayCastSensorCfg(
        name="jump_scan",
        frame=ObjRef(type="site", name="scan_center", entity="robot"),
        ray_alignment="yaw",
        pattern=GridPatternCfg(size=(2.4, 1.0), resolution=0.1),
        max_distance=5.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),  # terrain only; the Go2's geoms are groups 2 and 3
    )
    failure_contact = ContactSensorCfg(
        name="failure_contact",
        primary=ContactMatch(mode="geom", pattern=FAILURE_GEOM_PATTERN, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=cfg.decimation,
    )
    cfg.scene.sensors = (sensors["feet_ground_contact"], jump_scan, failure_contact)

    # --- actions: 0.5 rad per unit (Unitree walks at 0.25). A jump needs ~0.8 rad of knee
    # extension; at 0.25 that is an action of ~3, which exploration noise (std 1) almost
    # never reaches. Torque and velocity limits still bound what the motors can do. ---
    cfg.actions["joint_pos"].scale = 0.5

    # --- command ---
    cfg.commands = {
        "jump": jump_mdp.JumpCommandCfg(
            target_mode="spawn" if stage == "vertical" else "far_edge",
            require_flight=stage != "gap",  # on flat ground, walking past the line must not count
            min_flight_rise=0.05 if stage != "gap" else 0.0,  # and a 3 mm hop is not a jump
            track_failure_contact=not strict_contact,
        )
    }

    # --- observations ---
    unitree_actor = cfg.observations["actor"].terms
    unitree_critic = cfg.observations["critic"].terms
    height_grid = ObservationTermCfg(
        func=envs_mdp.height_scan,
        params={"sensor_name": "jump_scan"},
        scale=1 / jump_scan.max_distance,
    )
    uncertainty = ObservationTermCfg(func=jump_mdp.height_uncertainty, params={"sensor_name": "jump_scan"})
    jump_command = ObservationTermCfg(func=envs_mdp.generated_commands, params={"command_name": "jump"})
    actor = {
        "base_ang_vel": deepcopy(unitree_actor["base_ang_vel"]),
        "projected_gravity": deepcopy(unitree_actor["projected_gravity"]),
        "jump_command": jump_command,
        "joint_pos": deepcopy(unitree_actor["joint_pos"]),
        "joint_vel": deepcopy(unitree_actor["joint_vel"]),
        "actions": deepcopy(unitree_actor["actions"]),
        "height_grid": height_grid,
        "height_uncertainty": uncertainty,
    }
    critic = {
        "base_ang_vel": deepcopy(unitree_critic["base_ang_vel"]),
        "projected_gravity": deepcopy(unitree_critic["projected_gravity"]),
        "jump_command": deepcopy(jump_command),
        "joint_pos": deepcopy(unitree_critic["joint_pos"]),
        "joint_vel": deepcopy(unitree_critic["joint_vel"]),
        "actions": deepcopy(unitree_critic["actions"]),
        "height_grid": deepcopy(height_grid),
        "height_uncertainty": deepcopy(uncertainty),
        "base_lin_vel": deepcopy(unitree_critic["base_lin_vel"]),
        "foot_contact": deepcopy(unitree_critic["foot_contact"]),
        "gap_geometry": ObservationTermCfg(func=jump_mdp.gap_geometry, params={"command_name": "jump"}),
    }
    cfg.observations = {
        "actor": ObservationGroupCfg(terms=actor, concatenate_terms=True, enable_corruption=not play),
        "critic": ObservationGroupCfg(terms=critic, concatenate_terms=True, enable_corruption=False),
    }

    # --- events: spawn ~0.30 m (+/- 8 cm) before the near edge (origin is 0.50 m back), no pushes ---
    cfg.events.pop("push_robot", None)
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (0.12, 0.28), "y": (-0.10, 0.10), "z": (0.0, 0.0), "yaw": (-0.10, 0.10),
    }

    # --- rewards: starting weights; every change is recorded in training/README.md ---
    unitree_rewards = cfg.rewards
    jump = {"command_name": "jump"}
    cfg.rewards = {
        "alive": RewardTermCfg(func=envs_rewards.is_alive, weight=0.5),  # modest so hopping doesn't dominate settling
        "hold_still": RewardTermCfg(func=jump_mdp.hold_still, weight=-1.0, params=jump),
        "settle": RewardTermCfg(func=jump_mdp.settle, weight=6.0, params=jump),  # multi-scale, bounded, positive
        "stand_pose": RewardTermCfg(func=jump_mdp.stand_pose, weight=2.0, params=jump),
        "post_land_target": RewardTermCfg(func=jump_mdp.post_land_target, weight=6.0, params=jump),
        "landed": RewardTermCfg(func=jump_mdp.landed_bonus, weight=1500.0, params=jump),  # one-off: mjlab scales by dt (0.02), so +30
        "at_target": RewardTermCfg(func=jump_mdp.at_target, weight=4.0, params=jump),
        "success_bonus": RewardTermCfg(func=jump_mdp.success_bonus, weight=2000.0, params=jump),  # +40 one-off on 2 s stand
        "upright": deepcopy(unitree_rewards["body_orientation_l2"]),
        "body_ang_vel": deepcopy(unitree_rewards["body_ang_vel"]),
        "is_terminated": RewardTermCfg(func=unitree_mdp.is_terminated, weight=-200.0),
        "action_rate_l2": deepcopy(unitree_rewards["action_rate_l2"]),
        "joint_acc_l2": deepcopy(unitree_rewards["joint_acc_l2"]),
        "joint_pos_limits": deepcopy(unitree_rewards["joint_pos_limits"]),
        "torque_l2": RewardTermCfg(func=envs_rewards.joint_torques_l2, weight=-1.0e-5),
    }
    cfg.rewards["upright"].weight = -2.0
    cfg.rewards["body_ang_vel"].weight = -0.10
    cfg.rewards["action_rate_l2"].weight = -0.05
    cfg.rewards["joint_pos_limits"].weight = -2.0
    if stage == "vertical":
        cfg.rewards["air_height"] = RewardTermCfg(func=jump_mdp.air_height, weight=50.0, params=jump)
        # One-off, scaled by jump height: 0.20 m -> +10 (plus +40 success_bonus once settled).
        del cfg.rewards["landed"]
        cfg.rewards["landed_height"] = RewardTermCfg(func=jump_mdp.landed_height, weight=2500.0, params=jump)
    else:
        # High-water-mark progress (m/step * dt=0.02): +25/m grounded, +50/m airborne.
        # Un-farmable by oscillating on the takeoff platform (gap_v1 exploited positive-only velocity).
        cfg.rewards["best_progress"] = RewardTermCfg(func=jump_mdp.best_progress, weight=1250.0, params=jump)
        cfg.rewards["air_progress"] = RewardTermCfg(func=jump_mdp.air_progress, weight=1250.0, params=jump)

    # --- terminations ---
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=unitree_mdp.time_out, time_out=True),
        "moved_before_go": TerminationTermCfg(
            func=jump_mdp.moved_before_go, params={"command_name": "jump"}
        ),
        "fell_over": TerminationTermCfg(
            func=unitree_mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}
        ),
        "out_of_bounds": TerminationTermCfg(func=jump_mdp.out_of_bounds, params={"command_name": "jump"}),
        "in_pit": TerminationTermCfg(func=jump_mdp.in_pit, params={"command_name": "jump"}),
    }
    if strict_contact:
        cfg.terminations["failure_contact"] = TerminationTermCfg(
            func=jump_mdp.failure_contact, params={"sensor_name": "failure_contact"}
        )
    else:
        cfg.rewards["failure_contact_pen"] = RewardTermCfg(
            func=jump_mdp.failure_contact_penalty,
            weight=-50.0,
            params={"sensor_name": "failure_contact"},
        )

    # --- curriculum: one gap level up per success, down per failure (none for vertical) ---
    cfg.curriculum = {}
    if stage != "vertical":
        cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
            func=jump_mdp.terrain_levels_jump, params={"command_name": "jump"}
        )

    if play:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.curriculum = {}

    return cfg


@dataclass
class StandJumpPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO config extended with RSL-RL's left-right mirror symmetry configuration."""

    symmetry_cfg: dict[str, Any] | None = None


def stand_jump_rl_cfg(experiment_name: str = "go2_stand_jump"):
    rl = unitree_go2_ppo_runner_cfg()
    rl.experiment_name = experiment_name
    rl.save_interval = 50
    rl.clip_actions = 6.0
    alg_fields = {
        name: getattr(rl.algorithm, name)
        for name in RslRlPpoAlgorithmCfg.__dataclass_fields__
    }
    alg_fields["entropy_coef"] = 0.001
    rl.algorithm = StandJumpPpoAlgorithmCfg(
        **alg_fields,
        symmetry_cfg={
            "use_data_augmentation": True,
            "use_mirror_loss": True,
            "mirror_loss_coeff": 1.0,
            "data_augmentation_func": "dogbird_training.tasks.symmetry:stand_jump_symmetry",
        },
    )
    return rl


for _task_id, _make, _exp in (
    (TASK_ID, stand_jump_env_cfg, "go2_stand_jump"),
    (FULL_GRID_TASK_ID, stand_jump_full_grid_env_cfg, "go2_stand_jump"),
    (ROUGH_TASK_ID, stand_jump_rough_env_cfg, "go2_stand_jump_rough"),
    (ROUGH_SOFT_TASK_ID, stand_jump_rough_soft_env_cfg, "go2_stand_jump_rough"),
    (UNIFIED_TASK_ID, stand_jump_unified_env_cfg, "go2_stand_jump_unified"),
    (UNIFIED_SOFT_TASK_ID, stand_jump_unified_soft_env_cfg, "go2_stand_jump_unified"),
    (STEPUP_TASK_ID, stepup_env_cfg, "go2_step_up"),
    (STEPUP_SOFT_TASK_ID, stepup_soft_env_cfg, "go2_step_up"),
    (SOFT_TASK_ID, stand_jump_soft_env_cfg, "go2_stand_jump"),
    (DISTANCE_TASK_ID, jump_distance_env_cfg, "go2_jump_distance"),
    (VERTICAL_TASK_ID, jump_vertical_env_cfg, "go2_jump_vertical"),
):
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=_make(),
        play_env_cfg=_make(play=True),
        rl_cfg=stand_jump_rl_cfg(_exp),
        runner_cls=VelocityOnPolicyRunner,
    )
