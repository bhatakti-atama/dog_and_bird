"""The Go2 as training simulates it: Unitree's model with motor limits read from the robot config.

Unitree's `get_go2_robot_cfg()` uses position actuators with a constant torque limit at any
joint speed. Here every actuator becomes an mjlab DC motor with a realistic flat-top FOC/PMSM
torque-speed envelope (spec 10-constraints-and-go2.md, actuator realism): full `effort_limit`
(config `torque_nm`) held flat up to 50% of `velocity_limit` (`saturation_effort = 2 * torque_nm`),
then rolling off linearly to zero at `velocity_limit`. Stiffness, damping and armature stay
Unitree's; `soft_joint_pos_limit_factor` is raised to 0.98 so full knee extension during jump
takeoff is not penalized at -53 deg while still guarding the hard URDF stops.
"""

from __future__ import annotations

from mjlab.actuator.dc_actuator import DcMotorActuatorCfg
from mjlab.entity import EntityCfg

from dogbird_training.robot_config import (
    DEFAULT_ROBOT_CONFIG,
    JOINT_GROUPS,
    RobotConfig,
    load_robot_config,
)

# Unitree's go2_constants.py gains, per joint group.
_GAINS = {
    "hip": dict(stiffness=20.0, damping=1.0, armature=0.01),
    "thigh_front": dict(stiffness=20.0, damping=1.0, armature=0.01),
    "thigh_rear": dict(stiffness=20.0, damping=1.0, armature=0.01),
    "calf": dict(stiffness=40.0, damping=2.0, armature=0.02),
}
_JOINT_EXPR = {
    "hip": (r"^[FR][LR]_hip_joint$",),
    "thigh_front": (r"^F[LR]_thigh_joint$",),
    "thigh_rear": (r"^R[LR]_thigh_joint$",),
    "calf": (r"^[FR][LR]_calf_joint$",),
}


def go2_entity_cfg(config: RobotConfig | None = None) -> EntityCfg:
    """Unitree's Go2 entity with one DC-motor actuator group per config joint group."""
    from src.assets.robots.unitree_go2.go2_constants import get_go2_robot_cfg

    config = config or load_robot_config(DEFAULT_ROBOT_CONFIG)
    cfg = get_go2_robot_cfg()
    actuators = []
    for group in JOINT_GROUPS:
        lim = config.joints[group]
        actuators.append(
            DcMotorActuatorCfg(
                target_names_expr=_JOINT_EXPR[group],
                effort_limit=lim.torque_nm,
                saturation_effort=2.0 * lim.torque_nm,
                velocity_limit=lim.velocity_rad_s,
                **_GAINS[group],
            )
        )
    cfg.articulation.actuators = tuple(actuators)
    cfg.articulation.soft_joint_pos_limit_factor = 0.98
    return cfg
