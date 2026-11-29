"""Load the robot's limits from the single repo-wide config file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

# Thigh ranges differ front and rear in Unitree's joint convention, so they are separate groups.
JOINT_GROUPS = ("hip", "thigh_front", "thigh_rear", "calf")


def _find_repo_root(start: Path) -> Path:
    for parent in (start, *start.parents):
        if (parent / ".git").exists():
            return parent
    raise RuntimeError(f"no .git found above {start}")


REPO_ROOT: Path = _find_repo_root(Path(__file__).resolve().parent)
DEFAULT_ROBOT_CONFIG: Path = REPO_ROOT / "config/robots/go2_edu.yaml"


def group_for_joint(joint_name: str) -> str | None:
    """Map a Unitree joint name such as 'RL_thigh_joint' to its config group, or None."""
    leg, _, rest = joint_name.partition("_")
    if len(leg) != 2 or leg[0] not in "FR" or leg[1] not in "LR":
        return None
    if rest.startswith("hip"):
        return "hip"
    if rest.startswith("thigh"):
        return "thigh_front" if leg[0] == "F" else "thigh_rear"
    if rest.startswith("calf"):
        return "calf"
    return None


@dataclass(frozen=True)
class JointLimits:
    torque_nm: float
    range_deg: tuple[float, float]
    velocity_rad_s: float


@dataclass(frozen=True)
class RobotConfig:
    name: str
    model_xml: str
    mass_kg: float
    joints: dict[str, JointLimits]
    sensor_mounts: dict[str, dict]


def _joint_limits(group: str, raw: dict | None) -> JointLimits:
    if not raw:
        raise ValueError(f"joint group '{group}' is missing")
    torque = float(raw["torque_nm"])
    if torque <= 0:
        raise ValueError(f"joint group '{group}': torque_nm must be positive, got {torque}")
    lo, hi = (float(v) for v in raw["range_deg"])
    if lo >= hi:
        raise ValueError(f"joint group '{group}': empty range_deg [{lo}, {hi}]")
    if raw.get("velocity_rad_s") is None:
        raise ValueError(f"joint group '{group}': velocity_rad_s is missing")
    velocity = float(raw["velocity_rad_s"])
    if velocity <= 0:
        raise ValueError(f"joint group '{group}': velocity_rad_s must be positive, got {velocity}")
    return JointLimits(torque_nm=torque, range_deg=(lo, hi), velocity_rad_s=velocity)


def load_robot_config(path: str | Path) -> RobotConfig:
    data = yaml.safe_load(Path(path).read_text())
    joints_raw = data.get("joints") or {}
    joints = {g: _joint_limits(g, joints_raw.get(g)) for g in JOINT_GROUPS}
    return RobotConfig(
        name=data["name"],
        model_xml=data["model_xml"],
        mass_kg=float(data["mass_kg"]),
        joints=joints,
        sensor_mounts=data.get("sensor_mounts") or {},
    )
