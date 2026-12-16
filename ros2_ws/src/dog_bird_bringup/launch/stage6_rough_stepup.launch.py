"""Stage 6 full mission launch file: all-rough textured canyon with Gap A refusal, Gap B drop-down jump & Finale Ledge C step-up jump.

Wraps `stage4_mission.launch.py` with Stage 6 defaults:
  - `scene_xml`: `stage6_rough_stepup_canyon.xml` (all walkable surfaces rough, textured desert canyon)
  - `mission_yaml`: `config/missions/stage6_rough_stepup.yaml` (GPS target on elevated Finale Ledge C)
  - `walk_policy`: `walk_rough_v2` (10/10 verified on all-rough plateaus)
  - `jump_policy`: `rough_v4` (drop-down rough jump ONNX policy, 596-float ABI)
  - `stepup_policy`: `stepup_v2` (standing step-up ONNX policy, identical 596-float ABI, dispatched by `PolicyRunner`)
  - `mode:=real` strictly enforced by `gt_quarantine_guard` (0 `/ground_truth/*` subscribers).
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _find_latest_stepup_onnx(dogbird_data: Path) -> str:
    pinned = dogbird_data / "logs/rsl_rl/go2_step_up/stepup_v2/2026-12-04_18-19-40_seg0/policy.onnx"
    if pinned.is_file():
        return str(pinned)
    root = dogbird_data / "logs/rsl_rl/go2_step_up"
    if root.is_dir():
        cands = [p for p in sorted(root.glob("**/policy.onnx"), key=lambda p: p.stat().st_mtime) if "soft" not in str(p)]
        if cands:
            return str(cands[-1])
    return ""


def generate_launch_description() -> LaunchDescription:
    sim_share = Path(get_package_share_directory("dog_bird_sim"))
    bringup_share = Path(get_package_share_directory("dog_bird_bringup"))

    dogbird_data = Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))
    repo_root_env = os.environ.get("DOGBIRD_REPO_ROOT")
    if repo_root_env:
        repo_root = Path(repo_root_env)
    else:
        repo_root = next(
            (p for p in Path(__file__).resolve().parents if (p / "config" / "robots" / "go2_edu.yaml").is_file()),
            Path(__file__).resolve().parents[5],
        )

    default_scene = str(sim_share / "scenes" / "stage6_rough_stepup_canyon.xml")
    default_mission = str(repo_root / "config" / "missions" / "stage6_rough_stepup.yaml")
    default_envelope = str(repo_root / "config" / "jump_envelope.yaml")
    default_walk_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_walk_rough/walk_rough_v2/2026-12-01_01-41-49_seg0/policy.onnx"
    )
    default_jump_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx"
    )
    default_stepup_onnx = _find_latest_stepup_onnx(dogbird_data)
    default_runup_onnx = ""
    default_recovery_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_fall_recovery/recover_v2/2026-12-05_13-00-51_seg0/policy.onnx"
    )
    if not Path(default_recovery_onnx).is_file():
        default_recovery_onnx = ""

    return LaunchDescription(
        [
            DeclareLaunchArgument("mode", default_value="real"),
            DeclareLaunchArgument("rviz", default_value="false"),
            DeclareLaunchArgument("enable_rendering", default_value="true"),
            DeclareLaunchArgument("enable_dog_depth", default_value="true"),
            DeclareLaunchArgument("record_maps", default_value="false"),
            DeclareLaunchArgument("record_tag", default_value="stage6_real"),
            DeclareLaunchArgument("eval_summary_path", default_value=""),
            DeclareLaunchArgument("render_trace_path", default_value=""),
            DeclareLaunchArgument("scene_xml", default_value=default_scene),
            DeclareLaunchArgument("mission_yaml", default_value=default_mission),
            DeclareLaunchArgument("envelope_yaml", default_value=default_envelope),
            DeclareLaunchArgument("max_follow_vx", default_value="0.55"),
            DeclareLaunchArgument("walk_policy", default_value=default_walk_onnx),
            DeclareLaunchArgument("jump_policy", default_value=default_jump_onnx),
            DeclareLaunchArgument("stepup_policy", default_value=default_stepup_onnx),
            DeclareLaunchArgument("runup_policy", default_value=default_runup_onnx),
            DeclareLaunchArgument("recovery_policy", default_value=default_recovery_onnx),
            DeclareLaunchArgument("sim2real_perturb", default_value="false"),
            DeclareLaunchArgument("actuator_delay_steps", default_value="1"),
            DeclareLaunchArgument("torque_scale", default_value="1.0"),
            DeclareLaunchArgument("friction_scale", default_value="1.0"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(bringup_share / "launch" / "stage4_mission.launch.py")),
                launch_arguments={
                    "mode": LaunchConfiguration("mode"),
                    "rviz": LaunchConfiguration("rviz"),
                    "enable_rendering": LaunchConfiguration("enable_rendering"),
                    "enable_dog_depth": LaunchConfiguration("enable_dog_depth"),
                    "record_maps": LaunchConfiguration("record_maps"),
                    "record_tag": LaunchConfiguration("record_tag"),
                    "eval_summary_path": LaunchConfiguration("eval_summary_path"),
                    "render_trace_path": LaunchConfiguration("render_trace_path"),
                    "scene_xml": LaunchConfiguration("scene_xml"),
                    "mission_yaml": LaunchConfiguration("mission_yaml"),
                    "envelope_yaml": LaunchConfiguration("envelope_yaml"),
                    "max_follow_vx": LaunchConfiguration("max_follow_vx"),
                    "walk_policy": LaunchConfiguration("walk_policy"),
                    "jump_policy": LaunchConfiguration("jump_policy"),
                    "stepup_policy": LaunchConfiguration("stepup_policy"),
                    "runup_policy": LaunchConfiguration("runup_policy"),
                    "recovery_policy": LaunchConfiguration("recovery_policy"),
                    "sim2real_perturb": LaunchConfiguration("sim2real_perturb"),
                    "actuator_delay_steps": LaunchConfiguration("actuator_delay_steps"),
                    "torque_scale": LaunchConfiguration("torque_scale"),
                    "friction_scale": LaunchConfiguration("friction_scale"),
                }.items(),
            ),
        ]
    )
