"""Stage 10 Milestone 2 Showcase Canyon launch file (Plan 12 Task 4).

Launches `stage10_m2_showcase_canyon.xml` (`4 cm` continuous <hfield> + `1 cm/px` 3-tier baked texture
+ canyon overhang arch + banked landing + finale step-up) with `sim2real_perturb:=true` default and
sim-to-real hardened jump policy (falling back to `rough_v4` if not yet present).
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _find_sim2real_jump_onnx(dogbird_data: Path) -> str:
    pinned = (
        dogbird_data
        / "logs/rsl_rl/go2_sim2real_parkour/sim2real_parkour_v2_s42/2026-12-15_16-52-59_seg0/policy.onnx"
    )
    if pinned.is_file():
        return str(pinned)
    root = dogbird_data / "logs/rsl_rl/go2_sim2real_parkour"
    if root.is_dir():
        cands = sorted(root.glob("**/policy.onnx"), key=lambda p: p.stat().st_mtime)
        cands = [p for p in cands if "preflight" not in str(p)]
        if cands:
            return str(cands[-1])
    return str(dogbird_data / "logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx")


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

    default_scene = str(sim_share / "scenes" / "stage10_m2_showcase_canyon.xml")
    default_mission = str(repo_root / "config" / "missions" / "stage10_m2_showcase.yaml")
    default_walk_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_run_beam/run_v5/2026-12-07_17-04-45_seg0/policy.onnx"
    )
    if not Path(default_walk_onnx).is_file():
        default_walk_onnx = str(
            dogbird_data / "logs/rsl_rl/go2_walk_rough/walk_rough_v2/2026-12-01_01-41-49_seg0/policy.onnx"
        )
    default_jump_onnx = _find_sim2real_jump_onnx(dogbird_data)
    default_stepup_onnx = str(
        dogbird_data
        / "logs/rsl_rl/go2_sim2real_stepup/sim2real_stepup_v1/2026-12-15_18-15-22_seg0/policy.onnx"
    )
    if not Path(default_stepup_onnx).is_file():
        default_stepup_onnx = str(
            dogbird_data / "logs/rsl_rl/go2_step_up/stepup_v2/2026-12-04_18-19-40_seg0/policy.onnx"
        )

    return LaunchDescription(
        [
            DeclareLaunchArgument("mode", default_value="real"),
            DeclareLaunchArgument("rviz", default_value="false"),
            DeclareLaunchArgument("enable_rendering", default_value="true"),
            DeclareLaunchArgument("enable_dog_depth", default_value="true"),
            DeclareLaunchArgument("record_maps", default_value="false"),
            DeclareLaunchArgument("record_tag", default_value="stage10_m2_real"),
            DeclareLaunchArgument("eval_summary_path", default_value=""),
            DeclareLaunchArgument("render_trace_path", default_value=""),
            DeclareLaunchArgument("max_follow_vx", default_value="0.75"),
            DeclareLaunchArgument("walk_policy", default_value=default_walk_onnx),
            DeclareLaunchArgument("jump_policy", default_value=default_jump_onnx),
            DeclareLaunchArgument("stepup_policy", default_value=default_stepup_onnx),
            DeclareLaunchArgument("sim2real_perturb", default_value="true"),
            DeclareLaunchArgument("actuator_delay_steps", default_value="1"),
            DeclareLaunchArgument("torque_scale", default_value="0.97"),
            DeclareLaunchArgument("friction_scale", default_value="0.90"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(bringup_share / "launch" / "stage6_rough_stepup.launch.py")),
                launch_arguments={
                    "mode": LaunchConfiguration("mode"),
                    "rviz": LaunchConfiguration("rviz"),
                    "enable_rendering": LaunchConfiguration("enable_rendering"),
                    "enable_dog_depth": LaunchConfiguration("enable_dog_depth"),
                    "record_maps": LaunchConfiguration("record_maps"),
                    "record_tag": LaunchConfiguration("record_tag"),
                    "eval_summary_path": LaunchConfiguration("eval_summary_path"),
                    "render_trace_path": LaunchConfiguration("render_trace_path"),
                    "scene_xml": default_scene,
                    "mission_yaml": default_mission,
                    "max_follow_vx": LaunchConfiguration("max_follow_vx"),
                    "walk_policy": LaunchConfiguration("walk_policy"),
                    "jump_policy": LaunchConfiguration("jump_policy"),
                    "stepup_policy": LaunchConfiguration("stepup_policy"),
                    "sim2real_perturb": LaunchConfiguration("sim2real_perturb"),
                    "actuator_delay_steps": LaunchConfiguration("actuator_delay_steps"),
                    "torque_scale": LaunchConfiguration("torque_scale"),
                    "friction_scale": LaunchConfiguration("friction_scale"),
                }.items(),
            ),
        ]
    )
