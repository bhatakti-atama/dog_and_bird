"""Stage 7 full mission launch file: dynamic running, narrow beam, run-up parkour & fall recovery.

Wraps `stage4_mission.launch.py` with Stage 7 defaults:
  - `scene_xml`: `stage7_runup_canyon.xml`
  - `mission_yaml`: `config/missions/stage7_runup_canyon.yaml`
  - `walk_policy`: `run_v1` (falls back to `walk_rough_v2` if not present)
  - `jump_policy`: `rough_v4`
  - `stepup_policy`: `stepup_v2`
  - `runup_policy`: `runup_v1`
  - `recovery_policy`: `recover_v1`
  - `mode:=real` strictly enforced by `gt_quarantine_guard` (0 `/ground_truth/*` subscribers).
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _find_latest_onnx(root: Path, pattern: str = "**/policy.onnx", fallback: str = "") -> str:
    if root.is_dir():
        cands = [p for p in sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime) if "soft" not in str(p)]
        if cands:
            return str(cands[-1])
    return fallback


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

    default_scene = str(sim_share / "scenes" / "stage7_runup_canyon.xml")
    default_mission = str(repo_root / "config" / "missions" / "stage7_runup_canyon.yaml")
    default_envelope = str(repo_root / "config" / "jump_envelope.yaml")

    default_walk_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_run_beam/run_v5/2026-12-07_17-04-45_seg0/policy.onnx"
    )
    if not Path(default_walk_onnx).is_file():
        default_walk_onnx = str(
            dogbird_data / "logs/rsl_rl/go2_run_beam/run_v4/2026-12-07_04-18-58_seg0/policy.onnx"
        )
    if not Path(default_walk_onnx).is_file():
        default_walk_onnx = str(
            dogbird_data / "logs/rsl_rl/go2_walk_rough/walk_rough_v2/2026-12-01_01-41-49_seg0/policy.onnx"
        )
    default_jump_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx"
    )
    default_stepup_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_step_up/stepup_v2/2026-12-04_18-19-40_seg0/policy.onnx"
    )
    default_runup_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_runup_hurdle/runup_clean_hurdle_v2/2026-12-09_06-44-14_seg0/policy.onnx"
    )
    if not Path(default_runup_onnx).is_file():
        default_runup_onnx = str(
            dogbird_data / "logs/rsl_rl/go2_runup_parkour/runup_v2/2026-12-06_15-25-43_seg0/policy.onnx"
        )
    if not Path(default_runup_onnx).is_file():
        default_runup_onnx = ""
    default_runup_stepup_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_runup_stepup/runup_clean_stepup_v1/2026-12-09_05-26-41_seg4/policy.onnx"
    )
    if not Path(default_runup_stepup_onnx).is_file():
        default_runup_stepup_onnx = ""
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
            DeclareLaunchArgument("record_tag", default_value="stage7_real"),
            DeclareLaunchArgument("eval_summary_path", default_value=""),
            DeclareLaunchArgument("render_trace_path", default_value=""),
            DeclareLaunchArgument("scene_xml", default_value=default_scene),
            DeclareLaunchArgument("mission_yaml", default_value=default_mission),
            DeclareLaunchArgument("envelope_yaml", default_value=default_envelope),
            DeclareLaunchArgument("max_follow_vx", default_value="1.50"),
            DeclareLaunchArgument("enable_runup", default_value="true"),
            DeclareLaunchArgument("walk_policy", default_value=default_walk_onnx),
            DeclareLaunchArgument("jump_policy", default_value=default_jump_onnx),
            DeclareLaunchArgument("stepup_policy", default_value=default_stepup_onnx),
            DeclareLaunchArgument("runup_policy", default_value=default_runup_onnx),
            DeclareLaunchArgument("runup_stepup_policy", default_value=default_runup_stepup_onnx),
            DeclareLaunchArgument("recovery_policy", default_value=default_recovery_onnx),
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
                    "enable_runup": LaunchConfiguration("enable_runup"),
                    "walk_policy": LaunchConfiguration("walk_policy"),
                    "jump_policy": LaunchConfiguration("jump_policy"),
                    "stepup_policy": LaunchConfiguration("stepup_policy"),
                    "runup_policy": LaunchConfiguration("runup_policy"),
                    "runup_stepup_policy": LaunchConfiguration("runup_stepup_policy"),
                    "recovery_policy": LaunchConfiguration("recovery_policy"),
                }.items(),
            ),
        ]
    )
