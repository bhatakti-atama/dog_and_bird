"""Stage 9 multi-biome continuous 4 cm <hfield> mission launch file (Plan 11 Task 3).

Supports `biome:=desert|alpine|urban`, `mode:=real`, and `enable_dog_depth:=true|false` (Go2 EDU / Go2 X).
Wraps `stage6_rough_stepup.launch.py` (`walk_rough_v2` + `rough_v4` + `stepup_v2` + `recover_v2`,
`gt_quarantine_guard` strictly enforcing 0 `/ground_truth/*` subscribers).
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

_BIOME_STEMS = {
    "desert": "stage9_desert_hfield",
    "desert_canyon": "stage9_desert_hfield",
    "alpine": "stage9_alpine_scree",
    "alpine_scree": "stage9_alpine_scree",
    "urban": "stage9_urban_rubble",
    "urban_rubble": "stage9_urban_rubble",
}


def _launch_setup(context, *args, **kwargs):
    biome_raw = LaunchConfiguration("biome").perform(context).strip().lower()
    if biome_raw not in _BIOME_STEMS:
        raise ValueError(f"Unknown biome '{biome_raw}'; expected one of desert, alpine, urban")
    stem = _BIOME_STEMS[biome_raw]

    sim_share = Path(get_package_share_directory("dog_bird_sim"))
    bringup_share = Path(get_package_share_directory("dog_bird_bringup"))
    repo_root_env = os.environ.get("DOGBIRD_REPO_ROOT")
    if repo_root_env:
        repo_root = Path(repo_root_env)
    else:
        repo_root = next(
            (p for p in Path(__file__).resolve().parents if (p / "config" / "robots" / "go2_edu.yaml").is_file()),
            Path(__file__).resolve().parents[5],
        )

    scene_xml = str(sim_share / "scenes" / f"{stem}.xml")
    mission_yaml = str(repo_root / "config" / "missions" / f"{stem}.yaml")

    return [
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
                "scene_xml": scene_xml,
                "mission_yaml": mission_yaml,
                "max_follow_vx": LaunchConfiguration("max_follow_vx"),
            }.items(),
        )
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument("biome", default_value="desert"),
            DeclareLaunchArgument("mode", default_value="real"),
            DeclareLaunchArgument("rviz", default_value="false"),
            DeclareLaunchArgument("enable_rendering", default_value="true"),
            DeclareLaunchArgument("enable_dog_depth", default_value="true"),
            DeclareLaunchArgument("record_maps", default_value="false"),
            DeclareLaunchArgument("record_tag", default_value="stage9_real"),
            DeclareLaunchArgument("eval_summary_path", default_value=""),
            DeclareLaunchArgument("render_trace_path", default_value=""),
            DeclareLaunchArgument("max_follow_vx", default_value="0.80"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
