"""Stage 3 bringup launch file: rough-landing jump in full `mode:=real`.

Reuses `stage2_real.launch.py` with `stage3_rough_gap_050.xml` (0.50 m gap, 0.25 m drop,
0.04 m uneven 20 cm rubble landing), Plan 5's `rough_v4` jump policy, and `walk_v1` approach
walker (override `walk_policy:=` to use `walk_rough_v2` on rough approach terrain).
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description() -> LaunchDescription:
    sim_share = Path(get_package_share_directory("dog_bird_sim"))
    bringup_share = Path(get_package_share_directory("dog_bird_bringup"))
    dogbird_data = Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))

    default_scene = str(sim_share / "scenes" / "stage3_rough_gap_050.xml")
    default_jump_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx"
    )
    # walk_v1 holds a clean 0.31 m standing height matching rough_v4's trained take-off pose
    # (walk_rough_v2 stands crouched at 0.27 m; override via walk_policy:= for rough approach).
    default_walk_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_walk/walk_v1/2026-11-30_00-51-48_seg0/policy.onnx"
    )

    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="real"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("enable_rendering", default_value="true"),
        DeclareLaunchArgument("enable_dog_depth", default_value="true"),
        DeclareLaunchArgument("record_maps", default_value="true"),
        DeclareLaunchArgument("record_tag", default_value="stage3_edu"),
        DeclareLaunchArgument("map_output_dir", default_value=str(dogbird_data / "real_maps")),
        DeclareLaunchArgument("eval_summary_path", default_value=""),
        DeclareLaunchArgument("scene_xml", default_value=default_scene),
        DeclareLaunchArgument("walk_policy", default_value=default_walk_onnx),
        DeclareLaunchArgument("jump_policy", default_value=default_jump_onnx),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(bringup_share / "launch" / "stage2_real.launch.py")),
            launch_arguments={
                "mode": LaunchConfiguration("mode"),
                "rviz": LaunchConfiguration("rviz"),
                "enable_rendering": LaunchConfiguration("enable_rendering"),
                "enable_dog_depth": LaunchConfiguration("enable_dog_depth"),
                "record_maps": LaunchConfiguration("record_maps"),
                "record_tag": LaunchConfiguration("record_tag"),
                "map_output_dir": LaunchConfiguration("map_output_dir"),
                "eval_summary_path": LaunchConfiguration("eval_summary_path"),
                "scene_xml": LaunchConfiguration("scene_xml"),
                "walk_policy": LaunchConfiguration("walk_policy"),
                "jump_policy": LaunchConfiguration("jump_policy"),
            }.items(),
        ),
    ])
