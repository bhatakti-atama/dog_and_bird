"""Stage 1 bringup launch file: C++ mujoco_sim + dog_commander + bird_flight + oracle stand-ins (if mode:=oracle)."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    sim_share = Path(get_package_share_directory("dog_bird_sim"))
    bringup_share = Path(get_package_share_directory("dog_bird_bringup"))

    dogbird_data = Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))
    repo_root = Path(os.environ.get("DOGBIRD_REPO_ROOT", Path(__file__).resolve().parents[5]))

    default_scene = str(sim_share / "scenes" / "stage1_gap_050.xml")
    default_robot_cfg = str(repo_root / "config" / "robots" / "go2_edu.yaml")
    default_walk_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_walk/walk_v1/2026-11-30_00-51-48_seg0/policy.onnx"
    )
    default_jump_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_stand_jump/gap_v4/2026-11-29_18-23-24_seg0/policy.onnx"
    )
    default_rviz = str(bringup_share / "config" / "stage1.rviz")

    mode = LaunchConfiguration("mode")
    rviz = LaunchConfiguration("rviz")
    enable_rendering = LaunchConfiguration("enable_rendering")
    scene_xml = LaunchConfiguration("scene_xml")
    robot_config_yaml = LaunchConfiguration("robot_config_yaml")
    walk_policy = LaunchConfiguration("walk_policy")
    jump_policy = LaunchConfiguration("jump_policy")

    is_oracle = IfCondition(PythonExpression(["'", mode, "' == 'oracle'"]))

    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="oracle", description="oracle | real"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("enable_rendering", default_value="true"),
        DeclareLaunchArgument("scene_xml", default_value=default_scene),
        DeclareLaunchArgument("robot_config_yaml", default_value=default_robot_cfg),
        DeclareLaunchArgument("walk_policy", default_value=default_walk_onnx),
        DeclareLaunchArgument("jump_policy", default_value=default_jump_onnx),

        Node(
            package="dog_bird_sim",
            executable="mujoco_sim_node",
            name="mujoco_sim",
            output="screen",
            parameters=[{
                "scene_xml": scene_xml,
                "robot_config_yaml": robot_config_yaml,
                "walk_onnx": walk_policy,
                "jump_onnx": jump_policy,
                "enable_rendering": enable_rendering,
                "render_hz": 15.0,
                "dog_init_x": 2.2,
                "dog_init_y": 2.0,
                "dog_init_z": 0.32,
                "bird_init_x": 2.7,
                "bird_init_y": 1.2,
                "bird_init_z": 1.8,
            }],
        ),
        Node(
            package="dog_bird_bringup",
            executable="gt_quarantine_guard",
            name="gt_quarantine_guard",
            output="screen",
            parameters=[{"use_sim_time": True, "mode": mode, "abort_on_violation": True}],
        ),
        Node(
            package="dog_bird_bringup",
            executable="oracle_dog_pose",
            name="oracle_dog_pose",
            output="screen",
            condition=is_oracle,
            parameters=[{"use_sim_time": True}],
        ),
        Node(
            package="dog_bird_bringup",
            executable="oracle_map",
            name="oracle_map",
            output="screen",
            condition=is_oracle,
            parameters=[{"use_sim_time": True, "scene_xml": scene_xml}],
        ),
        Node(
            package="dog_bird_planner",
            executable="dog_commander",
            name="dog_commander",
            output="screen",
            parameters=[{"use_sim_time": True}],
        ),
        Node(
            package="dog_bird_planner",
            executable="bird_flight",
            name="bird_flight",
            output="screen",
            parameters=[{"use_sim_time": True}],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            condition=IfCondition(rviz),
            arguments=["-d", default_rviz],
            parameters=[{"use_sim_time": True}],
        ),
    ])
