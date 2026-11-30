"""Stage 2a bringup launch file: real Dog pose (apriltag_ros + dog_leg_odom + robot_localization EKF),
with oracle_map still active temporarily until Plan 4b replaces it (labelled ORACLE map-only)."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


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

    default_scene = str(sim_share / "scenes" / "stage2_gap_050.xml")
    default_robot_cfg = str(repo_root / "config" / "robots" / "go2_edu.yaml")
    default_walk_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_walk/walk_v1/2026-11-30_00-51-48_seg0/policy.onnx"
    )
    default_jump_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_stand_jump/gap_v4/2026-11-29_18-23-24_seg0/policy.onnx"
    )
    default_rviz = str(bringup_share / "config" / "stage1.rviz")
    apriltag_cfg = str(bringup_share / "config" / "apriltag_36h11.yaml")
    ekf_cfg = str(bringup_share / "config" / "dog_ekf.yaml")

    rviz = LaunchConfiguration("rviz")
    enable_rendering = LaunchConfiguration("enable_rendering")
    enable_dog_depth = LaunchConfiguration("enable_dog_depth")
    scene_xml = LaunchConfiguration("scene_xml")
    robot_config_yaml = LaunchConfiguration("robot_config_yaml")
    walk_policy = LaunchConfiguration("walk_policy")
    jump_policy = LaunchConfiguration("jump_policy")

    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("enable_rendering", default_value="true"),
        DeclareLaunchArgument("enable_dog_depth", default_value="true"),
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
                "enable_dog_depth": enable_dog_depth,
                "enable_lidar": True,
                "render_hz": 15.0,
                "lidar_hz": 11.0,
                "dog_init_x": 2.2,
                "dog_init_y": 2.0,
                "dog_init_z": 0.32,
                "bird_init_x": 1.2,
                "bird_init_y": 2.0,
                "bird_init_z": 1.8,
            }],
        ),
        # Quarantine guard: in Stage 2a only oracle_map is allowed to read ground truth.
        Node(
            package="dog_bird_bringup",
            executable="gt_quarantine_guard",
            name="gt_quarantine_guard",
            output="screen",
            parameters=[{"use_sim_time": True, "mode": "oracle", "abort_on_violation": True}],
        ),
        # Real Dog pose stack (replaces oracle_dog_pose):
        Node(
            package="apriltag_ros",
            executable="apriltag_node",
            name="apriltag_node",
            output="screen",
            parameters=[apriltag_cfg],
            remappings=[
                ("image_rect", "/bird/camera/image_raw"),
                ("camera_info", "/bird/camera/camera_info"),
                ("detections", "/bird/apriltag/detections"),
            ],
        ),
        Node(
            package="dog_bird_perception",
            executable="dog_leg_odom_node",
            name="dog_leg_odom",
            output="screen",
            parameters=[{"use_sim_time": True, "publish_tf": True}],
        ),
        Node(
            package="dog_bird_perception",
            executable="bird_tag_pose_node",
            name="bird_tag_pose",
            output="screen",
            parameters=[{
                "use_sim_time": True,
                "tag_z_offset": 0.064,
                "tag_yaw_offset_rad": 3.141592653589793,
            }],
        ),
        Node(
            package="robot_localization",
            executable="ekf_node",
            name="ekf_filter_node",
            output="screen",
            parameters=[ekf_cfg],
            remappings=[("odometry/filtered", "/dog/odom")],
        ),
        # Temporary ORACLE map stand-in (replaced in Plan 4b):
        Node(
            package="dog_bird_bringup",
            executable="oracle_map",
            name="oracle_map",
            output="screen",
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
