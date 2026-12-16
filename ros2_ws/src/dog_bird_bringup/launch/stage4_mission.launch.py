"""Stage 4 full mission launch file: opening survey, coarse route ranking, gap refusal, detour, jump & target.

Runs strictly in `mode:=real` by default (gt_quarantine_guard active, 0 `/ground_truth/*` runtime subscribers):
  - `coarse_elevation_fusion` (`0.25 m` cells, `/bird/coarse_map`, Bird-only)
  - `elevation_fusion` (`0.05 m` cells, `/fused_map`, gap-anchored via `/fusion/anchor_center`)
  - `mission_manager` + `dog_commander` + `bird_flight`
  - Supports Go2 EDU (`enable_dog_depth:=true`) and Go2 X LiDAR-only (`enable_dog_depth:=false`)
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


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

    default_scene = str(sim_share / "scenes" / "stage4_mission_canyon.xml")
    default_mission = str(repo_root / "config" / "missions" / "stage4_canyon.yaml")
    default_envelope = str(repo_root / "config" / "jump_envelope.yaml")
    default_robot_cfg = str(repo_root / "config" / "robots" / "go2_edu.yaml")
    default_walk_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_walk/walk_v1/2026-11-30_00-51-48_seg0/policy.onnx"
    )
    default_jump_onnx = str(
        dogbird_data / "logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx"
    )
    default_rviz = str(bringup_share / "config" / "stage4.rviz")
    apriltag_cfg = str(bringup_share / "config" / "apriltag_36h11.yaml")
    ekf_cfg = str(bringup_share / "config" / "dog_ekf.yaml")
    default_map_dir = str(dogbird_data / "real_maps")

    mode = LaunchConfiguration("mode")
    rviz = LaunchConfiguration("rviz")
    enable_rendering = LaunchConfiguration("enable_rendering")
    enable_dog_depth = LaunchConfiguration("enable_dog_depth")
    record_maps = LaunchConfiguration("record_maps")
    record_tag = LaunchConfiguration("record_tag")
    map_output_dir = LaunchConfiguration("map_output_dir")
    eval_summary_path = LaunchConfiguration("eval_summary_path")
    render_trace_path = LaunchConfiguration("render_trace_path")
    scene_xml = LaunchConfiguration("scene_xml")
    mission_yaml = LaunchConfiguration("mission_yaml")
    envelope_yaml = LaunchConfiguration("envelope_yaml")
    robot_config_yaml = LaunchConfiguration("robot_config_yaml")
    walk_policy = LaunchConfiguration("walk_policy")
    jump_policy = LaunchConfiguration("jump_policy")
    stepup_policy = LaunchConfiguration("stepup_policy")
    runup_policy = LaunchConfiguration("runup_policy")
    runup_stepup_policy = LaunchConfiguration("runup_stepup_policy")
    recovery_policy = LaunchConfiguration("recovery_policy")

    is_real = IfCondition(PythonExpression(["'", mode, "' == 'real'"]))
    is_oracle = IfCondition(PythonExpression(["'", mode, "' == 'oracle'"]))
    is_real_with_dog_depth = IfCondition(
        PythonExpression(["'", mode, "' == 'real' and '", enable_dog_depth, "'.lower() == 'true'"])
    )

    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="real"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("enable_rendering", default_value="true"),
        DeclareLaunchArgument("enable_dog_depth", default_value="true"),
        DeclareLaunchArgument("record_maps", default_value="true"),
        DeclareLaunchArgument("record_tag", default_value="stage4_edu"),
        DeclareLaunchArgument("map_output_dir", default_value=default_map_dir),
        DeclareLaunchArgument("eval_summary_path", default_value=""),
        DeclareLaunchArgument("render_trace_path", default_value=""),
        DeclareLaunchArgument("scene_xml", default_value=default_scene),
        DeclareLaunchArgument("mission_yaml", default_value=default_mission),
        DeclareLaunchArgument("envelope_yaml", default_value=default_envelope),
        DeclareLaunchArgument("max_follow_vx", default_value="0.55"),
        DeclareLaunchArgument("enable_runup", default_value="false"),
        DeclareLaunchArgument("robot_config_yaml", default_value=default_robot_cfg),
        DeclareLaunchArgument("walk_policy", default_value=default_walk_onnx),
        DeclareLaunchArgument("jump_policy", default_value=default_jump_onnx),
        DeclareLaunchArgument("stepup_policy", default_value=""),
        DeclareLaunchArgument("runup_policy", default_value=""),
        DeclareLaunchArgument("runup_stepup_policy", default_value=""),
        DeclareLaunchArgument("recovery_policy", default_value=""),
        DeclareLaunchArgument("sim2real_perturb", default_value="false"),
        DeclareLaunchArgument("actuator_delay_steps", default_value="1"),
        DeclareLaunchArgument("torque_scale", default_value="1.0"),
        DeclareLaunchArgument("friction_scale", default_value="1.0"),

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
                "stepup_onnx": stepup_policy,
                "runup_onnx": runup_policy,
                "runup_stepup_onnx": runup_stepup_policy,
                "recovery_onnx": recovery_policy,
                "enable_rendering": enable_rendering,
                "enable_dog_depth": enable_dog_depth,
                "enable_lidar": True,
                "render_hz": 15.0,
                "lidar_hz": 11.0,
                "dog_init_x": 1.5,
                "dog_init_y": 0.0,
                "dog_init_z": 0.32,
                "bird_init_x": 0.8,
                "bird_init_y": 0.0,
                "bird_init_z": 1.8,
                "eval_summary_path": eval_summary_path,
                "render_trace_path": render_trace_path,
                "sim2real_perturb": LaunchConfiguration("sim2real_perturb"),
                "actuator_delay_steps": LaunchConfiguration("actuator_delay_steps"),
                "torque_scale": LaunchConfiguration("torque_scale"),
                "friction_scale": LaunchConfiguration("friction_scale"),
            }],
        ),
        Node(
            package="dog_bird_bringup",
            executable="gt_quarantine_guard",
            name="gt_quarantine_guard",
            output="screen",
            parameters=[{"use_sim_time": True, "mode": mode, "abort_on_violation": True}],
        ),

        # ---- REAL MODE: Pose + Perception + Two-Layer Fusion ----
        Node(
            package="apriltag_ros",
            executable="apriltag_node",
            name="apriltag_node",
            condition=is_real,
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
            condition=is_real,
            output="screen",
            parameters=[{"use_sim_time": True, "publish_tf": True}],
        ),
        Node(
            package="dog_bird_perception",
            executable="bird_tag_pose_node",
            name="bird_tag_pose",
            condition=is_real,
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
            condition=is_real,
            output="screen",
            parameters=[ekf_cfg],
            remappings=[("odometry/filtered", "/dog/odom")],
        ),
        Node(
            package="dog_bird_perception",
            executable="depth_to_points_node",
            name="bird_depth_to_points",
            condition=is_real,
            output="screen",
            parameters=[{"use_sim_time": True, "stride": 3, "min_range_m": 0.30, "max_range_m": 10.0}],
            remappings=[
                ("image", "/bird/camera/depth/image_raw"),
                ("camera_info", "/bird/camera/depth/camera_info"),
                ("points", "/bird/depth/points"),
            ],
        ),
        Node(
            package="dog_bird_perception",
            executable="depth_to_points_node",
            name="dog_depth_to_points",
            condition=is_real_with_dog_depth,
            output="screen",
            parameters=[{"use_sim_time": True, "stride": 3, "min_range_m": 0.25, "max_range_m": 4.0}],
            remappings=[
                ("image", "/dog/camera/depth/image_raw"),
                ("camera_info", "/dog/camera/depth/camera_info"),
                ("points", "/dog/depth/points"),
            ],
        ),
        # Layer 1: Persistent 0.25 m coarse survey map (Bird-only -> /bird/coarse_map).
        Node(
            package="dog_bird_perception",
            executable="elevation_fusion_node",
            name="coarse_elevation_fusion",
            condition=is_real,
            output="screen",
            parameters=[{
                "use_sim_time": True,
                "map_frame": "map",
                "dog_base_frame": "dog/base_link",
                "resolution": 0.25,
                "length_x": 16.0,
                "length_y": 14.0,
                "center_x": 4.5,
                "center_y": -1.5,
                "publish_hz": 2.0,
                "require_dog_self_filter": False,
            }],
            remappings=[
                ("/fused_map", "/bird/coarse_map"),
                ("/dog/elevation_map", "/coarse/unused_dog_map"),
                ("/bird/elevation_map", "/coarse/unused_bird_map"),
                ("/fusion/bird_delay_ms", "/coarse/bird_delay_ms"),
                ("/fusion/anchor_center", "/coarse/unused_anchor"),
                ("/dog/lidar/points", "/coarse/unused_lidar"),
                ("/dog/depth/points", "/coarse/unused_dog_depth"),
            ],
        ),
        # Layer 2: Gap-anchored 0.05 m fine fused map (Dog + Bird -> /fused_map).
        Node(
            package="dog_bird_perception",
            executable="elevation_fusion_node",
            name="elevation_fusion",
            condition=is_real,
            output="screen",
            parameters=[{
                "use_sim_time": True,
                "map_frame": "map",
                "dog_base_frame": "dog/base_link",
                "resolution": 0.05,
                "length_x": 8.0,
                "length_y": 8.0,
                "center_x": 4.2,
                "center_y": 0.0,
                "publish_hz": 5.0,
                "require_dog_self_filter": True,
            }],
        ),

        # ---- ORACLE MODE (development regression only) ----
        Node(
            package="dog_bird_bringup",
            executable="oracle_dog_pose",
            name="oracle_dog_pose",
            condition=is_oracle,
            output="screen",
            parameters=[{"use_sim_time": True}],
        ),
        Node(
            package="dog_bird_bringup",
            executable="oracle_map",
            name="oracle_map",
            condition=is_oracle,
            output="screen",
            parameters=[{"use_sim_time": True, "scene_xml": scene_xml}],
        ),

        # ---- Shared Control, Mission Planner & Quarantine-Clean Map Recorder ----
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
            package="dog_bird_planner",
            executable="mission_manager",
            name="mission_manager",
            output="screen",
            parameters=[{
                "use_sim_time": True,
                "mission_yaml": mission_yaml,
                "envelope_yaml": envelope_yaml,
                "target_tolerance_m": 0.40,
                "survey_dwell_s": 1.5,
                "scout_dwell_s": 4.5,
                "max_follow_vx": ParameterValue(LaunchConfiguration("max_follow_vx"), value_type=float),
                "enable_runup": ParameterValue(LaunchConfiguration("enable_runup"), value_type=bool),
            }],
        ),
        Node(
            package="dog_bird_bringup",
            executable="frozen_map_recorder",
            name="frozen_map_recorder",
            condition=IfCondition(record_maps),
            output="screen",
            parameters=[{
                "use_sim_time": True,
                "output_dir": map_output_dir,
                "scene_xml": scene_xml,
                "tag": record_tag,
            }],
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
