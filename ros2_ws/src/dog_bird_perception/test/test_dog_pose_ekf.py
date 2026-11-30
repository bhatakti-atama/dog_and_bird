"""Task 4 (Plan 4a): Verify robot_localization EKF converges under drifting leg odom + 80 ms lagged AprilTag poses."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import time

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu
from tf2_ros import TransformBroadcaster


def _quat_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


def _yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def test_ekf_converges_with_lagged_tag_and_leg_odom():
    os.environ["ROS_DOMAIN_ID"] = "42"
    ekf_yaml = Path(__file__).resolve().parents[2] / "dog_bird_bringup" / "config" / "dog_ekf.yaml"
    assert ekf_yaml.is_file(), f"Missing {ekf_yaml}"

    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = "42"
    proc = subprocess.Popen(
        [
            "ros2", "run", "robot_localization", "ekf_node",
            "--ros-args",
            "--params-file", str(ekf_yaml),
            "-r", "odometry/filtered:=/dog/odom",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )

    rclpy.init()
    node = rclpy.create_node("test_ekf_harness")
    try:
        clock_pub = node.create_publisher(Clock, "/clock", 10)
        leg_pub = node.create_publisher(Odometry, "/dog/leg_odom", 10)
        imu_pub = node.create_publisher(Imu, "/dog/imu", 10)
        tag_pub = node.create_publisher(PoseWithCovarianceStamped, "/bird/dog_pose_est", 10)
        tf_br = TransformBroadcaster(node)

        latest_odom: list[Odometry] = []
        node.create_subscription(Odometry, "/dog/odom", lambda m: latest_odom.append(m), 10)

        # Wait briefly for ekf_node to start and subscribe.
        time.sleep(0.8)

        # Simulate 4.0 s of straight walk from (2.2, 2.0) at vx=0.4 m/s (with +15% leg odom scale drift)
        # corrected by 15 Hz AprilTag poses arriving 80 ms late (stamped at capture time).
        dt = 0.02
        lag_steps = 4  # 80 ms lag
        gt_history: list[tuple[float, float, float, float]] = []
        odom_x = 0.0
        for step in range(200):
            sim_t = (step + 1) * dt
            sec = int(sim_t)
            nsec = int((sim_t - sec) * 1e9)
            stamp_msg = Clock().clock
            stamp_msg.sec = sec
            stamp_msg.nanosec = nsec

            clk = Clock()
            clk.clock = stamp_msg
            clock_pub.publish(clk)

            true_x = 2.2 + 0.4 * sim_t
            true_y = 2.0 + 0.05 * math.sin(sim_t)
            true_z = 0.32
            true_yaw = 0.15
            gt_history.append((sim_t, true_x, true_y, true_yaw))

            # Leg odom has +15% velocity drift.
            vx_leg = 0.4 * 1.15
            vy_leg = 0.05 * math.cos(sim_t)
            odom_x += vx_leg * dt
            qx, qy, qz, qw = _quat_from_yaw(true_yaw)

            leg = Odometry()
            leg.header.stamp = stamp_msg
            leg.header.frame_id = "dog/odom"
            leg.child_frame_id = "dog/base_link"
            leg.pose.pose.position.x = odom_x
            leg.pose.pose.position.z = true_z
            leg.pose.pose.orientation.x = qx
            leg.pose.pose.orientation.y = qy
            leg.pose.pose.orientation.z = qz
            leg.pose.pose.orientation.w = qw
            leg.twist.twist.linear.x = vx_leg * math.cos(true_yaw) + vy_leg * math.sin(true_yaw)
            leg.twist.twist.linear.y = -vx_leg * math.sin(true_yaw) + vy_leg * math.cos(true_yaw)
            leg.twist.covariance[0] = 0.02
            leg.twist.covariance[7] = 0.02
            leg.twist.covariance[14] = 0.04
            leg_pub.publish(leg)

            t = TransformStamped()
            t.header = leg.header
            t.child_frame_id = leg.child_frame_id
            t.transform.translation.x = odom_x
            t.transform.translation.z = true_z
            t.transform.rotation = leg.pose.pose.orientation
            tf_br.sendTransform(t)

            imu = Imu()
            imu.header.stamp = stamp_msg
            imu.header.frame_id = "dog/base_link"
            imu.orientation = leg.pose.pose.orientation
            imu.orientation_covariance[0] = 0.005
            imu.orientation_covariance[4] = 0.005
            imu.orientation_covariance[8] = 0.01
            imu.angular_velocity_covariance[0] = 0.005
            imu.angular_velocity_covariance[4] = 0.005
            imu.angular_velocity_covariance[8] = 0.005
            imu_pub.publish(imu)

            # Publish 80 ms lagged AprilTag pose at ~15 Hz (every 3 steps).
            if step >= lag_steps and step % 3 == 0:
                cap_t, cx, cy, cyaw = gt_history[step - lag_steps]
                c_sec = int(cap_t)
                c_nsec = int((cap_t - c_sec) * 1e9)
                pm = PoseWithCovarianceStamped()
                pm.header.stamp.sec = c_sec
                pm.header.stamp.nanosec = c_nsec
                pm.header.frame_id = "map"
                pm.pose.pose.position.x = cx
                pm.pose.pose.position.y = cy
                pm.pose.pose.position.z = true_z
                pqx, pqy, pqz, pqw = _quat_from_yaw(cyaw)
                pm.pose.pose.orientation.x = pqx
                pm.pose.pose.orientation.y = pqy
                pm.pose.pose.orientation.z = pqz
                pm.pose.pose.orientation.w = pqw
                pm.pose.covariance[0] = 0.0009
                pm.pose.covariance[7] = 0.0009
                pm.pose.covariance[14] = 0.0018
                pm.pose.covariance[35] = 0.0016
                tag_pub.publish(pm)

            rclpy.spin_once(node, timeout_sec=0.005)
            time.sleep(0.015)

        for _ in range(50):
            rclpy.spin_once(node, timeout_sec=0.01)

        assert len(latest_odom) > 10, "EKF did not publish /dog/odom!"
        est = latest_odom[-1]
        _, true_x, true_y, true_yaw = gt_history[-1]
        err_xy = math.hypot(est.pose.pose.position.x - true_x, est.pose.pose.position.y - true_y)
        err_yaw = abs((_yaw_from_quat(est.pose.pose.orientation) - true_yaw + math.pi) % (2.0 * math.pi) - math.pi)
        print(f"EKF count={len(latest_odom)} stamp={est.header.stamp.sec}.{est.header.stamp.nanosec:09d} est=({est.pose.pose.position.x:.3f},{est.pose.pose.position.y:.3f}) gt=({true_x:.3f},{true_y:.3f}) err_xy={err_xy:.4f} err_yaw={err_yaw:.4f}")
        assert err_xy < 0.04, f"EKF XY error {err_xy:.4f} m >= 0.04 m (est=({est.pose.pose.position.x:.3f},{est.pose.pose.position.y:.3f}) gt=({true_x:.3f},{true_y:.3f}))"
        assert err_yaw < 0.05, f"EKF yaw error {err_yaw:.4f} rad >= 0.05 rad"
    finally:
        node.destroy_node()
        rclpy.shutdown()
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
