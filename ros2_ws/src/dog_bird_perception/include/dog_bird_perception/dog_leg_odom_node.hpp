#pragma once

#include <array>
#include <memory>
#include <string>
#include <unordered_map>

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <tf2_ros/transform_broadcaster.h>

#include "dog_bird_perception/go2_kinematics.hpp"

namespace dog_bird_perception {

class DogLegOdomNode : public rclcpp::Node {
 public:
  explicit DogLegOdomNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

 private:
  void on_imu(const sensor_msgs::msg::Imu::SharedPtr msg);
  void on_joint_states(const sensor_msgs::msg::JointState::SharedPtr msg);

  bool publish_tf_{true};
  std::string odom_frame_{"dog/odom"};
  std::string base_frame_{"dog/base_link"};

  bool has_imu_{false};
  sensor_msgs::msg::Imu last_imu_;
  bool has_prev_stamp_{false};
  rclcpp::Time prev_stamp_;

  double pos_x_{0.0};
  double pos_y_{0.0};
  double pos_z_{0.32};

  std::unordered_map<std::string, int> joint_index_map_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
};

}  // namespace dog_bird_perception
