#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <grid_map_msgs/msg/grid_map.hpp>
#include <mujoco/mujoco.h>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

#include "dog_bird_sim/bird_controller.hpp"
#include "dog_bird_sim/egl_renderer.hpp"
#include "dog_bird_sim/policy_runner.hpp"
#include "dog_bird_sim/robot_config.hpp"

namespace dog_bird_sim {

class MujocoSimNode : public rclcpp::Node {
 public:
  explicit MujocoSimNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
  ~MujocoSimNode() override;

 private:
  void physics_loop();
  void reset_scene();
  void publish_state();

  // Parameters
  std::string scene_xml_;
  std::string robot_config_yaml_;
  std::string walk_onnx_;
  std::string jump_onnx_;
  double dog_init_x_{2.0};
  double dog_init_y_{2.0};
  double dog_init_z_{0.32};
  double bird_init_x_{2.5};
  double bird_init_y_{1.2};
  double bird_init_z_{1.8};
  double real_time_factor_{1.0};
  bool enable_rendering_{true};
  double render_hz_{15.0};

  // MuJoCo state
  mjModel* model_{nullptr};
  mjData* data_{nullptr};
  RobotConfig robot_cfg_;
  PolicyRunner policy_runner_;
  BirdController bird_ctrl_;
  std::unique_ptr<EglRenderer> renderer_;

  // Thread-safe command buffers
  std::mutex cmd_mutex_;
  BirdVelCmd bird_cmd_{};
  bool reset_requested_{false};

  // Physics thread
  std::atomic<bool> running_{false};
  std::thread physics_thread_;

  // Publishers
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_pub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr jump_state_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr bird_odom_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr gt_dog_odom_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr gt_bird_odom_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr gt_failure_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr bird_rgb_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr bird_rgb_info_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr bird_depth_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr bird_depth_info_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr dog_rgb_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr dog_rgb_info_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr dog_depth_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr dog_depth_info_pub_;

  // Subscribers & Services
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr dog_cmd_vel_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr dog_jump_cmd_sub_;
  rclcpp::Subscription<grid_map_msgs::msg::GridMap>::SharedPtr dog_jump_map_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr bird_cmd_vel_sub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_srv_;
};

}  // namespace dog_bird_sim
