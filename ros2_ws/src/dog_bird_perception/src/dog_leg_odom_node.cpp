#include "dog_bird_perception/dog_leg_odom_node.hpp"

#include <cmath>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp_components/register_node_macro.hpp>

namespace dog_bird_perception {

DogLegOdomNode::DogLegOdomNode(const rclcpp::NodeOptions& options)
    : Node("dog_leg_odom", options) {
  publish_tf_ = declare_parameter<bool>("publish_tf", true);
  odom_frame_ = declare_parameter<std::string>("odom_frame", "dog/odom");
  base_frame_ = declare_parameter<std::string>("base_frame", "dog/base_link");

  const std::array<std::string, 12> expected_names = {
      "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
      "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
      "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
      "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
  };
  for (int i = 0; i < 12; ++i) {
    joint_index_map_[expected_names[i]] = i;
    joint_index_map_["dog/" + expected_names[i]] = i;
  }

  odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("/dog/leg_odom", 10);
  if (publish_tf_) {
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(this);
  }
  imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      "/dog/imu", 20, std::bind(&DogLegOdomNode::on_imu, this, std::placeholders::_1));
  joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/dog/joint_states", 20, std::bind(&DogLegOdomNode::on_joint_states, this, std::placeholders::_1));

  RCLCPP_INFO(get_logger(), "dog_leg_odom started (publish_tf=%s)", publish_tf_ ? "true" : "false");
}

void DogLegOdomNode::on_imu(const sensor_msgs::msg::Imu::SharedPtr msg) {
  last_imu_ = *msg;
  has_imu_ = true;
}

void DogLegOdomNode::on_joint_states(const sensor_msgs::msg::JointState::SharedPtr msg) {
  if (!has_imu_ || msg->name.size() < 12 ||
      msg->position.size() < msg->name.size() || msg->velocity.size() < msg->name.size()) {
    return;
  }

  std::array<double, 12> q{};
  std::array<double, 12> qd{};
  int matched = 0;
  for (size_t i = 0; i < msg->name.size(); ++i) {
    auto it = joint_index_map_.find(msg->name[i]);
    if (it != joint_index_map_.end()) {
      q[it->second] = msg->position[i];
      qd[it->second] = msg->velocity[i];
      ++matched;
    }
  }
  if (matched < 12) return;

  const auto& oq = last_imu_.orientation;
  const auto R_wb = quat_to_rotmat(oq.w, oq.x, oq.y, oq.z);
  const Vec3 omega_b{
      last_imu_.angular_velocity.x,
      last_imu_.angular_velocity.y,
      last_imu_.angular_velocity.z,
  };
  const auto est = estimate_body_vel_from_legs(q, qd, omega_b, R_wb);

  const rclcpp::Time cur_stamp(msg->header.stamp);
  if (has_prev_stamp_) {
    const double dt = (cur_stamp - prev_stamp_).seconds();
    if (dt > 0.0 && dt < 0.2) {
      // Rotate body velocity into dog/odom frame.
      const double vx_w = R_wb[0] * est.vel_b.x + R_wb[1] * est.vel_b.y + R_wb[2] * est.vel_b.z;
      const double vy_w = R_wb[3] * est.vel_b.x + R_wb[4] * est.vel_b.y + R_wb[5] * est.vel_b.z;
      const double vz_w = R_wb[6] * est.vel_b.x + R_wb[7] * est.vel_b.y + R_wb[8] * est.vel_b.z;
      pos_x_ += vx_w * dt;
      pos_y_ += vy_w * dt;
      pos_z_ += vz_w * dt;
    } else if (dt < -0.1) {
      // Sim reset detected.
      pos_x_ = 0.0;
      pos_y_ = 0.0;
      pos_z_ = est.height_m;
    }
  } else {
    pos_z_ = est.height_m;
  }
  prev_stamp_ = cur_stamp;
  has_prev_stamp_ = true;

  nav_msgs::msg::Odometry odom;
  odom.header.stamp = msg->header.stamp;
  odom.header.frame_id = odom_frame_;
  odom.child_frame_id = base_frame_;
  odom.pose.pose.position.x = pos_x_;
  odom.pose.pose.position.y = pos_y_;
  odom.pose.pose.position.z = pos_z_;
  odom.pose.pose.orientation = last_imu_.orientation;

  odom.twist.twist.linear.x = est.vel_b.x;
  odom.twist.twist.linear.y = est.vel_b.y;
  odom.twist.twist.linear.z = est.vel_b.z;
  odom.twist.twist.angular = last_imu_.angular_velocity;

  // Higher covariance when fewer stance feet are grounded (e.g. jump flight).
  const double vel_var = (est.num_stance >= 2) ? 0.01 : 0.25;
  odom.pose.covariance[0] = 0.05;
  odom.pose.covariance[7] = 0.05;
  odom.pose.covariance[14] = 0.05;
  odom.pose.covariance[21] = 0.005;
  odom.pose.covariance[28] = 0.005;
  odom.pose.covariance[35] = 0.01;
  odom.twist.covariance[0] = vel_var;
  odom.twist.covariance[7] = vel_var;
  odom.twist.covariance[14] = vel_var * 2.0;
  odom.twist.covariance[21] = 0.005;
  odom.twist.covariance[28] = 0.005;
  odom.twist.covariance[35] = 0.005;

  odom_pub_->publish(odom);

  if (tf_broadcaster_) {
    geometry_msgs::msg::TransformStamped t;
    t.header = odom.header;
    t.child_frame_id = odom.child_frame_id;
    t.transform.translation.x = pos_x_;
    t.transform.translation.y = pos_y_;
    t.transform.translation.z = pos_z_;
    t.transform.rotation = odom.pose.pose.orientation;
    tf_broadcaster_->sendTransform(t);
  }
}

}  // namespace dog_bird_perception

RCLCPP_COMPONENTS_REGISTER_NODE(dog_bird_perception::DogLegOdomNode)
