#include "dog_bird_perception/bird_tag_pose_node.hpp"

#include <cmath>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <rclcpp_components/register_node_macro.hpp>

namespace dog_bird_perception {

tf2::Transform compose_dog_base_in_map(
    const tf2::Transform& T_map_cam,
    const tf2::Transform& T_cam_tag,
    const tf2::Transform& T_base_tag) {
  return T_map_cam * T_cam_tag * T_base_tag.inverse();
}

BirdTagPoseNode::BirdTagPoseNode(const rclcpp::NodeOptions& options)
    : Node("bird_tag_pose", options) {
  map_frame_ = declare_parameter<std::string>("map_frame", "map");
  tag_frame_ = declare_parameter<std::string>("tag_frame", "tag36h11:0");
  target_tag_id_ = declare_parameter<int>("target_tag_id", 0);
  tag_z_offset_ = declare_parameter<double>("tag_z_offset", 0.064);
  tag_roll_offset_rad_ = declare_parameter<double>("tag_roll_offset_rad", 0.0);
  tag_pitch_offset_rad_ = declare_parameter<double>("tag_pitch_offset_rad", 0.0);
  tag_yaw_offset_rad_ = declare_parameter<double>("tag_yaw_offset_rad", M_PI);

  tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("/bird/dog_pose_est", 10);
  delay_pub_ = create_publisher<std_msgs::msg::Float32>("/perception/tag_delay_ms", 10);
  det_sub_ = create_subscription<apriltag_msgs::msg::AprilTagDetectionArray>(
      "/bird/apriltag/detections", 10,
      std::bind(&BirdTagPoseNode::on_detections, this, std::placeholders::_1));

  RCLCPP_INFO(get_logger(), "bird_tag_pose listening on /bird/apriltag/detections for tag %s (id=%d)",
              tag_frame_.c_str(), target_tag_id_);
}

void BirdTagPoseNode::on_detections(const apriltag_msgs::msg::AprilTagDetectionArray::SharedPtr msg) {
  bool found = false;
  for (const auto& det : msg->detections) {
    if (det.id == target_tag_id_) {
      found = true;
      break;
    }
  }
  if (!found) return;

  const rclcpp::Time stamp(msg->header.stamp);
  const std::string cam_frame = msg->header.frame_id;

  geometry_msgs::msg::TransformStamped tf_map_cam_msg;
  geometry_msgs::msg::TransformStamped tf_cam_tag_msg;
  try {
    tf_map_cam_msg = tf_buffer_->lookupTransform(
        map_frame_, cam_frame, stamp, tf2::durationFromSec(0.05));
    tf_cam_tag_msg = tf_buffer_->lookupTransform(
        cam_frame, tag_frame_, stamp, tf2::durationFromSec(0.05));
  } catch (const tf2::TransformException& ex) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "TF lookup failed for tag pose: %s", ex.what());
    return;
  }

  tf2::Transform T_map_cam, T_cam_tag;
  tf2::fromMsg(tf_map_cam_msg.transform, T_map_cam);
  tf2::fromMsg(tf_cam_tag_msg.transform, T_cam_tag);

  // Build T_base_tag from static mount (0, 0, tag_z_offset) + apriltag frame alignment RPY.
  tf2::Quaternion q_align;
  q_align.setRPY(tag_roll_offset_rad_, tag_pitch_offset_rad_, tag_yaw_offset_rad_);
  tf2::Transform T_base_tag(q_align, tf2::Vector3(0.0, 0.0, tag_z_offset_));

  const tf2::Transform T_map_base = compose_dog_base_in_map(T_map_cam, T_cam_tag, T_base_tag);

  // Range-dependent covariance (closer Bird = tighter AprilTag pose).
  const double range_m = T_cam_tag.getOrigin().length();
  const double pos_std = 0.01 + 0.015 * range_m;
  const double pos_var = pos_std * pos_std;
  const double yaw_var = 0.04 * 0.04;

  geometry_msgs::msg::PoseWithCovarianceStamped out;
  out.header.stamp = msg->header.stamp;  // Strictly preserve image capture timestamp!
  out.header.frame_id = map_frame_;
  out.pose.pose.position.x = T_map_base.getOrigin().x();
  out.pose.pose.position.y = T_map_base.getOrigin().y();
  out.pose.pose.position.z = T_map_base.getOrigin().z();
  out.pose.pose.orientation = tf2::toMsg(T_map_base.getRotation());

  out.pose.covariance[0] = pos_var;
  out.pose.covariance[7] = pos_var;
  out.pose.covariance[14] = pos_var * 2.0;
  out.pose.covariance[21] = 0.05;
  out.pose.covariance[28] = 0.05;
  out.pose.covariance[35] = yaw_var;
  pose_pub_->publish(out);

  // Publish capture-to-pose-estimate delay in ms (in sim time).
  const double delay_ms = (get_clock()->now() - stamp).seconds() * 1000.0;
  std_msgs::msg::Float32 dmsg;
  dmsg.data = static_cast<float>(std::max(0.0, delay_ms));
  delay_pub_->publish(dmsg);
}

}  // namespace dog_bird_perception

RCLCPP_COMPONENTS_REGISTER_NODE(dog_bird_perception::BirdTagPoseNode)
