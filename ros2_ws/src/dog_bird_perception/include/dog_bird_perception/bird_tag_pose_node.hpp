#pragma once

#include <memory>
#include <string>

#include <apriltag_msgs/msg/april_tag_detection_array.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float32.hpp>
#include <tf2/LinearMath/Transform.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

namespace dog_bird_perception {

/// Pure transform composition: T_map_base = T_map_cam * T_cam_tag * (T_base_tag)^-1.
tf2::Transform compose_dog_base_in_map(
    const tf2::Transform& T_map_cam,
    const tf2::Transform& T_cam_tag,
    const tf2::Transform& T_base_tag);

class BirdTagPoseNode : public rclcpp::Node {
 public:
  explicit BirdTagPoseNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

 private:
  void on_detections(const apriltag_msgs::msg::AprilTagDetectionArray::SharedPtr msg);

  std::string map_frame_{"map"};
  std::string tag_frame_{"tag36h11:0"};
  int target_tag_id_{0};
  double tag_z_offset_{0.064};
  double tag_yaw_offset_rad_{3.14159265358979323846};
  double tag_roll_offset_rad_{0.0};
  double tag_pitch_offset_rad_{0.0};

  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Subscription<apriltag_msgs::msg::AprilTagDetectionArray>::SharedPtr det_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr delay_pub_;
};

}  // namespace dog_bird_perception
