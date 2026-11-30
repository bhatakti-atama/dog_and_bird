#pragma once

#include <array>
#include <cstdint>
#include <mutex>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

namespace dog_bird_perception {

struct DepthCameraIntrinsics {
  double fx{0.0};
  double fy{0.0};
  double cx{0.0};
  double cy{0.0};
  uint32_t width{0};
  uint32_t height{0};
};

/// Back-project a 32FC1 depth image (meters) into 3D points in optical frame (+X right, +Y down, +Z forward).
std::vector<std::array<float, 3>> project_depth_image_to_xyz(
    const float* depth_data,
    uint32_t width,
    uint32_t height,
    const DepthCameraIntrinsics& intr,
    int stride,
    float min_range_m,
    float max_range_m);

class DepthToPointsNode : public rclcpp::Node {
 public:
  explicit DepthToPointsNode(const rclcpp::NodeOptions& options);

 private:
  void on_camera_info(const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg);
  void on_depth_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg);

  int stride_{2};
  float min_range_m_{0.25f};
  float max_range_m_{8.0f};

  std::mutex info_mutex_;
  bool has_info_{false};
  DepthCameraIntrinsics intr_;

  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr img_sub_;
};

}  // namespace dog_bird_perception
