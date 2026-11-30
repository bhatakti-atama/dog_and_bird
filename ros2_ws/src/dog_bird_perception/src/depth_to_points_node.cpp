#include "dog_bird_perception/depth_to_points_node.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/point_field.hpp>

namespace dog_bird_perception {

std::vector<std::array<float, 3>> project_depth_image_to_xyz(
    const float* depth_data,
    uint32_t width,
    uint32_t height,
    const DepthCameraIntrinsics& intr,
    int stride,
    float min_range_m,
    float max_range_m) {
  std::vector<std::array<float, 3>> pts;
  if (!depth_data || width == 0 || height == 0 || intr.fx <= 0.0 || intr.fy <= 0.0) {
    return pts;
  }
  const uint32_t step = static_cast<uint32_t>(std::max(1, stride));
  pts.reserve(((height + step - 1) / step) * ((width + step - 1) / step));

  const float inv_fx = static_cast<float>(1.0 / intr.fx);
  const float inv_fy = static_cast<float>(1.0 / intr.fy);
  const float cx = static_cast<float>(intr.cx);
  const float cy = static_cast<float>(intr.cy);

  for (uint32_t v = 0; v < height; v += step) {
    const float* row = depth_data + static_cast<size_t>(v) * width;
    const float y_norm = (static_cast<float>(v) - cy) * inv_fy;
    for (uint32_t u = 0; u < width; u += step) {
      const float z = row[u];
      if (!std::isfinite(z) || z < min_range_m || z > max_range_m) {
        continue;
      }
      const float x = (static_cast<float>(u) - cx) * inv_fx * z;
      const float y = y_norm * z;
      pts.push_back({x, y, z});
    }
  }
  return pts;
}

DepthToPointsNode::DepthToPointsNode(const rclcpp::NodeOptions& options)
    : Node("depth_to_points", options) {
  stride_ = declare_parameter<int>("stride", 2);
  min_range_m_ = static_cast<float>(declare_parameter<double>("min_range_m", 0.25));
  max_range_m_ = static_cast<float>(declare_parameter<double>("max_range_m", 8.0));

  cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("points", rclcpp::SensorDataQoS());

  auto cam_qos = rclcpp::QoS(5);  // Matches mujoco_sim_node RELIABLE camera QoS.
  info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      "camera_info", cam_qos,
      [this](const sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) { on_camera_info(msg); });
  img_sub_ = create_subscription<sensor_msgs::msg::Image>(
      "image", cam_qos,
      [this](const sensor_msgs::msg::Image::ConstSharedPtr msg) { on_depth_image(msg); });

  RCLCPP_INFO(get_logger(), "depth_to_points ready (stride=%d, range=[%.2f, %.2f] m)",
              stride_, min_range_m_, max_range_m_);
}

void DepthToPointsNode::on_camera_info(const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) {
  if (msg->k[0] <= 0.0 || msg->k[4] <= 0.0) {
    return;
  }
  std::lock_guard<std::mutex> lock(info_mutex_);
  intr_.fx = msg->k[0];
  intr_.fy = msg->k[4];
  intr_.cx = msg->k[2];
  intr_.cy = msg->k[5];
  intr_.width = msg->width;
  intr_.height = msg->height;
  has_info_ = true;
}

void DepthToPointsNode::on_depth_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  if (msg->encoding != "32FC1" || msg->is_bigendian != 0) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "depth_to_points expects little-endian 32FC1 encoding, got '%s' (bigendian=%u)",
                         msg->encoding.c_str(), msg->is_bigendian);
    return;
  }
  DepthCameraIntrinsics intr;
  {
    std::lock_guard<std::mutex> lock(info_mutex_);
    if (!has_info_) return;
    intr = intr_;
  }
  if (msg->width != intr.width || msg->height != intr.height) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "depth_to_points size mismatch: img=%ux%u vs info=%ux%u",
                         msg->width, msg->height, intr.width, intr.height);
    return;
  }
  const size_t min_row_bytes = static_cast<size_t>(msg->width) * sizeof(float);
  if (msg->step != min_row_bytes || msg->data.size() < min_row_bytes * msg->height) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "depth_to_points unexpected step=%u (expected %zu) or buffer size=%zu",
                         msg->step, min_row_bytes, msg->data.size());
    return;
  }

  const float* depth_ptr = reinterpret_cast<const float*>(msg->data.data());
  const auto pts = project_depth_image_to_xyz(
      depth_ptr, msg->width, msg->height, intr, stride_, min_range_m_, max_range_m_);

  auto cloud = std::make_unique<sensor_msgs::msg::PointCloud2>();
  cloud->header = msg->header;  // Preserve exact image capture timestamp & optical frame.
  cloud->height = 1;
  cloud->width = static_cast<uint32_t>(pts.size());
  cloud->is_bigendian = false;
  cloud->is_dense = true;
  cloud->point_step = 3 * sizeof(float);
  cloud->row_step = cloud->point_step * cloud->width;

  cloud->fields.resize(3);
  const char* names[3] = {"x", "y", "z"};
  for (int i = 0; i < 3; ++i) {
    cloud->fields[i].name = names[i];
    cloud->fields[i].offset = static_cast<uint32_t>(i * sizeof(float));
    cloud->fields[i].datatype = sensor_msgs::msg::PointField::FLOAT32;
    cloud->fields[i].count = 1;
  }
  cloud->data.resize(cloud->row_step);
  if (!pts.empty()) {
    std::memcpy(cloud->data.data(), pts.data(), cloud->row_step);
  }
  cloud_pub_->publish(std::move(cloud));
}

}  // namespace dog_bird_perception

RCLCPP_COMPONENTS_REGISTER_NODE(dog_bird_perception::DepthToPointsNode)
