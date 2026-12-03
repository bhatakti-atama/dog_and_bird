#pragma once

#include <memory>
#include <mutex>
#include <string>

#include <geometry_msgs/msg/point_stamped.hpp>
#include <grid_map_msgs/msg/grid_map.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "dog_bird_perception/elevation_fusion.hpp"

namespace dog_bird_perception {

class ElevationFusionNode : public rclcpp::Node {
 public:
  explicit ElevationFusionNode(const rclcpp::NodeOptions& options);

 private:
  enum class SensorKind { kLidar, kDogDepth, kBirdDepth };

  void on_cloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg,
                PointSource src,
                SensorKind kind);
  void on_publish_timer();

  std::string map_frame_{"map"};
  std::string dog_base_frame_{"dog/base_link"};
  double lidar_sigma_m_{0.02};
  double dog_depth_quad_coeff_{0.0015};
  double bird_depth_quad_coeff_{0.002};
  double bird_pose_sigma_m_{0.025};
  bool require_dog_self_filter_{true};

  std::mutex map_mutex_;
  std::unique_ptr<ElevationFusionGrid> grid_;

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  rclcpp::Publisher<grid_map_msgs::msg::GridMap>::SharedPtr fused_pub_;
  rclcpp::Publisher<grid_map_msgs::msg::GridMap>::SharedPtr dog_pub_;
  rclcpp::Publisher<grid_map_msgs::msg::GridMap>::SharedPtr bird_pub_;
  rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr bird_delay_pub_;

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr dog_depth_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr bird_depth_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr anchor_sub_;

  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_srv_;
  rclcpp::TimerBase::SharedPtr pub_timer_;
};

}  // namespace dog_bird_perception
