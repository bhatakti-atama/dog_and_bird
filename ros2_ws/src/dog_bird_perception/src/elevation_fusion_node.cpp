#include "dog_bird_perception/elevation_fusion_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

#include <Eigen/Geometry>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <grid_map_ros/GridMapRosConverter.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2/exceptions.h>

namespace dog_bird_perception {

namespace {
Eigen::Isometry3d transform_msg_to_isometry(const geometry_msgs::msg::TransformStamped& tf_msg) {
  Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
  iso.translation() = Eigen::Vector3d(
      tf_msg.transform.translation.x,
      tf_msg.transform.translation.y,
      tf_msg.transform.translation.z);
  const Eigen::Quaterniond q(
      tf_msg.transform.rotation.w,
      tf_msg.transform.rotation.x,
      tf_msg.transform.rotation.y,
      tf_msg.transform.rotation.z);
  const double qn = q.norm();
  iso.linear() = (qn > 1e-9)
                     ? Eigen::Quaterniond(q.w() / qn, q.x() / qn, q.y() / qn, q.z() / qn).toRotationMatrix()
                     : Eigen::Matrix3d::Identity();
  return iso;
}
}  // namespace

ElevationFusionNode::ElevationFusionNode(const rclcpp::NodeOptions& options)
    : Node("elevation_fusion", options) {
  FusionConfig cfg;
  map_frame_ = declare_parameter<std::string>("map_frame", "map");
  dog_base_frame_ = declare_parameter<std::string>("dog_base_frame", "dog/base_link");
  cfg.map_frame = map_frame_;
  cfg.resolution = declare_parameter<double>("resolution", 0.05);
  cfg.length_x = declare_parameter<double>("length_x", 10.0);
  cfg.length_y = declare_parameter<double>("length_y", 6.0);
  cfg.center_x = declare_parameter<double>("center_x", 4.5);
  cfg.center_y = declare_parameter<double>("center_y", 2.0);
  cfg.min_variance_m2 = declare_parameter<double>("min_variance_m2", 1e-4);
  cfg.max_point_z_m = declare_parameter<double>("max_point_z_m", 1.5);
  cfg.min_point_z_m = declare_parameter<double>("min_point_z_m", -2.5);
  cfg.dog_box_half_x = declare_parameter<double>("dog_box_half_x", 0.45);
  cfg.dog_box_half_y = declare_parameter<double>("dog_box_half_y", 0.28);
  cfg.dog_box_min_z = declare_parameter<double>("dog_box_min_z", -0.22);
  cfg.dog_box_max_z = declare_parameter<double>("dog_box_max_z", 0.35);

  lidar_sigma_m_ = declare_parameter<double>("lidar_sigma_m", 0.02);
  dog_depth_quad_coeff_ = declare_parameter<double>("dog_depth_quad_coeff", 0.0015);
  bird_depth_quad_coeff_ = declare_parameter<double>("bird_depth_quad_coeff", 0.002);
  bird_pose_sigma_m_ = declare_parameter<double>("bird_pose_sigma_m", 0.025);
  require_dog_self_filter_ = declare_parameter<bool>("require_dog_self_filter", true);
  const double publish_hz = declare_parameter<double>("publish_hz", 5.0);

  grid_ = std::make_unique<ElevationFusionGrid>(cfg);

  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock(), tf2::durationFromSec(5.0));
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  fused_pub_ = create_publisher<grid_map_msgs::msg::GridMap>("/fused_map", 10);
  dog_pub_ = create_publisher<grid_map_msgs::msg::GridMap>("/dog/elevation_map", 10);
  bird_pub_ = create_publisher<grid_map_msgs::msg::GridMap>("/bird/elevation_map", 10);
  bird_delay_pub_ = create_publisher<std_msgs::msg::Float32>("/fusion/bird_delay_ms", 10);

  auto sensor_qos = rclcpp::SensorDataQoS().keep_last(1);
  lidar_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      "/dog/lidar/points", sensor_qos,
      [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
        on_cloud(msg, PointSource::kDog, SensorKind::kLidar);
      });
  dog_depth_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      "/dog/depth/points", sensor_qos,
      [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
        on_cloud(msg, PointSource::kDog, SensorKind::kDogDepth);
      });
  bird_depth_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      "/bird/depth/points", sensor_qos,
      [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
        on_cloud(msg, PointSource::kBird, SensorKind::kBirdDepth);
      });
  anchor_sub_ = create_subscription<geometry_msgs::msg::PointStamped>(
      "/fusion/anchor_center", 10,
      [this](const geometry_msgs::msg::PointStamped::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(map_mutex_);
        grid_->recenter(msg->point.x, msg->point.y);
        RCLCPP_INFO(get_logger(), "elevation_fusion re-anchored to (%.2f, %.2f)", msg->point.x, msg->point.y);
      });

  reset_srv_ = create_service<std_srvs::srv::Trigger>(
      "/fusion/reset",
      [this](const std_srvs::srv::Trigger::Request::SharedPtr,
             std_srvs::srv::Trigger::Response::SharedPtr res) {
        std::lock_guard<std::mutex> lock(map_mutex_);
        grid_->reset();
        res->success = true;
        res->message = "Elevation fusion grid cleared";
      });

  const auto period = std::chrono::duration<double>(1.0 / std::max(0.5, publish_hz));
  pub_timer_ = rclcpp::create_timer(
      this, get_clock(),
      std::chrono::duration_cast<std::chrono::milliseconds>(period),
      [this]() { on_publish_timer(); });

  RCLCPP_INFO(get_logger(),
              "elevation_fusion ready (frame=%s, %.1fx%.1f m @ %.3f m, center=(%.2f, %.2f), %.1f Hz)",
              cfg.map_frame.c_str(), cfg.length_x, cfg.length_y, cfg.resolution,
              cfg.center_x, cfg.center_y, publish_hz);
}

void ElevationFusionNode::on_cloud(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg,
    PointSource src,
    SensorKind kind) {
  if (msg->width * msg->height == 0 || msg->header.frame_id.empty()) {
    return;
  }

  geometry_msgs::msg::TransformStamped tf_map_sensor;
  try {
    tf_map_sensor = tf_buffer_->lookupTransform(
        map_frame_, msg->header.frame_id, msg->header.stamp, tf2::durationFromSec(0.05));
  } catch (const tf2::TransformException& ex) {
    RCLCPP_DEBUG_THROTTLE(get_logger(), *get_clock(), 2000,
                          "TF lookup %s <- %s failed: %s",
                          map_frame_.c_str(), msg->header.frame_id.c_str(), ex.what());
    return;
  }

  Eigen::Isometry3d T_dog_map = Eigen::Isometry3d::Identity();
  bool has_dog_tf = false;
  try {
    const auto tf_dog_map = tf_buffer_->lookupTransform(
        dog_base_frame_, map_frame_, msg->header.stamp, tf2::durationFromSec(0.02));
    T_dog_map = transform_msg_to_isometry(tf_dog_map);
    has_dog_tf = true;
  } catch (const tf2::TransformException&) {
    try {
      const auto tf_dog_map = tf_buffer_->lookupTransform(
          dog_base_frame_, map_frame_, tf2::TimePointZero);
      T_dog_map = transform_msg_to_isometry(tf_dog_map);
      has_dog_tf = true;
    } catch (const tf2::TransformException&) {
      has_dog_tf = false;
    }
  }

  // Never fuse Bird points without Dog self-filter TF on fine gap maps, or Dog's chassis becomes a phantom bump.
  if (src == PointSource::kBird && require_dog_self_filter_ && !has_dog_tf) {
    return;
  }

  const Eigen::Isometry3d T_map_sensor = transform_msg_to_isometry(tf_map_sensor);
  const Eigen::Isometry3d* dog_filter_ptr = has_dog_tf ? &T_dog_map : nullptr;

  try {
    sensor_msgs::PointCloud2ConstIterator<float> it_x(*msg, "x");
    sensor_msgs::PointCloud2ConstIterator<float> it_y(*msg, "y");
    sensor_msgs::PointCloud2ConstIterator<float> it_z(*msg, "z");

    std::lock_guard<std::mutex> lock(map_mutex_);
    for (; it_x != it_x.end(); ++it_x, ++it_y, ++it_z) {
      const double sx = static_cast<double>(*it_x);
      const double sy = static_cast<double>(*it_y);
      const double sz = static_cast<double>(*it_z);
      if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz)) {
        continue;
      }

      double var_m2 = 0.0;
      if (kind == SensorKind::kLidar) {
        const double r = std::sqrt(sx * sx + sy * sy + sz * sz);
        var_m2 = lidar_sigma_m_ * lidar_sigma_m_ + (0.005 * r) * (0.005 * r);
      } else if (kind == SensorKind::kDogDepth) {
        const double s = std::max(0.015, dog_depth_quad_coeff_ * sz * sz);
        var_m2 = s * s;
      } else {
        const double s = std::max(0.02, bird_depth_quad_coeff_ * sz * sz);
        var_m2 = s * s + bird_pose_sigma_m_ * bird_pose_sigma_m_;
      }

      const Eigen::Vector3d p_map = T_map_sensor * Eigen::Vector3d(sx, sy, sz);
      grid_->integrate_point(p_map, var_m2, src, dog_filter_ptr);
    }
  } catch (const std::runtime_error& ex) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "Malformed PointCloud2 ignored: %s", ex.what());
    return;
  }

  if (kind == SensorKind::kBirdDepth) {
    const double delay_ms =
        (get_clock()->now() - rclcpp::Time(msg->header.stamp, get_clock()->get_clock_type())).seconds() * 1000.0;
    std_msgs::msg::Float32 dmsg;
    dmsg.data = static_cast<float>(std::max(0.0, delay_ms));
    bird_delay_pub_->publish(dmsg);
  }
}

void ElevationFusionNode::on_publish_timer() {
  const auto stamp = get_clock()->now();
  std::unique_ptr<grid_map_msgs::msg::GridMap> fused_msg;
  std::unique_ptr<grid_map_msgs::msg::GridMap> dog_msg;
  std::unique_ptr<grid_map_msgs::msg::GridMap> bird_msg;
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    fused_msg = grid_map::GridMapRosConverter::toMessage(grid_->fused_map());
    dog_msg = grid_map::GridMapRosConverter::toMessage(grid_->dog_map());
    bird_msg = grid_map::GridMapRosConverter::toMessage(grid_->bird_map());
  }
  fused_msg->header.stamp = stamp;
  dog_msg->header.stamp = stamp;
  bird_msg->header.stamp = stamp;
  fused_pub_->publish(std::move(fused_msg));
  dog_pub_->publish(std::move(dog_msg));
  bird_pub_->publish(std::move(bird_msg));
}

}  // namespace dog_bird_perception

RCLCPP_COMPONENTS_REGISTER_NODE(dog_bird_perception::ElevationFusionNode)
