#pragma once

#include <atomic>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <builtin_interfaces/msg/time.hpp>
#include <mujoco/mujoco.h>
#include <sensor_msgs/msg/point_cloud2.hpp>

namespace dog_bird_sim {

struct LidarPoint {
  float x;
  float y;
  float z;
};

/// Convert a MuJoCo camera quaternion [w, x, y, z] (-Z forward, +Y up, +X right)
/// to a ROS optical-frame quaternion [w, x, y, z] (+Z forward, +Y down, +X right)
/// by right-multiplying by 180 deg rotation about +X: q_ros = q_mj * (0, 1, 0, 0).
void mj_cam_quat_to_ros_optical_quat(const double mj_quat[4], double ros_quat[4]);

/// Unitree L1 4D LiDAR ray-caster (360 deg x 90 deg non-repeating hemispherical scan,
/// ~2,000 pts/scan @ 11 Hz, 0.05..20.0 m range, +/-2 cm noise).
class LidarL1Scanner {
 public:
  using PublishCallback = std::function<void(sensor_msgs::msg::PointCloud2::UniquePtr)>;

  LidarL1Scanner(const mjModel* model,
                 double scan_hz,
                 PublishCallback pub_cb,
                 int rays_per_scan = 2000,
                 double noise_std_m = 0.02,
                 uint32_t seed = 2026);
  ~LidarL1Scanner();

  /// Copy qpos snapshot without blocking physics loop.
  void try_update_state(const mjData* src_data);

  void start();
  void stop();

  /// Synchronous single scan (for unit tests & offline checks).
  std::vector<LidarPoint> scan_once(const mjData* data, double noise_std_override = -1.0);

  static sensor_msgs::msg::PointCloud2::UniquePtr to_pointcloud2(
      const std::vector<LidarPoint>& pts,
      const std::string& frame_id,
      const builtin_interfaces::msg::Time& stamp);

 private:
  void scan_loop();

  const mjModel* model_{nullptr};
  double scan_hz_{11.0};
  PublishCallback pub_cb_;
  int rays_per_scan_{2000};
  double noise_std_m_{0.02};
  int lidar_site_id_{-1};
  int dog_base_body_id_{-1};
  std::vector<bool> is_dog_body_;
  uint64_t scan_index_{0};
  std::mt19937 rng_;

  std::mutex state_mutex_;
  std::vector<mjtNum> shared_qpos_;
  double shared_time_{0.0};
  bool has_state_{false};

  std::atomic<bool> running_{false};
  std::thread thread_;
};

}  // namespace dog_bird_sim
