#pragma once

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <mujoco/mujoco.h>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace dog_bird_sim {

struct CameraPublishCallbacks {
  std::function<void(sensor_msgs::msg::Image::UniquePtr, sensor_msgs::msg::CameraInfo::UniquePtr)> bird_rgb;
  std::function<void(sensor_msgs::msg::Image::UniquePtr, sensor_msgs::msg::CameraInfo::UniquePtr)> bird_depth;
  std::function<void(sensor_msgs::msg::Image::UniquePtr, sensor_msgs::msg::CameraInfo::UniquePtr)> dog_rgb;
  std::function<void(sensor_msgs::msg::Image::UniquePtr, sensor_msgs::msg::CameraInfo::UniquePtr)> dog_depth;
};

/// Dedicated EGL offscreen rendering thread (15-30 Hz).
/// Physics loop updates qpos/time via try_lock so physics NEVER blocks on GPU readback.
class EglRenderer {
 public:
  EglRenderer(const mjModel* model, double render_hz, CameraPublishCallbacks cbs);
  ~EglRenderer();

  /// Non-blocking snapshot from physics thread. Returns immediately if renderer holds lock.
  void try_update_state(const mjData* src_data);

  void start();
  void stop();

 private:
  void render_loop();
  void render_camera_rgb(
      int cam_id,
      const std::string& frame_id,
      int width,
      int height,
      const builtin_interfaces::msg::Time& stamp,
      const std::function<void(sensor_msgs::msg::Image::UniquePtr, sensor_msgs::msg::CameraInfo::UniquePtr)>& pub_fn,
      mjvScene* scn,
      mjvOption* opt,
      mjrContext* con,
      mjData* rdata);
  void render_camera_depth(
      int cam_id,
      const std::string& frame_id,
      int width,
      int height,
      float quad_noise_coeff,
      float min_range_m,
      float max_range_m,
      const builtin_interfaces::msg::Time& stamp,
      const std::function<void(sensor_msgs::msg::Image::UniquePtr, sensor_msgs::msg::CameraInfo::UniquePtr)>& pub_fn,
      mjvScene* scn,
      mjvOption* opt,
      mjrContext* con,
      mjData* rdata);
  sensor_msgs::msg::CameraInfo::UniquePtr make_camera_info(
      int cam_id, const std::string& frame_id, int width, int height,
      const builtin_interfaces::msg::Time& stamp) const;

  const mjModel* model_{nullptr};
  double render_hz_{15.0};
  CameraPublishCallbacks cbs_;

  int cam_bird_rgb_{-1};
  int cam_bird_depth_{-1};
  int cam_dog_rgb_{-1};
  int cam_dog_depth_{-1};

  std::mutex state_mutex_;
  std::vector<mjtNum> shared_qpos_;
  double shared_time_{0.0};
  bool has_state_{false};

  std::atomic<bool> running_{false};
  std::thread thread_;

  // Scratch buffers owned exclusively by render thread.
  std::vector<unsigned char> rgb_scratch_;
  std::vector<float> depth_scratch_;
};

}  // namespace dog_bird_sim
