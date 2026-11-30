#include "dog_bird_sim/lidar_l1.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace dog_bird_sim {

namespace {
constexpr double kMinRangeM = 0.05;
constexpr double kMaxRangeM = 20.0;
constexpr double kGoldenRatio = 1.6180339887498948482;
constexpr double kTwoPi = 2.0 * M_PI;
}  // namespace

void mj_cam_quat_to_ros_optical_quat(const double mj_quat[4], double ros_quat[4]) {
  // q_ros = q_mj * q_rx180, where q_rx180 = (w=0, x=1, y=0, z=0).
  // (w, x, y, z) * (0, 1, 0, 0) = (-x, w, z, -y)
  ros_quat[0] = -mj_quat[1];
  ros_quat[1] =  mj_quat[0];
  ros_quat[2] =  mj_quat[3];
  ros_quat[3] = -mj_quat[2];
}

LidarL1Scanner::LidarL1Scanner(const mjModel* model,
                               double scan_hz,
                               PublishCallback pub_cb,
                               int rays_per_scan,
                               double noise_std_m,
                               uint32_t seed)
    : model_(model),
      scan_hz_(scan_hz),
      pub_cb_(std::move(pub_cb)),
      rays_per_scan_(rays_per_scan),
      noise_std_m_(noise_std_m),
      rng_(seed) {
  lidar_site_id_ = mj_name2id(model_, mjOBJ_SITE, "dog/lidar_l1");
  dog_base_body_id_ = mj_name2id(model_, mjOBJ_BODY, "dog/base_link");
  shared_qpos_.resize(model_->nq, 0.0);

  is_dog_body_.assign(static_cast<size_t>(model_->nbody), false);
  for (int b = 0; b < model_->nbody; ++b) {
    const char* name = mj_id2name(model_, mjOBJ_BODY, b);
    if (name && std::strncmp(name, "dog/", 4) == 0) {
      is_dog_body_[static_cast<size_t>(b)] = true;
    }
  }
}

LidarL1Scanner::~LidarL1Scanner() { stop(); }

void LidarL1Scanner::try_update_state(const mjData* src_data) {
  std::unique_lock<std::mutex> lock(state_mutex_, std::try_to_lock);
  if (!lock.owns_lock()) return;
  std::memcpy(shared_qpos_.data(), src_data->qpos, static_cast<size_t>(model_->nq) * sizeof(mjtNum));
  shared_time_ = src_data->time;
  has_state_ = true;
}

void LidarL1Scanner::start() {
  if (running_.exchange(true)) return;
  thread_ = std::thread(&LidarL1Scanner::scan_loop, this);
}

void LidarL1Scanner::stop() {
  running_.store(false);
  if (thread_.joinable()) thread_.join();
}

std::vector<LidarPoint> LidarL1Scanner::scan_once(const mjData* data, double noise_std_override) {
  std::vector<LidarPoint> pts;
  if (lidar_site_id_ < 0 || !data) return pts;
  pts.reserve(static_cast<size_t>(rays_per_scan_));

  const mjtNum* pos = &data->site_xpos[3 * lidar_site_id_];
  const mjtNum* R = &data->site_xmat[9 * lidar_site_id_];
  const mjtByte geomgroup[6] = {1, 1, 1, 0, 0, 0};

  const double sigma = (noise_std_override >= 0.0) ? noise_std_override : noise_std_m_;
  std::normal_distribution<double> noise_dist(0.0, (sigma > 0.0) ? sigma : 1.0);

  // Non-repeating Fibonacci-hemisphere pattern with golden-angle phase advance per scan.
  const double az_offset = std::fmod(static_cast<double>(scan_index_) * kTwoPi / kGoldenRatio, kTwoPi);
  const double el_jitter = std::fmod(static_cast<double>(scan_index_) * 0.38196601125, 1.0);
  ++scan_index_;

  for (int i = 0; i < rays_per_scan_; ++i) {
    // Uniform hemisphere sampling in local +Z (elevation in [0, pi/2], azimuth in [0, 2*pi)).
    const double u = (static_cast<double>(i) + el_jitter) / static_cast<double>(rays_per_scan_);
    const double sin_el = std::clamp(u, 0.0, 1.0);
    const double cos_el = std::sqrt(std::max(0.0, 1.0 - sin_el * sin_el));
    const double az = std::fmod(az_offset + static_cast<double>(i) * kTwoPi / kGoldenRatio, kTwoPi);

    const double lx = cos_el * std::cos(az);
    const double ly = cos_el * std::sin(az);
    const double lz = sin_el;

    mjtNum dir_world[3] = {
        R[0] * lx + R[1] * ly + R[2] * lz,
        R[3] * lx + R[4] * ly + R[5] * lz,
        R[6] * lx + R[7] * ly + R[8] * lz,
    };

    int geomid = -1;
    const mjtNum dist = mj_ray(model_, data, pos, dir_world, geomgroup, 1, dog_base_body_id_, &geomid, nullptr);
    if (dist < kMinRangeM || dist > kMaxRangeM || geomid < 0) continue;

    const int body_id = model_->geom_bodyid[geomid];
    if (body_id >= 0 && body_id < static_cast<int>(is_dog_body_.size()) &&
        is_dog_body_[static_cast<size_t>(body_id)]) {
      continue;
    }

    double noisy_dist = static_cast<double>(dist);
    if (sigma > 0.0) {
      noisy_dist = std::clamp(noisy_dist + noise_dist(rng_), kMinRangeM, kMaxRangeM);
    }
    pts.push_back(LidarPoint{
        static_cast<float>(noisy_dist * lx),
        static_cast<float>(noisy_dist * ly),
        static_cast<float>(noisy_dist * lz),
    });
  }
  return pts;
}

sensor_msgs::msg::PointCloud2::UniquePtr LidarL1Scanner::to_pointcloud2(
    const std::vector<LidarPoint>& pts,
    const std::string& frame_id,
    const builtin_interfaces::msg::Time& stamp) {
  auto msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
  msg->header.stamp = stamp;
  msg->header.frame_id = frame_id;
  msg->height = 1;
  msg->width = static_cast<uint32_t>(pts.size());
  msg->is_bigendian = false;
  msg->is_dense = true;
  msg->point_step = 12;  // 3 * float32
  msg->row_step = msg->point_step * msg->width;

  msg->fields.resize(3);
  const char* names[3] = {"x", "y", "z"};
  for (int i = 0; i < 3; ++i) {
    msg->fields[i].name = names[i];
    msg->fields[i].offset = static_cast<uint32_t>(i * 4);
    msg->fields[i].datatype = sensor_msgs::msg::PointField::FLOAT32;
    msg->fields[i].count = 1;
  }

  msg->data.resize(static_cast<size_t>(msg->row_step));
  if (!pts.empty()) {
    std::memcpy(msg->data.data(), pts.data(), msg->data.size());
  }
  return msg;
}

void LidarL1Scanner::scan_loop() {
  mjData* sdata = mj_makeData(model_);
  const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, scan_hz_));

  while (running_.load()) {
    const auto t0 = std::chrono::steady_clock::now();
    double sim_t = 0.0;
    bool ready = false;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (has_state_) {
        std::memcpy(sdata->qpos, shared_qpos_.data(), static_cast<size_t>(model_->nq) * sizeof(mjtNum));
        sim_t = shared_time_;
        ready = true;
      }
    }
    if (ready && pub_cb_) {
      mj_kinematics(model_, sdata);
      builtin_interfaces::msg::Time stamp;
      stamp.sec = static_cast<int32_t>(std::floor(sim_t));
      stamp.nanosec = static_cast<uint32_t>((sim_t - stamp.sec) * 1e9);
      auto pts = scan_once(sdata);
      pub_cb_(to_pointcloud2(pts, "dog/lidar_l1", stamp));
    }

    const auto elapsed = std::chrono::steady_clock::now() - t0;
    if (elapsed < period) {
      std::this_thread::sleep_for(period - elapsed);
    }
  }
  mj_deleteData(sdata);
}

}  // namespace dog_bird_sim
