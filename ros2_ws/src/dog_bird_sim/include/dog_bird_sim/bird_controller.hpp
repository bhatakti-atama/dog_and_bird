#pragma once

#include <array>
#include <random>

#include <mujoco/mujoco.h>

namespace dog_bird_sim {

struct BirdVelCmd {
  double vx{0.0};        // world-frame x velocity (m/s)
  double vy{0.0};        // world-frame y velocity (m/s)
  double vz{0.0};        // world-frame z velocity (m/s)
  double yaw_rate{0.0};  // yaw rate (rad/s)
};

struct BirdPose {
  std::array<double, 3> pos{0.0, 0.0, 0.0};
  std::array<double, 4> quat{1.0, 0.0, 0.0, 0.0};  // w, x, y, z
  std::array<double, 3> lin_vel{0.0, 0.0, 0.0};
  std::array<double, 3> ang_vel{0.0, 0.0, 0.0};
};

/// 200 Hz cascaded PID rotor controller + simulated VIO drift noise for Skydio X2.
class BirdController {
 public:
  explicit BirdController(uint64_t seed = 42);

  /// Bind to bird/base_link and bird/thrust1..4 in the compiled MuJoCo model.
  void bind(const mjModel* model, const std::string& prefix = "bird/");

  /// Reset Bird pose to (x, y, z, yaw), zero velocities, and reset VIO drift.
  void reset(const mjModel* model, mjData* data, double x, double y, double z, double yaw = 0.0);

  /// Compute 4 rotor thrusts in [0, 13] N for the given world-frame velocity command and write to data->ctrl.
  std::array<double, 4> step(const mjModel* model, mjData* data, const BirdVelCmd& cmd, double dt);

  /// Ground-truth Bird pose.
  BirdPose ground_truth_pose(const mjData* data) const;

  /// Ground-truth pose + simulated VIO drift noise (random walk ~2-3 cm over 60 s).
  BirdPose noisy_odom_pose(const mjData* data) const;

  bool is_bound() const { return base_body_id_ >= 0; }

 private:
  int base_body_id_{-1};
  int qpos_adr_{-1};
  int dof_adr_{-1};
  std::array<int, 4> act_ids_{-1, -1, -1, -1};

  double vz_int_{0.0};
  std::array<double, 3> drift_pos_{0.0, 0.0, 0.0};
  double drift_yaw_{0.0};
  std::mt19937_64 rng_;
  std::normal_distribution<double> normal_{0.0, 1.0};
};

}  // namespace dog_bird_sim
