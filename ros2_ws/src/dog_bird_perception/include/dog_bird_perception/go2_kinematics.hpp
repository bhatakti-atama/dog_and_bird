#pragma once

#include <array>
#include <cstdint>

namespace dog_bird_perception {

enum class LegId : int { FL = 0, FR = 1, RL = 2, RR = 3 };

struct Vec3 {
  double x{0.0};
  double y{0.0};
  double z{0.0};
};

struct FootKinematics {
  Vec3 pos_b;  // Foot center position in dog/base_link
  Vec3 vel_b;  // Foot center velocity in dog/base_link (from joint velocities only)
};

struct LegOdomEstimate {
  Vec3 vel_b;            // Estimated base linear velocity in dog/base_link
  double height_m{0.32}; // Estimated base height above stance feet
  int num_stance{0};
};

/// Exact Go2 forward kinematics + analytical velocity Jacobian (matches unitree_rl_mjlab go2.xml).
FootKinematics compute_go2_foot_fk(
    LegId leg, double q_hip, double q_thigh, double q_calf,
    double qd_hip, double qd_thigh, double qd_calf);

/// Estimate base linear velocity in body frame from 12 joint pos/vel + IMU angular velocity & orientation.
/// Joint order: [FL_hip, FL_thigh, FL_calf, FR_..., RL_..., RR_...].
/// R_wb is row-major 3x3 rotation matrix from dog/base_link to world.
LegOdomEstimate estimate_body_vel_from_legs(
    const std::array<double, 12>& q,
    const std::array<double, 12>& qd,
    const Vec3& omega_b,
    const std::array<double, 9>& R_wb);

/// Quaternion [w, x, y, z] -> row-major 3x3 rotation matrix.
std::array<double, 9> quat_to_rotmat(double w, double x, double y, double z);

}  // namespace dog_bird_perception
