#include "dog_bird_perception/go2_kinematics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace dog_bird_perception {

namespace {
// Exact Go2 dimensions from training/third_party/unitree_rl_mjlab/src/assets/robots/unitree_go2/xmls/go2.xml
constexpr double kHipX = 0.1934;
constexpr double kHipY = 0.0465;
constexpr double kThighY = 0.0955;
constexpr double kThighLen = 0.213;
constexpr double kCalfLen = 0.213;
constexpr double kFootRadius = 0.022;
}  // namespace

std::array<double, 9> quat_to_rotmat(double w, double x, double y, double z) {
  const double n = std::sqrt(w * w + x * x + y * y + z * z);
  if (n > 1e-12) {
    w /= n; x /= n; y /= n; z /= n;
  }
  return {
      1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),
      2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
      2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y),
  };
}

FootKinematics compute_go2_foot_fk(
    LegId leg, double q_hip, double q_thigh, double q_calf,
    double qd_hip, double qd_thigh, double qd_calf) {
  const double sx = (leg == LegId::FL || leg == LegId::FR) ? 1.0 : -1.0;
  const double sy = (leg == LegId::FL || leg == LegId::RL) ? 1.0 : -1.0;

  const double hx = sx * kHipX;
  const double hy = sy * kHipY;
  const double d = sy * kThighY;

  const double c1 = std::cos(q_hip), s1 = std::sin(q_hip);
  const double c2 = std::cos(q_thigh), s2 = std::sin(q_thigh);
  const double c23 = std::cos(q_thigh + q_calf), s23 = std::sin(q_thigh + q_calf);

  // In hip frame (before hip roll rotation about +X):
  // Ry(q_thigh) * [0, 0, -L1]^T = [-L1 * sin(q_thigh), 0, -L1 * cos(q_thigh)]^T
  const double px_h = -kThighLen * s2 - kCalfLen * s23;
  const double py_h = d;
  const double pz_h = -kThighLen * c2 - kCalfLen * c23;

  // Apply hip roll Rx(q_hip) and translate by (hx, hy, 0):
  FootKinematics fk;
  fk.pos_b.x = hx + px_h;
  fk.pos_b.y = hy + c1 * py_h - s1 * pz_h;
  fk.pos_b.z =      s1 * py_h + c1 * pz_h;

  // Analytical time derivatives:
  const double qd23 = qd_thigh + qd_calf;
  const double dpx_h = -kThighLen * c2 * qd_thigh - kCalfLen * c23 * qd23;
  const double dpz_h =  kThighLen * s2 * qd_thigh + kCalfLen * s23 * qd23;

  fk.vel_b.x = dpx_h;
  fk.vel_b.y = (-s1 * py_h - c1 * pz_h) * qd_hip - s1 * dpz_h;
  fk.vel_b.z = ( c1 * py_h - s1 * pz_h) * qd_hip + c1 * dpz_h;
  return fk;
}

LegOdomEstimate estimate_body_vel_from_legs(
    const std::array<double, 12>& q,
    const std::array<double, 12>& qd,
    const Vec3& omega_b,
    const std::array<double, 9>& R_wb) {
  std::array<FootKinematics, 4> fks;
  std::array<double, 4> foot_z_rel{};
  double min_z = std::numeric_limits<double>::infinity();

  for (int i = 0; i < 4; ++i) {
    fks[i] = compute_go2_foot_fk(
        static_cast<LegId>(i),
        q[3 * i + 0], q[3 * i + 1], q[3 * i + 2],
        qd[3 * i + 0], qd[3 * i + 1], qd[3 * i + 2]);
    const auto& p = fks[i].pos_b;
    // Z component of R_wb * p (foot height relative to base in world Z).
    foot_z_rel[i] = R_wb[6] * p.x + R_wb[7] * p.y + R_wb[8] * p.z;
    min_z = std::min(min_z, foot_z_rel[i]);
  }

  LegOdomEstimate est;
  double sum_vx = 0.0, sum_vy = 0.0, sum_vz = 0.0, sum_h = 0.0;
  for (int i = 0; i < 4; ++i) {
    // Stance heuristic (no EDU foot-force sensors required): feet within 3.5 cm of lowest foot.
    if (foot_z_rel[i] <= min_z + 0.035) {
      const auto& p = fks[i].pos_b;
      const auto& v = fks[i].vel_b;
      // v_foot_total_b = v_base_b + omega_b x p + v_fk_b = 0  =>  v_base_b = -(v_fk_b + omega_b x p)
      const double wx_p_x = omega_b.y * p.z - omega_b.z * p.y;
      const double wx_p_y = omega_b.z * p.x - omega_b.x * p.z;
      const double wx_p_z = omega_b.x * p.y - omega_b.y * p.x;
      sum_vx += -(v.x + wx_p_x);
      sum_vy += -(v.y + wx_p_y);
      sum_vz += -(v.z + wx_p_z);
      sum_h += -foot_z_rel[i] + kFootRadius;
      ++est.num_stance;
    }
  }

  if (est.num_stance > 0) {
    const double inv = 1.0 / static_cast<double>(est.num_stance);
    est.vel_b.x = sum_vx * inv;
    est.vel_b.y = sum_vy * inv;
    est.vel_b.z = sum_vz * inv;
    est.height_m = sum_h * inv;
  }
  return est;
}

}  // namespace dog_bird_perception
