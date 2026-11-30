#include "dog_bird_sim/bird_controller.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace dog_bird_sim {

namespace {
constexpr double kMassKg = 1.325;
constexpr double kGravity = 9.81;
constexpr double kHoverPerRotor = (kMassKg * kGravity) / 4.0;  // 3.2495625 N
constexpr double kMaxThrust = 13.0;
constexpr double kMaxTiltRad = 0.35;  // ~20 deg max roll/pitch
}  // namespace

BirdController::BirdController(uint64_t seed) : rng_(seed) {}

void BirdController::bind(const mjModel* model, const std::string& prefix) {
  base_body_id_ = mj_name2id(model, mjOBJ_BODY, (prefix + "base_link").c_str());
  if (base_body_id_ < 0) {
    throw std::runtime_error("BirdController: missing body " + prefix + "base_link");
  }
  const int jnt_id = model->body_jntadr[base_body_id_];
  if (jnt_id < 0 || model->jnt_type[jnt_id] != mjJNT_FREE) {
    throw std::runtime_error("BirdController: bird/base_link does not have a freejoint");
  }
  qpos_adr_ = model->jnt_qposadr[jnt_id];
  dof_adr_ = model->jnt_dofadr[jnt_id];

  for (int i = 0; i < 4; ++i) {
    const std::string aname = prefix + "thrust" + std::to_string(i + 1);
    act_ids_[i] = mj_name2id(model, mjOBJ_ACTUATOR, aname.c_str());
    if (act_ids_[i] < 0) {
      throw std::runtime_error("BirdController: missing actuator " + aname);
    }
  }
}

void BirdController::reset(const mjModel* model, mjData* data, double x, double y, double z, double yaw) {
  (void)model;
  if (!is_bound()) return;
  data->qpos[qpos_adr_ + 0] = x;
  data->qpos[qpos_adr_ + 1] = y;
  data->qpos[qpos_adr_ + 2] = z;
  data->qpos[qpos_adr_ + 3] = std::cos(0.5 * yaw);
  data->qpos[qpos_adr_ + 4] = 0.0;
  data->qpos[qpos_adr_ + 5] = 0.0;
  data->qpos[qpos_adr_ + 6] = std::sin(0.5 * yaw);
  for (int i = 0; i < 6; ++i) data->qvel[dof_adr_ + i] = 0.0;
  for (int i = 0; i < 4; ++i) data->ctrl[act_ids_[i]] = kHoverPerRotor;
  vz_int_ = 0.0;
  drift_pos_ = {0.0, 0.0, 0.0};
  drift_yaw_ = 0.0;
}

std::array<double, 4> BirdController::step(
    const mjModel* model, mjData* data, const BirdVelCmd& cmd, double dt) {
  (void)model;
  std::array<double, 4> thrusts{kHoverPerRotor, kHoverPerRotor, kHoverPerRotor, kHoverPerRotor};
  if (!is_bound()) return thrusts;

  // Extract current quaternion (w, x, y, z) -> ZYX Euler (roll, pitch, yaw).
  const double qw = data->qpos[qpos_adr_ + 3];
  const double qx = data->qpos[qpos_adr_ + 4];
  const double qy = data->qpos[qpos_adr_ + 5];
  const double qz = data->qpos[qpos_adr_ + 6];

  const double sinr_cosp = 2.0 * (qw * qx + qy * qz);
  const double cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy);
  const double roll = std::atan2(sinr_cosp, cosr_cosp);

  const double sinp = std::clamp(2.0 * (qw * qy - qz * qx), -1.0, 1.0);
  const double pitch = std::asin(sinp);

  const double siny_cosp = 2.0 * (qw * qz + qx * qy);
  const double cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
  const double yaw = std::atan2(siny_cosp, cosy_cosp);

  // World linear velocity and body angular velocity.
  const double vx = data->qvel[dof_adr_ + 0];
  const double vy = data->qvel[dof_adr_ + 1];
  const double vz = data->qvel[dof_adr_ + 2];
  const double wx = data->qvel[dof_adr_ + 3];
  const double wy = data->qvel[dof_adr_ + 4];
  const double wz = data->qvel[dof_adr_ + 5];

  // Outer velocity loop: desired world acceleration -> body-frame desired pitch & roll.
  const double ax_des = std::clamp(2.2 * (cmd.vx - vx), -3.5, 3.5);
  const double ay_des = std::clamp(2.2 * (cmd.vy - vy), -3.5, 3.5);
  const double c_y = std::cos(yaw);
  const double s_y = std::sin(yaw);
  const double ax_b = c_y * ax_des + s_y * ay_des;
  const double ay_b = -s_y * ax_des + c_y * ay_des;

  const double pitch_des = std::clamp(ax_b / kGravity, -kMaxTiltRad, kMaxTiltRad);
  const double roll_des = std::clamp(-ay_b / kGravity, -kMaxTiltRad, kMaxTiltRad);

  // Vertical thrust loop (PI on vz, tilt-compensated).
  const double vz_err = cmd.vz - vz;
  vz_int_ = std::clamp(vz_int_ + vz_err * dt, -1.5, 1.5);
  const double az_des = 6.0 * vz_err + 1.5 * vz_int_;
  const double cos_tilt = std::max(0.5, std::cos(roll) * std::cos(pitch));
  const double collective = (kMassKg * (kGravity + az_des)) / (4.0 * cos_tilt);

  // Inner attitude PD loop -> per-rotor delta thrusts (clamped so yaw/attitude never starve collective lift).
  const double roll_cmd = std::clamp(1.8 * (roll_des - roll) - 0.35 * wx, -1.5, 1.5);
  const double pitch_cmd = std::clamp(1.8 * (pitch_des - pitch) - 0.35 * wy, -1.5, 1.5);
  const double yaw_cmd = std::clamp(0.4 * (cmd.yaw_rate - wz), -0.6, 0.6);

  // Skydio X2 rotor geometry from x2.xml:
  //   thrust1: (-x, -y), yaw -
  //   thrust2: (-x, +y), yaw +
  //   thrust3: (+x, +y), yaw -
  //   thrust4: (+x, -y), yaw +
  thrusts[0] = std::clamp(collective - roll_cmd + pitch_cmd - yaw_cmd, 0.0, kMaxThrust);
  thrusts[1] = std::clamp(collective + roll_cmd + pitch_cmd + yaw_cmd, 0.0, kMaxThrust);
  thrusts[2] = std::clamp(collective + roll_cmd - pitch_cmd - yaw_cmd, 0.0, kMaxThrust);
  thrusts[3] = std::clamp(collective - roll_cmd - pitch_cmd + yaw_cmd, 0.0, kMaxThrust);

  for (int i = 0; i < 4; ++i) {
    data->ctrl[act_ids_[i]] = thrusts[i];
  }

  // Update simulated VIO drift noise (~0.002 m/sqrt(s) -> ~1.5-3 cm over 60 s).
  const double pos_sigma = 0.002 * std::sqrt(dt);
  const double yaw_sigma = 0.001 * std::sqrt(dt);
  for (int i = 0; i < 3; ++i) {
    drift_pos_[i] = std::clamp(drift_pos_[i] + pos_sigma * normal_(rng_), -0.05, 0.05);
  }
  drift_yaw_ = std::clamp(drift_yaw_ + yaw_sigma * normal_(rng_), -0.03, 0.03);

  return thrusts;
}

BirdPose BirdController::ground_truth_pose(const mjData* data) const {
  BirdPose p;
  if (!is_bound()) return p;
  for (int i = 0; i < 3; ++i) p.pos[i] = data->qpos[qpos_adr_ + i];
  for (int i = 0; i < 4; ++i) p.quat[i] = data->qpos[qpos_adr_ + 3 + i];
  for (int i = 0; i < 3; ++i) p.lin_vel[i] = data->qvel[dof_adr_ + i];
  for (int i = 0; i < 3; ++i) p.ang_vel[i] = data->qvel[dof_adr_ + 3 + i];
  return p;
}

BirdPose BirdController::noisy_odom_pose(const mjData* data) const {
  BirdPose p = ground_truth_pose(data);
  for (int i = 0; i < 3; ++i) p.pos[i] += drift_pos_[i];
  // Small yaw perturbation composed on the left.
  const double c = std::cos(0.5 * drift_yaw_);
  const double s = std::sin(0.5 * drift_yaw_);
  const double w = p.quat[0], x = p.quat[1], y = p.quat[2], z = p.quat[3];
  p.quat = {c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w};
  return p;
}

}  // namespace dog_bird_sim
