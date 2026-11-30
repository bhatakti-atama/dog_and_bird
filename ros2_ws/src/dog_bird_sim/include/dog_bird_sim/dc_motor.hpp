#pragma once

#include <algorithm>

namespace dog_bird_sim {

/// Exact C++ equivalent of training/dogbird_training/sim2sim.py:dc_motor_torque
/// (flat-top FOC/PMSM curve: full effort_limit up to 50% velocity_limit when saturation_effort = 2 * effort_limit).
inline double dc_motor_torque(
    double q,
    double qd,
    double q_target,
    double kp,
    double kd,
    double effort_limit,
    double velocity_limit,
    double saturation_effort) {
  const double torque = kp * (q_target - q) - kd * qd;
  const double vel_at_lim = velocity_limit * (1.0 + effort_limit / saturation_effort);
  const double vel_clipped = std::clamp(qd, -vel_at_lim, vel_at_lim);
  const double top = std::min(saturation_effort * (1.0 - vel_clipped / velocity_limit), effort_limit);
  const double bottom = std::max(saturation_effort * (-1.0 - vel_clipped / velocity_limit), -effort_limit);
  return std::clamp(torque, bottom, top);
}

}  // namespace dog_bird_sim
