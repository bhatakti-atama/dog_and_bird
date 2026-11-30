#pragma once

#include <array>
#include <map>
#include <optional>
#include <string>

#include <mujoco/mujoco.h>

namespace dog_bird_sim {

struct JointLimits {
  double torque_nm{0.0};
  double range_min_deg{0.0};
  double range_max_deg{0.0};
  double velocity_rad_s{0.0};
};

struct RobotConfig {
  std::string name;
  std::string model_xml;
  double mass_kg{0.0};
  std::map<std::string, JointLimits> joints;  // hip, thigh_front, thigh_rear, calf
};

/// Map a Go2 joint name (with or without "dog/" prefix) to its config group, or std::nullopt.
std::optional<std::string> group_for_joint(const std::string& joint_name);

/// Load and validate config/robots/go2_edu.yaml. Throws std::runtime_error on invalid/missing limits.
RobotConfig load_robot_config(const std::string& yaml_path);

/// Enforce that every Go2 hinge joint in `model` stays within `cfg` joint ranges. Throws on violation.
void validate_model_limits(const mjModel* model, const RobotConfig& cfg, const std::string& prefix = "dog/");

}  // namespace dog_bird_sim
