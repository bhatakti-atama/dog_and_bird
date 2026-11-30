#include "dog_bird_sim/robot_config.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#include <yaml-cpp/yaml.h>

namespace dog_bird_sim {

namespace {
constexpr double kDegToRad = M_PI / 180.0;
const std::vector<std::string> kRequiredGroups = {"hip", "thigh_front", "thigh_rear", "calf"};
}  // namespace

std::optional<std::string> group_for_joint(const std::string& joint_name) {
  std::string name = joint_name;
  const std::string prefix = "dog/";
  if (name.rfind(prefix, 0) == 0) {
    name = name.substr(prefix.size());
  }
  const auto underscore = name.find('_');
  if (underscore != 2) {
    return std::nullopt;
  }
  const char fb = name[0];
  const char lr = name[1];
  if ((fb != 'F' && fb != 'R') || (lr != 'L' && lr != 'R')) {
    return std::nullopt;
  }
  const std::string rest = name.substr(3);
  if (rest.rfind("hip", 0) == 0) return "hip";
  if (rest.rfind("thigh", 0) == 0) return (fb == 'F') ? "thigh_front" : "thigh_rear";
  if (rest.rfind("calf", 0) == 0) return "calf";
  return std::nullopt;
}

RobotConfig load_robot_config(const std::string& yaml_path) {
  YAML::Node root = YAML::LoadFile(yaml_path);
  RobotConfig cfg;
  cfg.name = root["name"].as<std::string>();
  cfg.model_xml = root["model_xml"].as<std::string>();
  cfg.mass_kg = root["mass_kg"].as<double>();

  YAML::Node joints = root["joints"];
  if (!joints || !joints.IsMap()) {
    throw std::runtime_error("robot config missing 'joints' map: " + yaml_path);
  }
  for (const auto& group : kRequiredGroups) {
    YAML::Node g = joints[group];
    if (!g || !g.IsMap()) {
      throw std::runtime_error("robot config missing joint group: " + group);
    }
    JointLimits lim;
    lim.torque_nm = g["torque_nm"].as<double>();
    if (lim.torque_nm <= 0.0) {
      throw std::runtime_error("joint group '" + group + "': torque_nm must be positive");
    }
    auto range = g["range_deg"];
    if (!range || !range.IsSequence() || range.size() != 2) {
      throw std::runtime_error("joint group '" + group + "': range_deg must have 2 elements");
    }
    lim.range_min_deg = range[0].as<double>();
    lim.range_max_deg = range[1].as<double>();
    if (lim.range_min_deg >= lim.range_max_deg) {
      throw std::runtime_error("joint group '" + group + "': empty range_deg");
    }
    if (!g["velocity_rad_s"]) {
      throw std::runtime_error("joint group '" + group + "': velocity_rad_s is missing");
    }
    lim.velocity_rad_s = g["velocity_rad_s"].as<double>();
    if (lim.velocity_rad_s <= 0.0) {
      throw std::runtime_error("joint group '" + group + "': velocity_rad_s must be positive");
    }
    cfg.joints[group] = lim;
  }
  return cfg;
}

void validate_model_limits(const mjModel* model, const RobotConfig& cfg, const std::string& prefix) {
  int checked = 0;
  for (int j = 0; j < model->njnt; ++j) {
    if (model->jnt_type[j] != mjJNT_HINGE) continue;
    const char* raw_name = mj_id2name(model, mjOBJ_JOINT, j);
    if (!raw_name) continue;
    std::string jname(raw_name);
    if (!prefix.empty() && jname.rfind(prefix, 0) != 0) continue;

    auto group = group_for_joint(jname);
    if (!group.has_value()) continue;
    const auto& lim = cfg.joints.at(*group);
    const double lo_rad = lim.range_min_deg * kDegToRad;
    const double hi_rad = lim.range_max_deg * kDegToRad;
    const double m_lo = model->jnt_range[2 * j + 0];
    const double m_hi = model->jnt_range[2 * j + 1];
    if (m_lo < lo_rad - 1e-6 || m_hi > hi_rad + 1e-6) {
      throw std::runtime_error(
          "STOP POINT: model joint '" + jname + "' range [" + std::to_string(m_lo) + ", " +
          std::to_string(m_hi) + "] exceeds config/robots/go2_edu.yaml [" +
          std::to_string(lo_rad) + ", " + std::to_string(hi_rad) + "]");
    }
    ++checked;
  }
  if (checked != 12) {
    throw std::runtime_error("Expected 12 Go2 hinge joints with prefix '" + prefix + "', found " + std::to_string(checked));
  }
}

}  // namespace dog_bird_sim
