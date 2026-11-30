#include <gtest/gtest.h>
#include <mujoco/mujoco.h>
#include <stdexcept>
#include <string>

#include "dog_bird_sim/robot_config.hpp"

using namespace dog_bird_sim;

namespace {
const std::string kRepoRoot = DOGBIRD_REPO_ROOT;
const std::string kConfigYaml = kRepoRoot + "/config/robots/go2_edu.yaml";
const std::string kSceneXml = kRepoRoot + "/ros2_ws/src/dog_bird_sim/scenes/stage1_gap_050.xml";
}  // namespace

TEST(RobotConfigTest, LoadsThighFrontAndRearAndLimits) {
  auto cfg = load_robot_config(kConfigYaml);
  EXPECT_EQ(cfg.name, "go2_edu");
  EXPECT_DOUBLE_EQ(cfg.joints.at("hip").torque_nm, 23.5);
  EXPECT_DOUBLE_EQ(cfg.joints.at("thigh_front").torque_nm, 23.5);
  EXPECT_DOUBLE_EQ(cfg.joints.at("thigh_rear").torque_nm, 23.5);
  EXPECT_DOUBLE_EQ(cfg.joints.at("calf").torque_nm, 45.0);
  EXPECT_DOUBLE_EQ(cfg.joints.at("calf").velocity_rad_s, 15.70);
  EXPECT_LT(cfg.joints.at("thigh_front").range_min_deg, cfg.joints.at("thigh_rear").range_min_deg);
}

TEST(RobotConfigTest, test_robot_config_limits_enforced) {
  auto cfg = load_robot_config(kConfigYaml);
  char err[512] = {0};
  mjModel* m = mj_loadXML(kSceneXml.c_str(), nullptr, err, sizeof(err));
  ASSERT_NE(m, nullptr) << err;

  EXPECT_NO_THROW(validate_model_limits(m, cfg, "dog/"));

  // Artificially widen a hip joint beyond config: validator MUST reject it.
  int hip_jnt = mj_name2id(m, mjOBJ_JOINT, "dog/FL_hip_joint");
  ASSERT_GE(hip_jnt, 0);
  m->jnt_range[2 * hip_jnt + 1] = 2.0;  // 114 deg > 60 deg
  EXPECT_THROW(validate_model_limits(m, cfg, "dog/"), std::runtime_error);

  mj_deleteModel(m);
}
