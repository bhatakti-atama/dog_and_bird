#include <gtest/gtest.h>
#include <mujoco/mujoco.h>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "dog_bird_sim/bird_controller.hpp"
#include "dog_bird_sim/policy_runner.hpp"
#include "dog_bird_sim/robot_config.hpp"

using namespace dog_bird_sim;

namespace {
const std::string kRepoRoot = DOGBIRD_REPO_ROOT;
const std::string kConfigYaml = kRepoRoot + "/config/robots/go2_edu.yaml";
const std::string kSceneXml = kRepoRoot + "/ros2_ws/src/dog_bird_sim/scenes/stage1_gap_050.xml";

std::string dogbird_data() {
  const char* env = std::getenv("DOGBIRD_DATA");
  if (env && *env) return std::string(env);
  const char* home = std::getenv("HOME");
  return std::string(home ? home : "") + "/dogbird_data";
}
}  // namespace

TEST(CppVsPythonParityTest, test_cpp_vs_python_jump_parity) {
  const std::string jump_onnx =
      dogbird_data() + "/logs/rsl_rl/go2_stand_jump/gap_v4/2026-11-29_18-23-24_seg0/policy.onnx";
  if (!std::filesystem::exists(jump_onnx)) {
    GTEST_SKIP() << "Jump ONNX not found at " << jump_onnx;
  }

  auto cfg = load_robot_config(kConfigYaml);
  char err[512] = {0};
  mjModel* m = mj_loadXML(kSceneXml.c_str(), nullptr, err, sizeof(err));
  ASSERT_NE(m, nullptr) << err;
  m->opt.timestep = 0.005;
  mjData* d = mj_makeData(m);

  PolicyRunner runner;
  runner.bind(m, cfg, "dog/");
  runner.load_policies("", jump_onnx);
  BirdController bird(42);
  bird.bind(m, "bird/");

  // Stage 1 scene has takeoff_length = 4.0 m, gap = 0.50 m (far edge x = 4.50 m), drop = 0.15 m.
  // Spawn Dog 0.30 m before near edge (x = 3.70, y = 2.0), target 0.45 m past far edge (x = 4.95, y = 2.0, z = -0.15).
  runner.reset(m, d, 3.70, 2.0, runner.stand_z(), 0.0);
  bird.reset(m, d, 4.0, 1.0, 2.5, 0.0);
  mj_forward(m, d);

  // Build an oracle GridMap of the Stage 1 scene (takeoff x<=4.0 z=0, gap 4.0<x<4.5 z=-2, landing x>=4.5 z=-0.15).
  grid_map_msgs::msg::GridMap gmap;
  gmap.info.resolution = 0.05;
  gmap.info.length_x = 10.0;
  gmap.info.length_y = 6.0;
  gmap.info.pose.position.x = 4.5;
  gmap.info.pose.position.y = 2.0;
  gmap.layers = {"elevation", "variance"};
  const int rows = 200;
  const int cols = 120;
  std_msgs::msg::Float32MultiArray elev, var;
  elev.layout.dim.resize(2);
  elev.layout.dim[0].label = "column_index";
  elev.layout.dim[0].size = cols;
  elev.layout.dim[1].label = "row_index";
  elev.layout.dim[1].size = rows;
  elev.data.resize(rows * cols);
  var.layout = elev.layout;
  var.data.assign(rows * cols, 0.0f);
  for (int c = 0; c < cols; ++c) {
    for (int r = 0; r < rows; ++r) {
      const double wx = (gmap.info.pose.position.x + 0.5 * gmap.info.length_x) - (r + 0.5) * gmap.info.resolution;
      float z = -2.0f;
      if (wx <= 4.0) z = 0.0f;
      else if (wx >= 4.5) z = -0.15f;
      elev.data[c * rows + r] = z;
    }
  }
  gmap.data = {elev, var};
  runner.set_frozen_map(gmap);

  JumpTarget target;
  target.x = 4.95;
  target.y = 2.0;
  target.z = -0.15;
  target.yaw = 0.0;
  target.hold_time_s = 0.5;
  runner.trigger_jump(target);

  // Run 150 control steps (3.0 s) using frozen GridMap.
  for (int step = 0; step < 150; ++step) {
    runner.compute_control_step(m, d, false);
    for (int sub = 0; sub < 4; ++sub) {
      runner.apply_dc_motors(m, d);
      bird.step(m, d, {0.0, 0.0, 0.0, 0.0}, 0.005);
      mj_step(m, d);
      runner.check_contacts(m, d);
    }
    mj_forward(m, d);
  }

  const int rq = runner.root_qpos_adr();
  const double fx = d->qpos[rq + 0];
  const double fy = d->qpos[rq + 1];
  const double fz = d->qpos[rq + 2];
  const double upright = d->xmat[9 * runner.base_body_id() + 8];
  const double err_xy = std::hypot(fx - target.x, fy - target.y);

  EXPECT_FALSE(runner.had_failure_contact()) << "Trunk or knee touched terrain during C++ jump!";
  EXPECT_GT(fx, 4.55) << "Dog did not clear the 0.50 m gap! final x=" << fx;
  EXPECT_LT(err_xy, 0.15) << "Dog landed too far from target: err=" << err_xy;
  EXPECT_GT(upright, 0.85) << "Dog not upright after landing! upright=" << upright;
  EXPECT_GT(fz, -0.05) << "Dog fell below landing! final z=" << fz;

  // Cross-check frozen GridMap vs direct MuJoCo ray-cast path (sim2sim.py parity < 2 cm).
  runner.reset(m, d, 3.70, 2.0, runner.stand_z(), 0.0);
  bird.reset(m, d, 4.0, 1.0, 2.5, 0.0);
  mj_forward(m, d);
  runner.trigger_jump(target);
  for (int step = 0; step < 150; ++step) {
    runner.compute_control_step(m, d, true);
    for (int sub = 0; sub < 4; ++sub) {
      runner.apply_dc_motors(m, d);
      bird.step(m, d, {0.0, 0.0, 0.0, 0.0}, 0.005);
      mj_step(m, d);
      runner.check_contacts(m, d);
    }
    mj_forward(m, d);
  }
  const double ray_err = std::hypot(d->qpos[rq + 0] - fx, d->qpos[rq + 1] - fy);
  EXPECT_LT(ray_err, 0.02) << "Frozen GridMap diverged from ray-cast parity by " << ray_err << " m";

  mj_deleteData(d);
  mj_deleteModel(m);
}

TEST(CppVsPythonParityTest, test_stage2_scene_jump_clears_gap_and_occluder) {
  const std::string jump_onnx =
      dogbird_data() + "/logs/rsl_rl/go2_stand_jump/gap_v4/2026-11-29_18-23-24_seg0/policy.onnx";
  const std::string stage2_xml = kRepoRoot + "/ros2_ws/src/dog_bird_sim/scenes/stage2_gap_050.xml";
  if (!std::filesystem::exists(jump_onnx) || !std::filesystem::exists(stage2_xml)) {
    GTEST_SKIP() << "Jump ONNX or stage2_gap_050.xml not found";
  }

  auto cfg = load_robot_config(kConfigYaml);
  char err[512] = {0};
  mjModel* m = mj_loadXML(stage2_xml.c_str(), nullptr, err, sizeof(err));
  ASSERT_NE(m, nullptr) << err;
  m->opt.timestep = 0.005;
  mjData* d = mj_makeData(m);

  PolicyRunner runner;
  runner.bind(m, cfg, "dog/");
  runner.load_policies("", jump_onnx);
  BirdController bird(42);
  bird.bind(m, "bird/");

  runner.reset(m, d, 3.70, 2.0, runner.stand_z(), 0.0);
  bird.reset(m, d, 4.0, 1.0, 2.5, 0.0);
  mj_forward(m, d);

  JumpTarget target;
  target.x = 4.95;
  target.y = 2.0;
  target.z = -0.15;
  target.yaw = 0.0;
  target.hold_time_s = 0.5;
  runner.trigger_jump(target);

  for (int step = 0; step < 150; ++step) {
    runner.compute_control_step(m, d, true);
    for (int sub = 0; sub < 4; ++sub) {
      runner.apply_dc_motors(m, d);
      bird.step(m, d, {0.0, 0.0, 0.0, 0.0}, 0.005);
      mj_step(m, d);
      runner.check_contacts(m, d);
    }
    mj_forward(m, d);
  }

  const int rq = runner.root_qpos_adr();
  const double fx = d->qpos[rq + 0];
  const double fy = d->qpos[rq + 1];
  const double fz = d->qpos[rq + 2];
  const double upright = d->xmat[9 * runner.base_body_id() + 8];
  const double err_xy = std::hypot(fx - target.x, fy - target.y);

  EXPECT_FALSE(runner.had_failure_contact()) << "Trunk or knee touched terrain on stage2_gap_050! final=(" << fx << "," << fy << "," << fz << ")";
  EXPECT_GT(fx, 4.55) << "Dog did not clear stage2 gap! final x=" << fx;
  EXPECT_LT(err_xy, 0.15) << "Dog landed too far from target: err=" << err_xy;
  EXPECT_GT(upright, 0.85) << "Dog not upright after landing! upright=" << upright;

  mj_deleteData(d);
  mj_deleteModel(m);
}
