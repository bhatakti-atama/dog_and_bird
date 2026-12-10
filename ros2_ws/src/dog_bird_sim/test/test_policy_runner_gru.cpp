#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <string>

#include <gtest/gtest.h>
#include <mujoco/mujoco.h>

#include "dog_bird_sim/policy_runner.hpp"
#include "dog_bird_sim/robot_config.hpp"

namespace fs = std::filesystem;

namespace {

std::string find_gru_onnx_path() {
  const char* data_env = std::getenv("DOGBIRD_DATA");
  const char* home_env = std::getenv("HOME");
  fs::path data_root = data_env ? fs::path(data_env) : (home_env ? fs::path(home_env) / "dogbird_data" : fs::path());
  fs::path prod = data_root / "logs/rsl_rl/go2_unified_parkour/unified_parkour_v1/policy.onnx";
  if (fs::is_regular_file(prod)) {
    return prod.string();
  }
  fs::path smoke = fs::path(DOGBIRD_REPO_ROOT) / ".agents/runs/plan-10b-unified-rma-go2x/dagger_smoke/policy.onnx";
  if (fs::is_regular_file(smoke)) {
    return smoke.string();
  }
  return "";
}

}  // namespace

TEST(PolicyRunnerGruTest, test_gru_step_latency_under_1_5ms) {
  const std::string onnx_path = find_gru_onnx_path();
  if (onnx_path.empty()) {
    GTEST_SKIP() << "No CNN+GRU ONNX policy found (run distill_dagger.py first)";
  }

  const fs::path repo(DOGBIRD_REPO_ROOT);
  const fs::path scene_xml = repo / "ros2_ws/src/dog_bird_sim/scenes/stage1_gap_050.xml";
  const fs::path robot_yaml = repo / "config/robots/go2_edu.yaml";
  ASSERT_TRUE(fs::is_regular_file(scene_xml)) << scene_xml;

  char err[1024] = {0};
  mjModel* model = mj_loadXML(scene_xml.c_str(), nullptr, err, sizeof(err));
  ASSERT_NE(model, nullptr) << err;
  mjData* data = mj_makeData(model);

  auto cfg = dog_bird_sim::load_robot_config(robot_yaml.string());
  dog_bird_sim::PolicyRunner runner;
  runner.bind(model, cfg, "dog/");
  runner.load_policies("", onnx_path);
  EXPECT_TRUE(runner.is_jump_policy_recurrent());

  dog_bird_sim::JumpTarget tgt;
  tgt.x = 4.90;
  tgt.y = 2.0;
  tgt.z = -0.15;
  tgt.yaw = 0.0;
  tgt.hold_time_s = 0.1;

  // Deterministic hidden-state reset check across two identical 20-step rollouts.
  runner.reset(model, data, 3.70, 2.0, 0.34, 0.0);
  mj_forward(model, data);
  runner.trigger_jump(tgt);
  std::array<double, 12> act_run1{};
  for (int i = 0; i < 20; ++i) {
    runner.compute_control_step(model, data, /*use_raycast_fallback=*/true);
    for (int sub = 0; sub < 4; ++sub) {
      runner.apply_dc_motors(model, data);
      mj_step(model, data);
    }
    mj_forward(model, data);
  }
  act_run1 = runner.last_action();

  runner.reset(model, data, 3.70, 2.0, 0.34, 0.0);
  mj_forward(model, data);
  runner.trigger_jump(tgt);
  for (int i = 0; i < 20; ++i) {
    runner.compute_control_step(model, data, /*use_raycast_fallback=*/true);
    for (int sub = 0; sub < 4; ++sub) {
      runner.apply_dc_motors(model, data);
      mj_step(model, data);
    }
    mj_forward(model, data);
  }
  const auto act_run2 = runner.last_action();
  for (int i = 0; i < 12; ++i) {
    EXPECT_NEAR(act_run1[i], act_run2[i], 1e-6) << "Hidden state did not reset cleanly on joint " << i;
  }

  // Latency benchmark: 100 steps must average < 1.5 ms/step on CPU.
  constexpr int kBenchSteps = 100;
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kBenchSteps; ++i) {
    runner.compute_control_step(model, data, /*use_raycast_fallback=*/true);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double mean_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kBenchSteps);
  EXPECT_LT(mean_ms, 1.5) << "Mean CNN+GRU step latency " << mean_ms << " ms exceeded 1.5 ms budget";
  EXPECT_GT(runner.safety_telemetry().total_energy_j, 0.0);

  mj_deleteData(data);
  mj_deleteModel(model);
}
