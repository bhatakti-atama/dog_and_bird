#include <gtest/gtest.h>
#include <mujoco/mujoco.h>
#include <cmath>
#include <string>

#include "dog_bird_sim/bird_controller.hpp"

using namespace dog_bird_sim;

namespace {
const std::string kSceneXml =
    std::string(DOGBIRD_REPO_ROOT) + "/ros2_ws/src/dog_bird_sim/scenes/stage1_gap_050.xml";
}  // namespace

TEST(BirdControllerTest, HoversStablyAndTracksVelocity) {
  char err[512] = {0};
  mjModel* m = mj_loadXML(kSceneXml.c_str(), nullptr, err, sizeof(err));
  ASSERT_NE(m, nullptr) << err;
  m->opt.timestep = 0.005;
  mjData* d = mj_makeData(m);

  BirdController bird(42);
  bird.bind(m, "bird/");
  bird.reset(m, d, 2.0, 2.0, 2.0, 0.0);
  mj_forward(m, d);

  // 1. Hover at z = 2.0 m for 2.0 s (400 steps)
  for (int i = 0; i < 400; ++i) {
    auto t = bird.step(m, d, {0.0, 0.0, 0.0, 0.0}, 0.005);
    for (double f : t) {
      ASSERT_GE(f, 0.0);
      ASSERT_LE(f, 13.0);
    }
    mj_step(m, d);
  }
  auto p_hover = bird.ground_truth_pose(d);
  EXPECT_NEAR(p_hover.pos[2], 2.0, 0.05);
  EXPECT_NEAR(p_hover.pos[0], 2.0, 0.05);

  // 2. Track vx = 0.5 m/s for 2.0 s (400 steps)
  for (int i = 0; i < 400; ++i) {
    bird.step(m, d, {0.5, 0.0, 0.0, 0.0}, 0.005);
    mj_step(m, d);
  }
  auto p_move = bird.ground_truth_pose(d);
  EXPECT_GT(p_move.pos[0], 2.6);
  EXPECT_NEAR(p_move.pos[2], 2.0, 0.10);

  // 3. Noisy odom stays close to GT (drift < 0.05 m)
  auto p_odom = bird.noisy_odom_pose(d);
  EXPECT_NEAR(p_odom.pos[0], p_move.pos[0], 0.06);

  mj_deleteData(d);
  mj_deleteModel(m);
}
