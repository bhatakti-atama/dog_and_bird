#include <gtest/gtest.h>

#include <array>
#include <cmath>

#include "dog_bird_sim/policy_runner.hpp"

namespace {

using dog_bird_sim::Sim2RealPerturbConfig;

TEST(Sim2RealPerturbTest, DefaultConfigIsNoOp) {
  Sim2RealPerturbConfig cfg;
  EXPECT_FALSE(cfg.enabled);
  EXPECT_EQ(cfg.actuator_delay_steps, 0);
  EXPECT_DOUBLE_EQ(cfg.torque_scale, 1.0);
  EXPECT_DOUBLE_EQ(cfg.friction_scale, 1.0);

  dog_bird_sim::ActionDelayBuffer buf;
  buf.reset(0);
  std::array<double, 12> a0{};
  a0.fill(0.5);
  auto out = buf.push_and_pop(a0);
  for (int i = 0; i < 12; ++i) {
    EXPECT_DOUBLE_EQ(out[i], 0.5);
  }
}

TEST(Sim2RealPerturbTest, OneTickDelayMatchesPythonRingBuffer) {
  dog_bird_sim::ActionDelayBuffer buf;
  buf.reset(1);

  std::array<double, 12> a0{}, a1{}, a2{};
  a0.fill(0.25);
  a1.fill(-0.50);
  a2.fill(0.75);

  // Step 0 executes neutral (zeros); step 1 executes a0; step 2 executes a1.
  auto e0 = buf.push_and_pop(a0);
  auto e1 = buf.push_and_pop(a1);
  auto e2 = buf.push_and_pop(a2);
  for (int i = 0; i < 12; ++i) {
    EXPECT_DOUBLE_EQ(e0[i], 0.0);
    EXPECT_DOUBLE_EQ(e1[i], 0.25);
    EXPECT_DOUBLE_EQ(e2[i], -0.50);
  }
}

TEST(Sim2RealPerturbTest, TorqueScaleRespectsEffortCeiling) {
  const double effort_lim = 23.5;
  EXPECT_DOUBLE_EQ(dog_bird_sim::apply_torque_scale(20.0, 0.90, effort_lim), 18.0);
  // 1.10x scaling clamps to hardware effort limit (Stop Point #1).
  EXPECT_DOUBLE_EQ(dog_bird_sim::apply_torque_scale(23.0, 1.10, effort_lim), 23.5);
  EXPECT_DOUBLE_EQ(dog_bird_sim::apply_torque_scale(-23.0, 1.10, effort_lim), -23.5);
}

}  // namespace
