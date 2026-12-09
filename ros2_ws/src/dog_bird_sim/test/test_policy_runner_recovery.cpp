#include <gtest/gtest.h>

#include "dog_bird_sim/policy_runner.hpp"

using dog_bird_sim::DogMode;
using dog_bird_sim::PolicyRunner;

TEST(PolicyRunnerRecovery, EntersAfterHoldAndResistsBriefGlitch) {
  PolicyRunner runner;
  runner.set_fall_recovery_enabled(true);
  runner.set_mode(DogMode::WALK);

  // Brief 0.20 s tilt glitch (< 0.25 s) must NOT trigger FALL_RECOVERY
  for (int i = 0; i < 10; ++i) {
    EXPECT_FALSE(runner.update_fall_recovery_state(-0.20, 0.25, 0.02));
  }
  EXPECT_EQ(runner.mode(), DogMode::WALK);
  EXPECT_EQ(runner.recovery_count(), 0);

  // Upright reset clears the glitch timer
  EXPECT_FALSE(runner.update_fall_recovery_state(-0.98, 0.34, 0.02));

  // Sustained side-roll (proj_gz > -0.40) for 0.26 s (13 steps * 0.02 s) triggers FALL_RECOVERY
  for (int i = 0; i < 12; ++i) {
    EXPECT_FALSE(runner.update_fall_recovery_state(-0.10, 0.20, 0.02));
  }
  EXPECT_TRUE(runner.update_fall_recovery_state(-0.10, 0.20, 0.02));
  EXPECT_EQ(runner.mode(), DogMode::FALL_RECOVERY);
  EXPECT_EQ(runner.recovery_count(), 1);
}

TEST(PolicyRunnerRecovery, HysteresisPreventsOscillationOnUnevenRubble) {
  PolicyRunner runner;
  runner.set_fall_recovery_enabled(true);
  runner.set_mode(DogMode::WALK);

  // Trigger FALL_RECOVERY via low base height (< 0.14 m)
  for (int i = 0; i < 13; ++i) {
    runner.update_fall_recovery_state(-0.85, 0.10, 0.02);
  }
  ASSERT_EQ(runner.mode(), DogMode::FALL_RECOVERY);

  // Intermediate uprightness (proj_gz = -0.88, height = 0.27) must stay in FALL_RECOVERY
  for (int i = 0; i < 40; ++i) {
    EXPECT_TRUE(runner.update_fall_recovery_state(-0.88, 0.27, 0.02));
  }
  EXPECT_EQ(runner.mode(), DogMode::FALL_RECOVERY);

  // 0.40 s upright (< 0.50 s) followed by a wobble resets the exit timer
  for (int i = 0; i < 20; ++i) {
    EXPECT_TRUE(runner.update_fall_recovery_state(-0.96, 0.32, 0.02));
  }
  EXPECT_TRUE(runner.update_fall_recovery_state(-0.80, 0.26, 0.02));
  EXPECT_EQ(runner.mode(), DogMode::FALL_RECOVERY);

  // Continuous 0.50 s upright (25 steps * 0.02 s) exits cleanly back to WALK
  for (int i = 0; i < 24; ++i) {
    EXPECT_TRUE(runner.update_fall_recovery_state(-0.96, 0.32, 0.02));
  }
  EXPECT_FALSE(runner.update_fall_recovery_state(-0.96, 0.32, 0.02));
  EXPECT_EQ(runner.mode(), DogMode::WALK);
  EXPECT_EQ(runner.recovery_count(), 1);
}

TEST(PolicyRunnerRunupStandup, HoldsNominalUprightPoseFor400msAndResetsLastAction) {
  PolicyRunner runner;
  dog_bird_sim::JumpTarget target;
  target.x = 5.4;
  target.y = 0.0;
  target.z = -0.25;
  target.yaw = 0.0;
  target.hold_time_s = 0.8;
  target.use_runup = true;

  runner.trigger_jump(target);
  EXPECT_EQ(runner.mode(), DogMode::JUMP_HOLD);
  runner.begin_pre_runup_standup();
  EXPECT_EQ(runner.runup_standup_steps_remaining(), PolicyRunner::kRunupStandupSteps);

  // 20 steps * 0.02 s = 0.40 s nominal upright stand-up hold
  for (int i = 0; i < PolicyRunner::kRunupStandupSteps; ++i) {
    EXPECT_TRUE(runner.advance_pre_runup_standup());
    EXPECT_EQ(runner.mode(), DogMode::JUMP_HOLD);
    for (int j = 0; j < 12; ++j) {
      EXPECT_DOUBLE_EQ(runner.q_target_jnt()[j], runner.default_jnt_pos()[j]);
      EXPECT_DOUBLE_EQ(runner.last_action()[j], 0.0);
    }
  }
  EXPECT_EQ(runner.runup_standup_steps_remaining(), 0);
  EXPECT_FALSE(runner.advance_pre_runup_standup());
}

TEST(PolicyRunnerRunupStandup, StandingJumpSkipsRunupStandupHold) {
  PolicyRunner runner;
  dog_bird_sim::JumpTarget target;
  target.x = 0.9;
  target.y = 0.0;
  target.z = -0.15;
  target.yaw = 0.0;
  target.hold_time_s = 0.5;
  target.use_runup = false;

  runner.trigger_jump(target);
  EXPECT_EQ(runner.mode(), DogMode::JUMP_HOLD);
  EXPECT_EQ(runner.runup_standup_steps_remaining(), 0);
  EXPECT_FALSE(runner.advance_pre_runup_standup());
}
