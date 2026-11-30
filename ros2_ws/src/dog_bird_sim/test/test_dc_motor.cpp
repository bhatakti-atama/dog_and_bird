#include <gtest/gtest.h>
#include "dog_bird_sim/dc_motor.hpp"

using dog_bird_sim::dc_motor_torque;

TEST(DcMotorTest, FlatTopTorqueCurveMatchesSim2Sim) {
  // Standstill: full effort_limit = 23.5 N*m
  EXPECT_NEAR(dc_motor_torque(0.0, 0.0, 5.0, 20.0, 1.0, 23.5, 30.1, 47.0), 23.5, 1e-9);
  EXPECT_NEAR(dc_motor_torque(0.0, 0.0, -5.0, 20.0, 1.0, 23.5, 30.1, 47.0), -23.5, 1e-9);

  // At 50% velocity_limit (15.05 rad/s): still full effort_limit (flat top)
  EXPECT_NEAR(dc_motor_torque(0.0, 15.05, 5.0, 20.0, 1.0, 23.5, 30.1, 47.0), 23.5, 1e-9);

  // At 75% velocity_limit (22.575 rad/s): linearly rolled off to 50% of effort_limit (11.75 N*m)
  EXPECT_NEAR(dc_motor_torque(0.0, 22.575, 5.0, 20.0, 1.0, 23.5, 30.1, 47.0), 11.75, 1e-9);

  // At 100% velocity_limit (30.1 rad/s): top limit rolls off to 0 N*m
  EXPECT_NEAR(dc_motor_torque(0.0, 30.1, 5.0, 20.0, 1.0, 23.5, 30.1, 47.0), 0.0, 1e-9);

  // Inside linear PD region
  EXPECT_NEAR(dc_motor_torque(0.5, 1.0, 0.8, 20.0, 1.0, 23.5, 30.1, 47.0), 5.0, 1e-9);
}
