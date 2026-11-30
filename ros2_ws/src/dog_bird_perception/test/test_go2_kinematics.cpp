#include <gtest/gtest.h>
#include <cmath>

#include "dog_bird_perception/go2_kinematics.hpp"

using namespace dog_bird_perception;

TEST(Go2KinematicsTest, Go2StandingFKMatchesDefaultHeight) {
  // Default standing joints: hip = -0.1 (L) / +0.1 (R), thigh = 0.9, calf = -1.8.
  const auto fl = compute_go2_foot_fk(LegId::FL, -0.1, 0.9, -1.8, 0.0, 0.0, 0.0);
  const auto fr = compute_go2_foot_fk(LegId::FR,  0.1, 0.9, -1.8, 0.0, 0.0, 0.0);
  const auto rl = compute_go2_foot_fk(LegId::RL, -0.1, 0.9, -1.8, 0.0, 0.0, 0.0);
  const auto rr = compute_go2_foot_fk(LegId::RR,  0.1, 0.9, -1.8, 0.0, 0.0, 0.0);

  // At thigh=0.9, calf=-1.8 -> thigh+calf=-0.9 -> x offset = -L*sin(0.9) - L*sin(-0.9) = 0 -> foot directly under hip X.
  EXPECT_NEAR(fl.pos_b.x,  0.1934, 1e-4);
  EXPECT_NEAR(fr.pos_b.x,  0.1934, 1e-4);
  EXPECT_NEAR(rl.pos_b.x, -0.1934, 1e-4);
  EXPECT_NEAR(rr.pos_b.x, -0.1934, 1e-4);

  // Left-right symmetry in Y and equal standing height (~-0.273 m foot center, +0.022 radius => ~0.295 m).
  EXPECT_NEAR(fl.pos_b.y, -fr.pos_b.y, 1e-4);
  EXPECT_NEAR(fl.pos_b.z, fr.pos_b.z, 1e-4);
  EXPECT_NEAR(fl.pos_b.z, rl.pos_b.z, 1e-4);
  EXPECT_NEAR(fl.pos_b.z, -0.273, 0.015);
}

TEST(Go2KinematicsTest, LegOdomTracksConstantVelocityWalk) {
  // Finite-difference check on Jacobian + body velocity sign:
  // If base moves forward at +vx with stationary feet, foot moves backward in base frame at -vx.
  const std::array<double, 12> q = {
      -0.1, 0.9, -1.8,
       0.1, 0.9, -1.8,
      -0.1, 0.9, -1.8,
       0.1, 0.9, -1.8,
  };
  // Choose qd_thigh = +1.0, qd_calf = -2.0 -> dpx_h = -L*cos(0.9)*1 - L*cos(-0.9)*(-1) = 0?
  // Wait: qd23 = qd_thigh + qd_calf = 1 - 2 = -1 -> dpx_h = -L*c2*(1) - L*c2*(-1) = 0.
  // Choose qd_thigh = +1.0, qd_calf = 0.0 -> qd23 = +1.0 -> dpx_h = -2*L*cos(0.9) < 0 (foot moves backward => body moves forward!).
  const std::array<double, 12> qd = {
      0.0, 1.0, 0.0,
      0.0, 1.0, 0.0,
      0.0, 1.0, 0.0,
      0.0, 1.0, 0.0,
  };
  const auto R_id = quat_to_rotmat(1.0, 0.0, 0.0, 0.0);
  const auto est = estimate_body_vel_from_legs(q, qd, {0.0, 0.0, 0.0}, R_id);
  const double expected_vx = 2.0 * 0.213 * std::cos(0.9);
  EXPECT_EQ(est.num_stance, 4);
  EXPECT_NEAR(est.vel_b.x, expected_vx, 1e-4);
  EXPECT_NEAR(est.vel_b.y, 0.0, 1e-4);
  EXPECT_NEAR(est.vel_b.z, 0.0, 1e-4);
}
