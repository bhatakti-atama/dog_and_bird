#include <gtest/gtest.h>

#include <cmath>

#include <Eigen/Geometry>
#include <grid_map_ros/GridMapRosConverter.hpp>

#include "dog_bird_perception/elevation_fusion.hpp"

using dog_bird_perception::ElevationFusionGrid;
using dog_bird_perception::FusionConfig;
using dog_bird_perception::PointSource;

TEST(ElevationFusionTest, InverseVarianceFusionAndSourceLayer) {
  FusionConfig cfg;
  cfg.resolution = 0.05;
  cfg.length_x = 4.0;
  cfg.length_y = 4.0;
  cfg.center_x = 4.0;
  cfg.center_y = 2.0;
  cfg.min_variance_m2 = 1e-5;
  ElevationFusionGrid grid(cfg);

  // Overlapping cell at (3.82, 2.02): Dog (z=0.00, var=0.0004) + Bird (z=0.06, var=0.0016)
  // Weights: w_dog = 2500, w_bird = 625 -> fused z = (0 + 625*0.06)/3125 = 0.012, var = 1/3125 = 0.00032
  ASSERT_TRUE(grid.integrate_point({3.82, 2.02, 0.00}, 0.0004, PointSource::kDog));
  ASSERT_TRUE(grid.integrate_point({3.82, 2.02, 0.06}, 0.0016, PointSource::kBird));

  // Dog-only cell at (3.52, 2.02)
  ASSERT_TRUE(grid.integrate_point({3.52, 2.02, 0.00}, 0.0004, PointSource::kDog));
  // Bird-only cell at (4.82, 2.02)
  ASSERT_TRUE(grid.integrate_point({4.82, 2.02, -0.15}, 0.0016, PointSource::kBird));

  const auto& fm = grid.fused_map();
  EXPECT_NEAR(fm.atPosition("elevation", {3.82, 2.02}), 0.012f, 1e-5f);
  EXPECT_NEAR(fm.atPosition("variance", {3.82, 2.02}), 0.00032f, 1e-6f);
  EXPECT_FLOAT_EQ(fm.atPosition("source", {3.82, 2.02}), 3.0f);

  EXPECT_FLOAT_EQ(fm.atPosition("source", {3.52, 2.02}), 1.0f);
  EXPECT_FLOAT_EQ(fm.atPosition("source", {4.82, 2.02}), 2.0f);
  EXPECT_NEAR(fm.atPosition("elevation", {4.82, 2.02}), -0.15f, 1e-5f);
}

TEST(ElevationFusionTest, DogSelfFilterRejectsChassisKeepsGround) {
  ElevationFusionGrid grid;

  // Dog standing at (3.70, 2.00, 0.32), identity yaw.
  Eigen::Isometry3d T_map_dog = Eigen::Isometry3d::Identity();
  T_map_dog.translation() = Eigen::Vector3d(3.70, 2.00, 0.32);
  const Eigen::Isometry3d T_dog_map = T_map_dog.inverse();

  // Bird hits Dog's back at (3.70, 2.00, 0.38) -> z_dog = +0.06 (inside box) -> rejected!
  EXPECT_FALSE(grid.integrate_point({3.70, 2.00, 0.38}, 0.001, PointSource::kBird, &T_dog_map));
  // Bird hits ground right under Dog at (3.70, 2.00, 0.00) -> z_dog = -0.32 < -0.22 -> accepted!
  EXPECT_TRUE(grid.integrate_point({3.70, 2.00, 0.00}, 0.001, PointSource::kBird, &T_dog_map));
  // Bird hits far landing at (4.95, 2.00, -0.15) -> outside XY box -> accepted!
  EXPECT_TRUE(grid.integrate_point({4.95, 2.00, -0.15}, 0.001, PointSource::kBird, &T_dog_map));

  EXPECT_NEAR(grid.fused_map().atPosition("elevation", {3.70, 2.00}), 0.00f, 1e-5f);
  EXPECT_NEAR(grid.fused_map().atPosition("elevation", {4.95, 2.00}), -0.15f, 1e-5f);
}

TEST(ElevationFusionTest, GridMapLayoutMatchesPolicyRunner) {
  ElevationFusionGrid grid;
  ASSERT_TRUE(grid.integrate_point({3.72, 2.02, 0.01}, 0.0004, PointSource::kDog));
  ASSERT_TRUE(grid.integrate_point({4.97, 1.82, -0.15}, 0.0016, PointSource::kBird));

  auto msg = grid_map::GridMapRosConverter::toMessage(grid.fused_map());
  ASSERT_GE(msg->layers.size(), 3u);
  const auto& elev_arr = msg->data[0];
  ASSERT_EQ(elev_arr.layout.dim.size(), 2u);
  const int cols = static_cast<int>(elev_arr.layout.dim[0].size);
  const int rows = static_cast<int>(elev_arr.layout.dim[1].size);

  auto policy_runner_lookup = [&](double wx, double wy) -> float {
    const double dx = (msg->info.pose.position.x + 0.5 * msg->info.length_x) - wx;
    const double dy = (msg->info.pose.position.y + 0.5 * msg->info.length_y) - wy;
    const int r = static_cast<int>(std::floor(dx / msg->info.resolution));
    const int c = static_cast<int>(std::floor(dy / msg->info.resolution));
    if (r < 0 || r >= rows || c < 0 || c >= cols) return std::numeric_limits<float>::quiet_NaN();
    return elev_arr.data[c * rows + r];
  };

  EXPECT_NEAR(policy_runner_lookup(3.72, 2.02), 0.01f, 1e-5f);
  EXPECT_NEAR(policy_runner_lookup(4.97, 1.82), -0.15f, 1e-5f);
  EXPECT_TRUE(std::isnan(policy_runner_lookup(4.25, 2.00)));  // unobserved gap pit -> NaN
}

TEST(ElevationFusionTest, ResetClearsAllLayers) {
  ElevationFusionGrid grid;
  ASSERT_TRUE(grid.integrate_point({3.72, 2.02, 0.01}, 0.0004, PointSource::kDog));
  grid.reset();
  EXPECT_TRUE(std::isnan(grid.fused_map().atPosition("elevation", {3.72, 2.02})));
  EXPECT_TRUE(std::isnan(grid.fused_map().atPosition("source", {3.72, 2.02})));
}

TEST(ElevationFusionTest, RecenterClearsOldDataAndMovesGrid) {
  FusionConfig cfg;
  cfg.resolution = 0.05;
  cfg.length_x = 6.0;
  cfg.length_y = 6.0;
  cfg.center_x = 4.2;
  cfg.center_y = 0.0;
  ElevationFusionGrid grid(cfg);

  // Fuse a point at Gap A (y = 0.0).
  ASSERT_TRUE(grid.integrate_point({4.82, 0.02, -0.25}, 0.001, PointSource::kBird));
  EXPECT_NEAR(grid.fused_map().atPosition("elevation", {4.82, 0.02}), -0.25f, 1e-5f);

  // Re-anchor grid to Gap B (y = -3.0): old Gap A cell is cleared and new center is (4.2, -3.0).
  grid.recenter(4.2, -3.0);
  EXPECT_NEAR(grid.config().center_x, 4.2, 1e-9);
  EXPECT_NEAR(grid.config().center_y, -3.0, 1e-9);
  EXPECT_NEAR(grid.fused_map().getPosition().x(), 4.2, 1e-9);
  EXPECT_NEAR(grid.fused_map().getPosition().y(), -3.0, 1e-9);
  EXPECT_FALSE(grid.fused_map().isInside({4.82, 0.52}));  // beyond y_max = 0.0
  EXPECT_TRUE(grid.integrate_point({4.82, -3.02, -0.24}, 0.001, PointSource::kBird));
  EXPECT_NEAR(grid.fused_map().atPosition("elevation", {4.82, -3.02}), -0.24f, 1e-5f);
  EXPECT_FLOAT_EQ(grid.fused_map().atPosition("source", {4.82, -3.02}), 2.0f);
}

TEST(ElevationFusionTest, CliffAwareGatePreventsPitSmearingPlateau) {
  FusionConfig cfg;
  cfg.resolution = 0.05;
  cfg.length_x = 4.0;
  cfg.length_y = 4.0;
  cfg.center_x = 4.0;
  cfg.center_y = 2.0;
  cfg.cliff_jump_threshold_m = 0.45;
  ElevationFusionGrid grid(cfg);

  // Well-established pit cell (5 hits at z=-1.60), then stray L1 edge-spill at z=0.00 -> keep pit (no cliff dilation).
  for (int i = 0; i < 5; ++i) {
    ASSERT_TRUE(grid.integrate_point({4.01, 2.11, -1.60}, 0.001, PointSource::kBird));
  }
  ASSERT_TRUE(grid.integrate_point({4.01, 2.11, 0.00}, 0.001, PointSource::kDog));
  EXPECT_NEAR(grid.fused_map().atPosition("elevation", {4.01, 2.11}), -1.60f, 1e-4f);

  // Normal plateau cell (z=0.00) with close-by noisy return (z=0.04, < 0.45 m) still fuses via inverse-variance.
  ASSERT_TRUE(grid.integrate_point({3.81, 2.01, 0.00}, 0.001, PointSource::kDog));
  ASSERT_TRUE(grid.integrate_point({3.81, 2.01, 0.04}, 0.001, PointSource::kBird));
  EXPECT_NEAR(grid.fused_map().atPosition("elevation", {3.81, 2.01}), 0.02f, 1e-4f);
}
