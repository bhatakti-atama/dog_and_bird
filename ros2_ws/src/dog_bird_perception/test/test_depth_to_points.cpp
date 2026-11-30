#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "dog_bird_perception/depth_to_points_node.hpp"

using dog_bird_perception::DepthCameraIntrinsics;
using dog_bird_perception::project_depth_image_to_xyz;

TEST(DepthToPointsTest, BackProjectsCenterAndOffAxisPixels) {
  DepthCameraIntrinsics intr;
  intr.fx = 200.0;
  intr.fy = 200.0;
  intr.cx = 2.0;
  intr.cy = 1.0;
  intr.width = 4;
  intr.height = 3;

  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> depth(12, nan_v);
  depth[1 * 4 + 2] = 2.0f;  // (u=2, v=1) == (cx, cy) -> (0, 0, 2.0)
  depth[0 * 4 + 0] = 4.0f;  // (u=0, v=0) -> (-2*4/200, -1*4/200, 4.0) = (-0.04, -0.02, 4.0)

  const auto pts = project_depth_image_to_xyz(depth.data(), 4, 3, intr, 1, 0.25f, 8.0f);
  ASSERT_EQ(pts.size(), 2u);

  EXPECT_NEAR(pts[0][0], -0.04f, 1e-5f);
  EXPECT_NEAR(pts[0][1], -0.02f, 1e-5f);
  EXPECT_NEAR(pts[0][2], 4.0f, 1e-5f);

  EXPECT_NEAR(pts[1][0], 0.0f, 1e-5f);
  EXPECT_NEAR(pts[1][1], 0.0f, 1e-5f);
  EXPECT_NEAR(pts[1][2], 2.0f, 1e-5f);
}

TEST(DepthToPointsTest, FiltersOutOfRangeAndRespectsStride) {
  DepthCameraIntrinsics intr;
  intr.fx = 100.0;
  intr.fy = 100.0;
  intr.cx = 4.0;
  intr.cy = 4.0;
  intr.width = 8;
  intr.height = 8;

  std::vector<float> depth(64, 1.5f);
  depth[0] = 0.10f;  // below min_range
  depth[2] = 9.50f;  // above max_range
  depth[4] = std::numeric_limits<float>::quiet_NaN();

  const auto pts = project_depth_image_to_xyz(depth.data(), 8, 8, intr, 2, 0.25f, 8.0f);
  // 8x8 with stride 2 -> 4x4 = 16 sampled pixels, minus 3 invalid at (0,0), (2,0), (4,0) -> 13 valid.
  EXPECT_EQ(pts.size(), 13u);
}
