#include <gtest/gtest.h>
#include <cmath>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Transform.h>

#include "dog_bird_perception/bird_tag_pose_node.hpp"

using namespace dog_bird_perception;

TEST(BirdTagPoseTest, TagPoseRecoversDogBaseInMapFrame) {
  // Ground-truth Dog base at (3.70, 2.00, 0.32), yaw = 0.25 rad.
  tf2::Quaternion q_dog;
  q_dog.setRPY(0.0, 0.0, 0.25);
  const tf2::Transform T_map_base_gt(q_dog, tf2::Vector3(3.70, 2.00, 0.32));

  // Static dorsal tag mount on Dog base.
  tf2::Quaternion q_tag_align;
  q_tag_align.setRPY(M_PI, 0.0, 0.0);
  const tf2::Transform T_base_tag(q_tag_align, tf2::Vector3(0.0, 0.0, 0.064));

  // Arbitrary Bird camera pose in map.
  tf2::Quaternion q_cam;
  q_cam.setRPY(-2.2, 0.1, 1.3);
  const tf2::Transform T_map_cam(q_cam, tf2::Vector3(4.20, 1.20, 1.80));

  // Synthetic camera-to-tag measurement.
  const tf2::Transform T_cam_tag = T_map_cam.inverse() * T_map_base_gt * T_base_tag;

  // Recover Dog base in map.
  const tf2::Transform T_map_base_est = compose_dog_base_in_map(T_map_cam, T_cam_tag, T_base_tag);

  EXPECT_NEAR(T_map_base_est.getOrigin().x(), 3.70, 1e-6);
  EXPECT_NEAR(T_map_base_est.getOrigin().y(), 2.00, 1e-6);
  EXPECT_NEAR(T_map_base_est.getOrigin().z(), 0.32, 1e-6);

  double r, p, y;
  T_map_base_est.getBasis().getRPY(r, p, y);
  EXPECT_NEAR(r, 0.0, 1e-6);
  EXPECT_NEAR(p, 0.0, 1e-6);
  EXPECT_NEAR(y, 0.25, 1e-6);
}
