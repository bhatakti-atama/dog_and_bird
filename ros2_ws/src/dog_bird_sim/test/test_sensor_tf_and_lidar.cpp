#include <gtest/gtest.h>
#include <mujoco/mujoco.h>
#include <cmath>
#include <string>

#include "dog_bird_sim/lidar_l1.hpp"
#include "dog_bird_sim/policy_runner.hpp"
#include "dog_bird_sim/robot_config.hpp"

using namespace dog_bird_sim;

namespace {
const std::string kRepoRoot = DOGBIRD_REPO_ROOT;
const std::string kConfigYaml = kRepoRoot + "/config/robots/go2_edu.yaml";
const std::string kSceneXml = kRepoRoot + "/ros2_ws/src/dog_bird_sim/scenes/stage2_gap_050.xml";

void quat_rotate(const double q[4], const double v[3], double out[3]) {
  // q = [w, x, y, z]
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  const double tx = 2.0 * (y * v[2] - z * v[1]);
  const double ty = 2.0 * (z * v[0] - x * v[2]);
  const double tz = 2.0 * (x * v[1] - y * v[0]);
  out[0] = v[0] + w * tx + (y * tz - z * ty);
  out[1] = v[1] + w * ty + (z * tx - x * tz);
  out[2] = v[2] + w * tz + (x * ty - y * tx);
}
}  // namespace

TEST(SensorTfAndLidarTest, LidarL1ProducesNonRepeatingPointsWithNoise) {
  auto cfg = load_robot_config(kConfigYaml);
  char err[512] = {0};
  mjModel* m = mj_loadXML(kSceneXml.c_str(), nullptr, err, sizeof(err));
  ASSERT_NE(m, nullptr) << err;
  mjData* d = mj_makeData(m);

  PolicyRunner runner;
  runner.bind(m, cfg, "dog/");
  runner.reset(m, d, 2.2, 2.0, runner.stand_z(), 0.0);
  mj_forward(m, d);

  LidarL1Scanner scanner(m, 11.0, nullptr, 2000, 0.02, 42);
  auto scan1 = scanner.scan_once(d, 0.0);
  auto scan2 = scanner.scan_once(d, 0.0);
  ASSERT_GT(scan1.size(), 500u);
  ASSERT_GT(scan2.size(), 500u);

  // Non-repeating pattern: scan1[0] and scan2[0] must differ.
  const double diff = std::hypot(scan1[0].x - scan2[0].x, scan1[0].y - scan2[0].y);
  EXPECT_GT(diff, 1e-3) << "L1 scan pattern repeated identically across consecutive frames!";

  // Transform scan1 points from dog/lidar_l1 into world frame and verify ground points lie at z = 0.0.
  const int sid = mj_name2id(m, mjOBJ_SITE, "dog/lidar_l1");
  ASSERT_GE(sid, 0);
  const mjtNum* sp = &d->site_xpos[3 * sid];
  const mjtNum* sR = &d->site_xmat[9 * sid];
  int ground_pts = 0;
  for (const auto& p : scan1) {
    const double wx = sp[0] + sR[0] * p.x + sR[1] * p.y + sR[2] * p.z;
    const double wy = sp[1] + sR[3] * p.x + sR[4] * p.y + sR[5] * p.z;
    const double wz = sp[2] + sR[6] * p.x + sR[7] * p.y + sR[8] * p.z;
    if (wx > 1.5 && wx < 3.9 && wy > 0.5 && wy < 3.5) {
      EXPECT_NEAR(wz, 0.0, 0.01) << "Ground hit outside z=0 at (" << wx << "," << wy << "," << wz << ")";
      ++ground_pts;
    }
  }
  EXPECT_GT(ground_pts, 200);

  // PointCloud2 serialization check.
  builtin_interfaces::msg::Time stamp;
  stamp.sec = 1;
  auto cloud = LidarL1Scanner::to_pointcloud2(scan1, "dog/lidar_l1", stamp);
  EXPECT_EQ(cloud->width, scan1.size());
  EXPECT_EQ(cloud->header.frame_id, "dog/lidar_l1");
  EXPECT_EQ(cloud->data.size(), scan1.size() * 12u);

  mj_deleteData(d);
  mj_deleteModel(m);
}

TEST(SensorTfAndLidarTest, OpticalFrameProjectsFlatGroundToZeroZ) {
  char err[512] = {0};
  mjModel* m = mj_loadXML(kSceneXml.c_str(), nullptr, err, sizeof(err));
  ASSERT_NE(m, nullptr) << err;
  mjData* d = mj_makeData(m);

  // Place Bird at (2.5, 2.0, 1.5) with identity orientation (yaw=0).
  const int bird_b = mj_name2id(m, mjOBJ_BODY, "bird/base_link");
  ASSERT_GE(bird_b, 0);
  const int bq = m->jnt_qposadr[m->body_jntadr[bird_b]];
  d->qpos[bq + 0] = 2.5;
  d->qpos[bq + 1] = 2.0;
  d->qpos[bq + 2] = 1.5;
  d->qpos[bq + 3] = 1.0;
  d->qpos[bq + 4] = 0.0;
  d->qpos[bq + 5] = 0.0;
  d->qpos[bq + 6] = 0.0;
  mj_forward(m, d);
  mj_camlight(m, d);

  // Check bird/stereo_depth center ray (+Z in ROS optical frame) hits flat ground z=0.0.
  const int cid = mj_name2id(m, mjOBJ_CAMERA, "bird/stereo_depth");
  ASSERT_GE(cid, 0);
  const double* cam_pos_body = &m->cam_pos[3 * cid];
  const double* cam_quat_body = &m->cam_quat[4 * cid];
  double ros_quat[4];
  mj_cam_quat_to_ros_optical_quat(cam_quat_body, ros_quat);

  const double ros_z_axis[3] = {0.0, 0.0, 1.0};
  double dir_world[3];
  quat_rotate(ros_quat, ros_z_axis, dir_world);

  // Because Bird has identity orientation in world, cam_pos_world = bird_pos + cam_pos_body.
  const double cam_world[3] = {
      2.5 + cam_pos_body[0],
      2.0 + cam_pos_body[1],
      1.5 + cam_pos_body[2],
  };
  ASSERT_LT(dir_world[2], -0.5) << "ROS optical +Z should point downward for Bird stereo_depth!";
  ASSERT_GT(dir_world[0], 0.2) << "ROS optical +Z should point forward (+X) for Bird stereo_depth!";

  // Raycast along dir_world and verify the projected point lands at z = 0.0 (< 1 cm error).
  const mjtByte geomgroup[6] = {1, 1, 1, 0, 0, 0};
  int geomid = -1;
  const mjtNum dist = mj_ray(m, d, cam_world, dir_world, geomgroup, 1, bird_b, &geomid, nullptr);
  ASSERT_GT(dist, 0.5);
  const double hit_z = cam_world[2] + dist * dir_world[2];
  EXPECT_NEAR(hit_z, 0.0, 0.01);

  // Also verify dog/depth_d435i optical +Z points forward (+X) and slightly down (-Z).
  const int d_cid = mj_name2id(m, mjOBJ_CAMERA, "dog/depth_d435i");
  ASSERT_GE(d_cid, 0);
  double dog_ros_quat[4];
  mj_cam_quat_to_ros_optical_quat(&m->cam_quat[4 * d_cid], dog_ros_quat);
  double dog_dir[3];
  quat_rotate(dog_ros_quat, ros_z_axis, dog_dir);
  EXPECT_GT(dog_dir[0], 0.9);
  EXPECT_LT(dog_dir[2], -0.1);

  mj_deleteData(d);
  mj_deleteModel(m);
}
