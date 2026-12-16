#include "dog_bird_sim/mujoco_sim_node.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp_components/register_node_macro.hpp>

namespace dog_bird_sim {

namespace {
constexpr int kDecimation = 4;  // 200 Hz physics / 50 Hz policy
constexpr double kPhysicsDt = 0.005;

double yaw_from_quat_msg(const geometry_msgs::msg::Quaternion& q) {
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

std::string mode_to_string(DogMode m) {
  switch (m) {
    case DogMode::IDLE: return "IDLE";
    case DogMode::WALK: return "WALK";
    case DogMode::JUMP_HOLD: return "JUMP_HOLD";
    case DogMode::JUMP_GO: return "JUMP_GO";
    case DogMode::FALL_RECOVERY: return "FALL_RECOVERY";
  }
  return "IDLE";
}
}  // namespace

MujocoSimNode::MujocoSimNode(const rclcpp::NodeOptions& options)
    : Node("mujoco_sim", options) {
  scene_xml_ = declare_parameter<std::string>("scene_xml", "");
  robot_config_yaml_ = declare_parameter<std::string>("robot_config_yaml", "");
  walk_onnx_ = declare_parameter<std::string>("walk_onnx", "");
  jump_onnx_ = declare_parameter<std::string>("jump_onnx", "");
  stepup_onnx_ = declare_parameter<std::string>("stepup_onnx", "");
  runup_onnx_ = declare_parameter<std::string>("runup_onnx", "");
  runup_stepup_onnx_ = declare_parameter<std::string>("runup_stepup_onnx", "");
  recovery_onnx_ = declare_parameter<std::string>("recovery_onnx", "");
  dog_init_x_ = declare_parameter<double>("dog_init_x", 2.0);
  dog_init_y_ = declare_parameter<double>("dog_init_y", 2.0);
  dog_init_z_ = declare_parameter<double>("dog_init_z", 0.32);
  bird_init_x_ = declare_parameter<double>("bird_init_x", 2.5);
  bird_init_y_ = declare_parameter<double>("bird_init_y", 1.2);
  bird_init_z_ = declare_parameter<double>("bird_init_z", 1.8);
  real_time_factor_ = declare_parameter<double>("real_time_factor", 1.0);
  enable_rendering_ = declare_parameter<bool>("enable_rendering", true);
  enable_dog_depth_ = declare_parameter<bool>("enable_dog_depth", true);
  enable_lidar_ = declare_parameter<bool>("enable_lidar", true);
  render_hz_ = declare_parameter<double>("render_hz", 15.0);
  lidar_hz_ = declare_parameter<double>("lidar_hz", 11.0);
  eval_summary_path_ = declare_parameter<std::string>("eval_summary_path", "");
  render_trace_path_ = declare_parameter<std::string>("render_trace_path", "");
  sim2real_perturb_ = declare_parameter<bool>("sim2real_perturb", false);
  actuator_delay_steps_ = declare_parameter<int>("actuator_delay_steps", 1);
  torque_scale_ = declare_parameter<double>("torque_scale", 1.0);
  friction_scale_ = declare_parameter<double>("friction_scale", 1.0);
  if (!render_trace_path_.empty()) {
    render_trace_ofs_.open(render_trace_path_, std::ios::binary | std::ios::trunc);
  }

  if (scene_xml_.empty() || robot_config_yaml_.empty()) {
    throw std::runtime_error("MujocoSimNode requires scene_xml and robot_config_yaml parameters");
  }

  robot_cfg_ = load_robot_config(robot_config_yaml_);

  char err[1024] = {0};
  model_ = mj_loadXML(scene_xml_.c_str(), nullptr, err, sizeof(err));
  if (!model_) {
    throw std::runtime_error("mj_loadXML failed: " + std::string(err));
  }
  model_->opt.timestep = kPhysicsDt;
  model_->opt.iterations = 10;
  model_->opt.ls_iterations = 20;
  model_->opt.ccd_iterations = 50;
  model_->opt.impratio = 1.0;
  data_ = mj_makeData(model_);

  policy_runner_.bind(model_, robot_cfg_, "dog/");
  policy_runner_.load_policies(walk_onnx_, jump_onnx_, stepup_onnx_, runup_onnx_, recovery_onnx_, runup_stepup_onnx_);
  policy_runner_.set_sim2real_perturb(
      Sim2RealPerturbConfig{sim2real_perturb_, actuator_delay_steps_, torque_scale_, friction_scale_}, model_);
  if (sim2real_perturb_) {
    RCLCPP_INFO(
        get_logger(),
        "Sim-to-real perturbations ENABLED: delay=%d ticks, torque_scale=%.2f, friction_scale=%.2f",
        actuator_delay_steps_, torque_scale_, friction_scale_);
  }
  bird_ctrl_.bind(model_, "bird/");
  reset_scene();

  // Publishers
  clock_pub_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::QoS(10));
  joint_pub_ = create_publisher<sensor_msgs::msg::JointState>("/dog/joint_states", 10);
  imu_pub_ = create_publisher<sensor_msgs::msg::Imu>("/dog/imu", 10);
  jump_state_pub_ = create_publisher<std_msgs::msg::String>("/dog/jump_state", 10);
  bird_odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("/bird/odom", 10);
  gt_dog_odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("/ground_truth/dog/odom", 10);
  gt_bird_odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("/ground_truth/bird/odom", 10);
  gt_failure_pub_ = create_publisher<std_msgs::msg::Bool>("/ground_truth/failure_contact", 10);

  auto sensor_qos = rclcpp::SensorDataQoS();
  auto cam_qos = rclcpp::QoS(5);  // Reliable: compatible with both apriltag_ros (RELIABLE) and SensorDataQoS subs.
  bird_rgb_pub_ = create_publisher<sensor_msgs::msg::Image>("/bird/camera/image_raw", cam_qos);
  bird_rgb_info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>("/bird/camera/camera_info", cam_qos);
  bird_depth_pub_ = create_publisher<sensor_msgs::msg::Image>("/bird/camera/depth/image_raw", cam_qos);
  bird_depth_info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>("/bird/camera/depth/camera_info", cam_qos);
  dog_rgb_pub_ = create_publisher<sensor_msgs::msg::Image>("/dog/camera/image_raw", cam_qos);
  dog_rgb_info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>("/dog/camera/camera_info", cam_qos);
  dog_depth_pub_ = create_publisher<sensor_msgs::msg::Image>("/dog/camera/depth/image_raw", cam_qos);
  dog_depth_info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>("/dog/camera/depth/camera_info", cam_qos);
  dog_lidar_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/dog/lidar/points", sensor_qos);

  static_tf_broadcaster_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(this);
  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(this);
  publish_static_sensor_tfs();

  // Subscribers
  dog_cmd_vel_sub_ = create_subscription<geometry_msgs::msg::Twist>(
      "/dog/cmd_vel", 10, [this](const geometry_msgs::msg::Twist::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(cmd_mutex_);
        policy_runner_.set_walk_cmd({msg->linear.x, msg->linear.y, msg->angular.z});
      });

  dog_jump_map_sub_ = create_subscription<grid_map_msgs::msg::GridMap>(
      "/dog/jump_map", 10, [this](const grid_map_msgs::msg::GridMap::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(cmd_mutex_);
        policy_runner_.set_frozen_map(*msg);
      });

  dog_jump_cmd_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      "/dog/jump_cmd", 10, [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(cmd_mutex_);
        JumpTarget t;
        t.x = msg->pose.position.x;
        t.y = msg->pose.position.y;
        t.z = msg->pose.position.z;
        t.yaw = yaw_from_quat_msg(msg->pose.orientation);
        t.hold_time_s = 0.8;
        policy_runner_.trigger_jump(t);
      });

  bird_cmd_vel_sub_ = create_subscription<geometry_msgs::msg::Twist>(
      "/bird/cmd_vel", 10, [this](const geometry_msgs::msg::Twist::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(cmd_mutex_);
        bird_cmd_ = {msg->linear.x, msg->linear.y, msg->linear.z, msg->angular.z};
      });

  reset_srv_ = create_service<std_srvs::srv::Trigger>(
      "/sim/reset",
      [this](const std_srvs::srv::Trigger::Request::SharedPtr,
             std_srvs::srv::Trigger::Response::SharedPtr res) {
        {
          std::lock_guard<std::mutex> lock(cmd_mutex_);
          reset_requested_ = true;
        }
        res->success = true;
        res->message = "Simulation reset scheduled";
      });

  if (enable_rendering_) {
    CameraPublishCallbacks cbs;
    cbs.bird_rgb = [this](auto img, auto info) {
      bird_rgb_pub_->publish(std::move(img));
      bird_rgb_info_pub_->publish(std::move(info));
    };
    cbs.bird_depth = [this](auto img, auto info) {
      bird_depth_pub_->publish(std::move(img));
      bird_depth_info_pub_->publish(std::move(info));
    };
    cbs.dog_rgb = [this](auto img, auto info) {
      dog_rgb_pub_->publish(std::move(img));
      dog_rgb_info_pub_->publish(std::move(info));
    };
    if (enable_dog_depth_) {
      cbs.dog_depth = [this](auto img, auto info) {
        dog_depth_pub_->publish(std::move(img));
        dog_depth_info_pub_->publish(std::move(info));
      };
    }
    renderer_ = std::make_unique<EglRenderer>(model_, render_hz_, std::move(cbs));
    renderer_->try_update_state(data_);
    renderer_->start();
  }

  if (enable_lidar_) {
    lidar_scanner_ = std::make_unique<LidarL1Scanner>(
        model_, lidar_hz_, [this](auto cloud) { dog_lidar_pub_->publish(std::move(cloud)); });
    lidar_scanner_->try_update_state(data_);
    lidar_scanner_->start();
  }

  running_.store(true);
  physics_thread_ = std::thread(&MujocoSimNode::physics_loop, this);
  RCLCPP_INFO(get_logger(), "MujocoSimNode started (dt=%.4fs, 50 Hz lockstep ONNX runner, rendering=%s)",
              kPhysicsDt, enable_rendering_ ? "EGL" : "off");
}

MujocoSimNode::~MujocoSimNode() {
  running_.store(false);
  if (physics_thread_.joinable()) physics_thread_.join();
  if (render_trace_ofs_.is_open()) {
    render_trace_ofs_.flush();
    render_trace_ofs_.close();
  }
  if (!eval_summary_path_.empty() && data_ && model_) {
    std::ofstream ofs(eval_summary_path_);
    if (ofs) {
      const int rq = policy_runner_.root_qpos_adr();
      const auto& tel = policy_runner_.safety_telemetry();
      auto safe = [](double v) { return std::isfinite(v) ? v : 0.0; };
      ofs << std::fixed << std::setprecision(6)
          << "{\n"
          << "  \"sim_time\": " << safe(data_->time) << ",\n"
          << "  \"final_dog_xyz\": [" << safe(data_->qpos[rq + 0]) << ", "
          << safe(data_->qpos[rq + 1]) << ", " << safe(data_->qpos[rq + 2]) << "],\n"
          << "  \"had_failure_contact\": " << (policy_runner_.had_failure_contact() ? "true" : "false") << ",\n"
          << "  \"peak_foot_grf_n\": " << safe(tel.peak_foot_grf_n) << ",\n"
          << "  \"peak_foot_grf_bw\": " << safe(tel.peak_foot_grf_bw) << ",\n"
          << "  \"peak_torque_pct\": " << safe(tel.peak_torque_pct) << ",\n"
          << "  \"peak_vel_pct\": " << safe(tel.peak_vel_pct) << ",\n"
          << "  \"peak_power_w\": " << safe(tel.peak_power_w) << "\n"
          << "}\n";
    }
  }
  if (lidar_scanner_) lidar_scanner_->stop();
  if (renderer_) renderer_->stop();
  if (data_) mj_deleteData(data_);
  if (model_) mj_deleteModel(model_);
}

void MujocoSimNode::publish_static_sensor_tfs() {
  std::vector<geometry_msgs::msg::TransformStamped> tfs;
  auto add_cam = [&](const char* mj_name, const char* parent, const char* child) {
    const int cid = mj_name2id(model_, mjOBJ_CAMERA, mj_name);
    if (cid < 0) return;
    geometry_msgs::msg::TransformStamped t;
    t.header.frame_id = parent;
    t.child_frame_id = child;
    t.transform.translation.x = model_->cam_pos[3 * cid + 0];
    t.transform.translation.y = model_->cam_pos[3 * cid + 1];
    t.transform.translation.z = model_->cam_pos[3 * cid + 2];
    double ros_q[4];
    mj_cam_quat_to_ros_optical_quat(&model_->cam_quat[4 * cid], ros_q);
    t.transform.rotation.w = ros_q[0];
    t.transform.rotation.x = ros_q[1];
    t.transform.rotation.y = ros_q[2];
    t.transform.rotation.z = ros_q[3];
    tfs.push_back(t);
  };
  auto add_site = [&](const char* mj_name, const char* parent, const char* child) {
    const int sid = mj_name2id(model_, mjOBJ_SITE, mj_name);
    if (sid < 0) return;
    geometry_msgs::msg::TransformStamped t;
    t.header.frame_id = parent;
    t.child_frame_id = child;
    t.transform.translation.x = model_->site_pos[3 * sid + 0];
    t.transform.translation.y = model_->site_pos[3 * sid + 1];
    t.transform.translation.z = model_->site_pos[3 * sid + 2];
    t.transform.rotation.w = model_->site_quat[4 * sid + 0];
    t.transform.rotation.x = model_->site_quat[4 * sid + 1];
    t.transform.rotation.y = model_->site_quat[4 * sid + 2];
    t.transform.rotation.z = model_->site_quat[4 * sid + 3];
    tfs.push_back(t);
  };

  add_cam("dog/front_rgb", "dog/base_link", "dog/front_rgb_optical");
  add_cam("dog/depth_d435i", "dog/base_link", "dog/depth_d435i_optical");
  add_site("dog/lidar_l1", "dog/base_link", "dog/lidar_l1");
  add_site("dog/apriltag", "dog/base_link", "dog/apriltag");
  add_cam("bird/gimbal_rgb", "bird/base_link", "bird/gimbal_rgb_optical");
  add_cam("bird/stereo_depth", "bird/base_link", "bird/stereo_depth_optical");

  if (!tfs.empty() && static_tf_broadcaster_) {
    static_tf_broadcaster_->sendTransform(tfs);
  }
}

void MujocoSimNode::reset_scene() {
  mj_resetData(model_, data_);
  data_->time = 0.0;
  policy_runner_.reset(model_, data_, dog_init_x_, dog_init_y_, dog_init_z_, 0.0);
  bird_ctrl_.reset(model_, data_, bird_init_x_, bird_init_y_, bird_init_z_, 0.0);
  bird_cmd_ = {};
  mj_forward(model_, data_);
}

void MujocoSimNode::physics_loop() {
  using clock = std::chrono::steady_clock;
  const auto step_period = std::chrono::duration<double>(
      (real_time_factor_ > 0.0) ? (kPhysicsDt * kDecimation / real_time_factor_) : 0.0);

  while (running_.load() && rclcpp::ok()) {
    const auto t0 = clock::now();

    BirdVelCmd local_bird_cmd;
    {
      std::lock_guard<std::mutex> lock(cmd_mutex_);
      if (reset_requested_) {
        reset_scene();
        reset_requested_ = false;
      }
      local_bird_cmd = bird_cmd_;
      policy_runner_.compute_control_step(model_, data_, false);
    }

    for (int sub = 0; sub < kDecimation; ++sub) {
      policy_runner_.apply_dc_motors(model_, data_);
      bird_ctrl_.step(model_, data_, local_bird_cmd, kPhysicsDt);
      mj_step(model_, data_);
      {
        std::lock_guard<std::mutex> lock(cmd_mutex_);
        policy_runner_.check_contacts(model_, data_);
      }
    }
    // Critical for Warp parity (Plan 2 lesson): refresh velocity sensors after decimation loop.
    mj_forward(model_, data_);
    if (renderer_) {
      renderer_->try_update_state(data_);
    }
    if (lidar_scanner_) {
      lidar_scanner_->try_update_state(data_);
    }

    publish_state();

    if (real_time_factor_ > 0.0) {
      const auto elapsed = clock::now() - t0;
      if (elapsed < step_period) {
        std::this_thread::sleep_for(step_period - elapsed);
      }
    }
  }
}

void MujocoSimNode::publish_state() {
  const double sim_t = data_->time;
  if (render_trace_ofs_.is_open() && model_ && data_) {
    render_trace_ofs_.write(reinterpret_cast<const char*>(&sim_t), sizeof(double));
    render_trace_ofs_.write(
        reinterpret_cast<const char*>(data_->qpos),
        static_cast<std::streamsize>(model_->nq) * static_cast<std::streamsize>(sizeof(double)));
  }
  const int32_t sec = static_cast<int32_t>(std::floor(sim_t));
  const uint32_t nsec = static_cast<uint32_t>((sim_t - sec) * 1e9);

  builtin_interfaces::msg::Time stamp;
  stamp.sec = sec;
  stamp.nanosec = nsec;

  // /clock
  rosgraph_msgs::msg::Clock clk;
  clk.clock = stamp;
  clock_pub_->publish(clk);

  // /dog/joint_states
  sensor_msgs::msg::JointState js;
  js.header.stamp = stamp;
  js.name = policy_runner_.joint_names();
  js.position.resize(12);
  js.velocity.resize(12);
  for (int i = 0; i < 12; ++i) {
    js.position[i] = data_->qpos[policy_runner_.jnt_qpos_adr()[i]];
    js.velocity[i] = data_->qvel[policy_runner_.jnt_dof_adr()[i]];
  }
  joint_pub_->publish(js);

  // /dog/imu
  sensor_msgs::msg::Imu imu;
  imu.header.stamp = stamp;
  imu.header.frame_id = "dog/base_link";
  const int rq = policy_runner_.root_qpos_adr();
  imu.orientation.w = data_->qpos[rq + 3];
  imu.orientation.x = data_->qpos[rq + 4];
  imu.orientation.y = data_->qpos[rq + 5];
  imu.orientation.z = data_->qpos[rq + 6];
  const int gadr = policy_runner_.imu_ang_vel_adr();
  imu.angular_velocity.x = data_->sensordata[gadr + 0];
  imu.angular_velocity.y = data_->sensordata[gadr + 1];
  imu.angular_velocity.z = data_->sensordata[gadr + 2];
  if (policy_runner_.imu_lin_acc_adr() >= 0) {
    const int aadr = policy_runner_.imu_lin_acc_adr();
    imu.linear_acceleration.x = data_->sensordata[aadr + 0];
    imu.linear_acceleration.y = data_->sensordata[aadr + 1];
    imu.linear_acceleration.z = data_->sensordata[aadr + 2];
  }
  imu.orientation_covariance[0] = 0.005;
  imu.orientation_covariance[4] = 0.005;
  imu.orientation_covariance[8] = 0.01;
  imu.angular_velocity_covariance[0] = 0.005;
  imu.angular_velocity_covariance[4] = 0.005;
  imu.angular_velocity_covariance[8] = 0.005;
  imu.linear_acceleration_covariance[0] = 0.05;
  imu.linear_acceleration_covariance[4] = 0.05;
  imu.linear_acceleration_covariance[8] = 0.05;
  imu_pub_->publish(imu);

  DogMode mode_snap;
  bool failure_snap;
  {
    std::lock_guard<std::mutex> lock(cmd_mutex_);
    mode_snap = policy_runner_.mode();
    failure_snap = policy_runner_.had_failure_contact();
  }

  // /dog/jump_state
  std_msgs::msg::String st;
  st.data = mode_to_string(mode_snap);
  jump_state_pub_->publish(st);

  // /ground_truth/dog/odom
  nav_msgs::msg::Odometry gt_dog;
  gt_dog.header.stamp = stamp;
  gt_dog.header.frame_id = "map";
  gt_dog.child_frame_id = "dog/base_link";
  gt_dog.pose.pose.position.x = data_->qpos[rq + 0];
  gt_dog.pose.pose.position.y = data_->qpos[rq + 1];
  gt_dog.pose.pose.position.z = data_->qpos[rq + 2];
  gt_dog.pose.pose.orientation = imu.orientation;
  const int rv = policy_runner_.root_dof_adr();
  gt_dog.twist.twist.linear.x = data_->qvel[rv + 0];
  gt_dog.twist.twist.linear.y = data_->qvel[rv + 1];
  gt_dog.twist.twist.linear.z = data_->qvel[rv + 2];
  gt_dog.twist.twist.angular.x = data_->qvel[rv + 3];
  gt_dog.twist.twist.angular.y = data_->qvel[rv + 4];
  gt_dog.twist.twist.angular.z = data_->qvel[rv + 5];
  gt_dog_odom_pub_->publish(gt_dog);

  // /bird/odom (GT + VIO drift) and /ground_truth/bird/odom
  auto fill_bird = [&](const BirdPose& bp) {
    nav_msgs::msg::Odometry odom;
    odom.header.stamp = stamp;
    odom.header.frame_id = "map";
    odom.child_frame_id = "bird/base_link";
    odom.pose.pose.position.x = bp.pos[0];
    odom.pose.pose.position.y = bp.pos[1];
    odom.pose.pose.position.z = bp.pos[2];
    odom.pose.pose.orientation.w = bp.quat[0];
    odom.pose.pose.orientation.x = bp.quat[1];
    odom.pose.pose.orientation.y = bp.quat[2];
    odom.pose.pose.orientation.z = bp.quat[3];
    odom.twist.twist.linear.x = bp.lin_vel[0];
    odom.twist.twist.linear.y = bp.lin_vel[1];
    odom.twist.twist.linear.z = bp.lin_vel[2];
    odom.twist.twist.angular.x = bp.ang_vel[0];
    odom.twist.twist.angular.y = bp.ang_vel[1];
    odom.twist.twist.angular.z = bp.ang_vel[2];
    return odom;
  };
  const auto bird_odom_msg = fill_bird(bird_ctrl_.noisy_odom_pose(data_));
  bird_odom_pub_->publish(bird_odom_msg);
  if (tf_broadcaster_) {
    geometry_msgs::msg::TransformStamped bt;
    bt.header = bird_odom_msg.header;
    bt.child_frame_id = bird_odom_msg.child_frame_id;
    bt.transform.translation.x = bird_odom_msg.pose.pose.position.x;
    bt.transform.translation.y = bird_odom_msg.pose.pose.position.y;
    bt.transform.translation.z = bird_odom_msg.pose.pose.position.z;
    bt.transform.rotation = bird_odom_msg.pose.pose.orientation;
    tf_broadcaster_->sendTransform(bt);
  }
  gt_bird_odom_pub_->publish(fill_bird(bird_ctrl_.ground_truth_pose(data_)));

  // /ground_truth/failure_contact
  std_msgs::msg::Bool fc;
  fc.data = failure_snap;
  gt_failure_pub_->publish(fc);
}

}  // namespace dog_bird_sim

RCLCPP_COMPONENTS_REGISTER_NODE(dog_bird_sim::MujocoSimNode)
