#include "dog_bird_sim/policy_runner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "dog_bird_sim/dc_motor.hpp"

namespace dog_bird_sim {

namespace {
constexpr double kStepDt = 0.02;        // 50 Hz control step (4 * 0.005 s)
constexpr double kWalkScale = 0.25;
constexpr double kJumpScale = 0.50;
constexpr double kJumpClip = 6.0;
constexpr double kPhasePeriod = 0.6;
constexpr double kGo2BodyWeightN = 15.0 * 9.81;  // 147.15 N

double wrap_to_pi(double a) {
  a = std::fmod(a + M_PI, 2.0 * M_PI);
  if (a < 0.0) a += 2.0 * M_PI;
  return a - M_PI;
}

double yaw_from_xmat(const mjtNum* mat) {
  // mat is row-major 3x3: mat[3*1 + 0] = R(1,0), mat[3*0 + 0] = R(0,0)
  return std::atan2(mat[3], mat[0]);
}

bool is_failure_contact_geom_name(const std::string& raw) {
  // Exact match to dogbird_training/jump_rules.py:is_failure_contact_geom
  std::string name = raw;
  const auto slash = name.rfind('/');
  if (slash != std::string::npos) name = name.substr(slash + 1);
  if (name.find("collision") == std::string::npos) return false;
  if (name.find("foot") != std::string::npos || name.find("calf2") != std::string::npos) {
    return false;
  }
  return name.find("base") != std::string::npos ||
         name.find("hip") != std::string::npos ||
         name.find("thigh") != std::string::npos ||
         name.find("calf1") != std::string::npos;
}

double default_pos_for_joint(const std::string& jname) {
  // Exact Unitree go2_constants.py init_state.joint_pos (verified against sim2sim.py):
  // FL/RL hip = -0.1, FR/RR hip = +0.1, all thighs = 0.9, all calves = -1.8
  std::string s = jname;
  const auto slash = s.rfind('/');
  if (slash != std::string::npos) s = s.substr(slash + 1);
  if (s == "FL_hip_joint" || s == "RL_hip_joint") return -0.1;
  if (s == "FR_hip_joint" || s == "RR_hip_joint") return 0.1;
  if (s.find("thigh_joint") != std::string::npos) return 0.9;
  if (s.find("calf_joint") != std::string::npos) return -1.8;
  return 0.0;
}
}  // namespace

PolicyRunner::PolicyRunner()
    : ort_env_(ORT_LOGGING_LEVEL_WARNING, "dog_bird_sim") {
  // 25 (x) x 11 (y) grid matching np.meshgrid(xs, ys, indexing="xy").ravel() in sim2sim.py
  grid_x_.reserve(275);
  grid_y_.reserve(275);
  for (int iy = 0; iy < 11; ++iy) {
    const double gy = -0.5 + 0.1 * iy;
    for (int ix = 0; ix < 25; ++ix) {
      const double gx = -1.2 + 0.1 * ix;
      grid_x_.push_back(gx);
      grid_y_.push_back(gy);
    }
  }
}

void PolicyRunner::bind(
    const mjModel* model,
    const RobotConfig& cfg,
    const std::string& prefix) {
  validate_model_limits(model, cfg, prefix);

  base_body_id_ = mj_name2id(model, mjOBJ_BODY, (prefix + "base_link").c_str());
  if (base_body_id_ < 0) {
    throw std::runtime_error("PolicyRunner: missing body " + prefix + "base_link");
  }
  terrain_body_id_ = mj_name2id(model, mjOBJ_BODY, "terrain");
  scan_site_id_ = mj_name2id(model, mjOBJ_SITE, (prefix + "scan_center").c_str());

  const int root_jnt = model->body_jntadr[base_body_id_];
  root_qpos_adr_ = model->jnt_qposadr[root_jnt];
  root_dof_adr_ = model->jnt_dofadr[root_jnt];

  const int gyro_id = mj_name2id(model, mjOBJ_SENSOR, (prefix + "imu_ang_vel").c_str());
  if (gyro_id < 0) {
    throw std::runtime_error("PolicyRunner: missing sensor " + prefix + "imu_ang_vel");
  }
  imu_ang_vel_adr_ = model->sensor_adr[gyro_id];
  const int acc_id = mj_name2id(model, mjOBJ_SENSOR, (prefix + "imu_lin_acc").c_str());
  imu_lin_acc_adr_ = (acc_id >= 0) ? model->sensor_adr[acc_id] : -1;

  // Resolve 12 Go2 hinge joints in exact XML order (matching mjlab Entity.joint_names).
  joint_names_.clear();
  int idx = 0;
  for (int j = 0; j < model->njnt; ++j) {
    if (model->jnt_type[j] != mjJNT_HINGE) continue;
    const char* raw = mj_id2name(model, mjOBJ_JOINT, j);
    if (!raw) continue;
    std::string jname(raw);
    if (!prefix.empty() && jname.rfind(prefix, 0) != 0) continue;
    if (!group_for_joint(jname).has_value()) continue;
    if (idx >= 12) throw std::runtime_error("PolicyRunner: more than 12 Go2 hinge joints");
    joint_names_.push_back(jname);
    jnt_qpos_adr_[idx] = model->jnt_qposadr[j];
    jnt_dof_adr_[idx] = model->jnt_dofadr[j];
    default_jnt_pos_[idx] = default_pos_for_joint(jname);
    ++idx;
  }
  if (idx != 12) {
    throw std::runtime_error("PolicyRunner: expected 12 Go2 hinge joints, found " + std::to_string(idx));
  }

  // Bind Go2 actuators -> joint indices and DC-motor gains/limits from RobotConfig & robot.py.
  int act_idx = 0;
  for (int a = 0; a < model->nu; ++a) {
    if (model->actuator_trntype[a] != mjTRN_JOINT) continue;
    const int j_id = model->actuator_trnid[2 * a + 0];
    if (j_id < 0 || model->jnt_type[j_id] != mjJNT_HINGE) continue;
    const char* raw = mj_id2name(model, mjOBJ_JOINT, j_id);
    if (!raw) continue;
    std::string jname(raw);
    if (!prefix.empty() && jname.rfind(prefix, 0) != 0) continue;
    auto it = std::find(joint_names_.begin(), joint_names_.end(), jname);
    if (it == joint_names_.end()) continue;
    if (act_idx >= 12) throw std::runtime_error("PolicyRunner: more than 12 Go2 actuators");

    const int ji = static_cast<int>(std::distance(joint_names_.begin(), it));
    const std::string group = *group_for_joint(jname);
    const auto& lim = cfg.joints.at(group);

    act_ids_[act_idx] = a;
    act_jnt_idx_[act_idx] = ji;
    kp_[act_idx] = (group == "calf") ? 40.0 : 20.0;
    kd_[act_idx] = (group == "calf") ? 2.0 : 1.0;
    effort_lim_[act_idx] = lim.torque_nm;
    vel_lim_[act_idx] = lim.velocity_rad_s;
    sat_effort_[act_idx] = 2.0 * lim.torque_nm;
    ++act_idx;
  }
  if (act_idx != 12) {
    throw std::runtime_error("PolicyRunner: expected 12 Go2 actuators, found " + std::to_string(act_idx));
  }

  // Cache failure contact geom IDs and foot collision geom IDs.
  failure_geom_ids_.clear();
  for (int g = 0; g < model->ngeom; ++g) {
    const char* gname = mj_id2name(model, mjOBJ_GEOM, g);
    if (gname && is_failure_contact_geom_name(gname)) {
      failure_geom_ids_.push_back(g);
    }
  }
  const std::array<const char*, 4> foot_names = {
      "FL_foot_collision", "FR_foot_collision", "RL_foot_collision", "RR_foot_collision"};
  for (size_t i = 0; i < 4; ++i) {
    foot_geom_ids_[i] = mj_name2id(model, mjOBJ_GEOM, (prefix + foot_names[i]).c_str());
  }

  q_target_jnt_ = default_jnt_pos_;
  last_action_.fill(0.0);
}

void PolicyRunner::load_slot(
    OnnxPolicySlot& slot, const std::string& onnx_path, Ort::SessionOptions& opts) {
  slot = OnnxPolicySlot{};
  if (onnx_path.empty()) return;
  Ort::AllocatorWithDefaultOptions alloc;
  slot.session = std::make_unique<Ort::Session>(ort_env_, onnx_path.c_str(), opts);
  slot.obs_in_name = slot.session->GetInputNameAllocated(0, alloc).get();
  slot.act_out_name = slot.session->GetOutputNameAllocated(0, alloc).get();

  const size_t n_in = slot.session->GetInputCount();
  const size_t n_out = slot.session->GetOutputCount();
  for (size_t i = 1; i < n_in; ++i) {
    std::string name = slot.session->GetInputNameAllocated(i, alloc).get();
    if (name == "h_in" || name.find("hidden") != std::string::npos) {
      slot.h_in_name = name;
      auto shape = slot.session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
      slot.h_shape.clear();
      size_t total = 1;
      for (int64_t d : shape) {
        const int64_t dim = (d > 0) ? d : 1;
        slot.h_shape.push_back(dim);
        total *= static_cast<size_t>(dim);
      }
      slot.h_state.assign(total, 0.0f);
      break;
    }
  }
  for (size_t o = 1; o < n_out; ++o) {
    std::string name = slot.session->GetOutputNameAllocated(o, alloc).get();
    if (name == "h_out" || name.find("hidden") != std::string::npos) {
      slot.h_out_name = name;
      break;
    }
  }
  slot.is_recurrent = (!slot.h_in_name.empty() && !slot.h_out_name.empty() && !slot.h_state.empty());
}

void PolicyRunner::reset_hidden_states() {
  walk_slot_.reset_hidden();
  jump_slot_.reset_hidden();
  stepup_slot_.reset_hidden();
  runup_slot_.reset_hidden();
  runup_stepup_slot_.reset_hidden();
  recovery_slot_.reset_hidden();
}

std::array<double, 12> PolicyRunner::run_slot(
    OnnxPolicySlot& slot, std::vector<float>& obs, Ort::MemoryInfo& mem_info) {
  std::array<double, 12> out{};
  std::array<int64_t, 2> obs_shape{1, static_cast<int64_t>(obs.size())};
  if (slot.is_recurrent) {
    std::vector<Ort::Value> in_tensors;
    in_tensors.reserve(2);
    in_tensors.push_back(
        Ort::Value::CreateTensor<float>(mem_info, obs.data(), obs.size(), obs_shape.data(), 2));
    in_tensors.push_back(Ort::Value::CreateTensor<float>(
        mem_info, slot.h_state.data(), slot.h_state.size(), slot.h_shape.data(), slot.h_shape.size()));
    const char* in_names[] = {slot.obs_in_name.c_str(), slot.h_in_name.c_str()};
    const char* out_names[] = {slot.act_out_name.c_str(), slot.h_out_name.c_str()};
    auto outputs = slot.session->Run(
        Ort::RunOptions{nullptr}, in_names, in_tensors.data(), 2, out_names, 2);
    const size_t act_count = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    const float* act = outputs[0].GetTensorData<float>();
    for (int i = 0; i < 12 && static_cast<size_t>(i) < act_count; ++i) {
      out[i] = std::isfinite(act[i]) ? static_cast<double>(act[i]) : 0.0;
    }
    const size_t h_count = outputs[1].GetTensorTypeAndShapeInfo().GetElementCount();
    if (h_count == slot.h_state.size()) {
      const float* h_next = outputs[1].GetTensorData<float>();
      for (size_t i = 0; i < slot.h_state.size(); ++i) {
        slot.h_state[i] = std::isfinite(h_next[i]) ? h_next[i] : 0.0f;
      }
    } else {
      slot.reset_hidden();
    }
    return out;
  }

  Ort::Value in_tensor =
      Ort::Value::CreateTensor<float>(mem_info, obs.data(), obs.size(), obs_shape.data(), 2);
  const char* in_names[] = {slot.obs_in_name.c_str()};
  const char* out_names[] = {slot.act_out_name.c_str()};
  auto outputs = slot.session->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);
  const float* act = outputs[0].GetTensorData<float>();
  for (int i = 0; i < 12; ++i) {
    out[i] = std::isfinite(act[i]) ? static_cast<double>(act[i]) : 0.0;
  }
  return out;
}

void PolicyRunner::load_policies(
    const std::string& walk_onnx,
    const std::string& jump_onnx,
    const std::string& stepup_onnx,
    const std::string& runup_onnx,
    const std::string& recovery_onnx,
    const std::string& runup_stepup_onnx) {
  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(1);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

  load_slot(walk_slot_, walk_onnx, opts);
  load_slot(jump_slot_, jump_onnx, opts);
  load_slot(stepup_slot_, stepup_onnx, opts);
  load_slot(runup_slot_, runup_onnx, opts);
  load_slot(runup_stepup_slot_, runup_stepup_onnx, opts);
  load_slot(recovery_slot_, recovery_onnx, opts);
  if (recovery_slot_.session) {
    fall_recovery_enabled_ = true;
  }
}

void PolicyRunner::reset(const mjModel* model, mjData* data, double x, double y, double z, double yaw) {
  (void)model;
  data->qpos[root_qpos_adr_ + 0] = x;
  data->qpos[root_qpos_adr_ + 1] = y;
  data->qpos[root_qpos_adr_ + 2] = z;
  data->qpos[root_qpos_adr_ + 3] = std::cos(0.5 * yaw);
  data->qpos[root_qpos_adr_ + 4] = 0.0;
  data->qpos[root_qpos_adr_ + 5] = 0.0;
  data->qpos[root_qpos_adr_ + 6] = std::sin(0.5 * yaw);
  for (int i = 0; i < 6; ++i) data->qvel[root_dof_adr_ + i] = 0.0;
  for (int i = 0; i < 12; ++i) {
    data->qpos[jnt_qpos_adr_[i]] = default_jnt_pos_[i];
    data->qvel[jnt_dof_adr_[i]] = 0.0;
  }
  q_target_jnt_ = default_jnt_pos_;
  last_action_.fill(0.0);
  mode_ = DogMode::IDLE;
  walk_cmd_ = {};
  walk_time_s_ = 0.0;
  jump_step_count_ = 0;
  jump_session_selected_ = false;
  use_stepup_session_ = false;
  use_runup_session_ = false;
  use_runup_stepup_session_ = false;
  runup_standup_steps_remaining_ = 0;
  had_failure_contact_ = false;
  fall_detect_s_ = 0.0;
  recovery_upright_s_ = 0.0;
  recovery_count_ = 0;
  safety_telemetry_ = {};
  reset_hidden_states();
}

bool PolicyRunner::update_fall_recovery_state(double proj_gz, double base_height_m, double dt_s) {
  constexpr double kFallProjGzThresh = -0.40;   // tilt > ~66 deg
  constexpr double kFallHeightThresh = 0.14;    // m above ground
  constexpr double kFallEnterHoldS = 0.25;
  constexpr double kRecoverProjGzThresh = -0.92;
  constexpr double kRecoverHeightThresh = 0.24;
  constexpr double kRecoverExitHoldS = 0.50;

  if (!fall_recovery_enabled_) {
    return false;
  }
  if (!std::isfinite(proj_gz) || !std::isfinite(base_height_m) || !std::isfinite(dt_s) || dt_s < 0.0) {
    return mode_ == DogMode::FALL_RECOVERY;
  }

  if (mode_ == DogMode::FALL_RECOVERY) {
    if (proj_gz < kRecoverProjGzThresh && base_height_m > kRecoverHeightThresh) {
      recovery_upright_s_ += dt_s;
      if (recovery_upright_s_ >= kRecoverExitHoldS) {
        mode_ = DogMode::WALK;
        last_action_.fill(0.0);
        reset_hidden_states();
        fall_detect_s_ = 0.0;
        recovery_upright_s_ = 0.0;
        return false;
      }
    } else {
      recovery_upright_s_ = 0.0;
    }
    return true;
  }

  // Only monitor falls during WALK, IDLE, or settled JUMP_GO (not mid-flight takeoff/run-up pitch).
  if (mode_ == DogMode::JUMP_HOLD || (mode_ == DogMode::JUMP_GO && jump_step_count_ < 180)) {
    fall_detect_s_ = 0.0;
    return false;
  }

  if (proj_gz > kFallProjGzThresh || base_height_m < kFallHeightThresh) {
    fall_detect_s_ += dt_s;
    if (fall_detect_s_ >= kFallEnterHoldS) {
      mode_ = DogMode::FALL_RECOVERY;
      last_action_.fill(0.0);
      reset_hidden_states();
      fall_detect_s_ = 0.0;
      recovery_upright_s_ = 0.0;
      ++recovery_count_;
      return true;
    }
  } else {
    fall_detect_s_ = 0.0;
  }
  return false;
}

void PolicyRunner::set_sim2real_perturb(const Sim2RealPerturbConfig& cfg, mjModel* model) {
  perturb_cfg_ = cfg;
  const int eff_delay = cfg.enabled ? std::max(0, cfg.actuator_delay_steps) : 0;
  action_delay_buf_.reset(eff_delay);
  if (model != nullptr) {
    if (!has_orig_foot_friction_) {
      for (int i = 0; i < 4; ++i) {
        if (foot_geom_ids_[i] >= 0) {
          orig_foot_friction_[i] = model->geom_friction[3 * foot_geom_ids_[i] + 0];
        }
      }
      has_orig_foot_friction_ = true;
    }
    const double eff_fric = cfg.enabled ? std::max(0.05, cfg.friction_scale) : 1.0;
    for (int i = 0; i < 4; ++i) {
      if (foot_geom_ids_[i] >= 0) {
        model->geom_friction[3 * foot_geom_ids_[i] + 0] = orig_foot_friction_[i] * eff_fric;
      }
    }
  }
}

void PolicyRunner::set_walk_cmd(const WalkCmd& cmd) {
  walk_cmd_ = cmd;
  const bool moving = (std::hypot(cmd.vx, cmd.vy) > 1e-3 || std::abs(cmd.wz) > 1e-3);
  if (mode_ == DogMode::IDLE || (mode_ == DogMode::JUMP_GO && moving && jump_step_count_ >= 100)) {
    const bool from_jump = (mode_ == DogMode::JUMP_GO);
    mode_ = DogMode::WALK;
    last_action_.fill(0.0);
    reset_hidden_states();
    if (from_jump) {
      // Brief 0.30 s upright stand-up blend from jump landing crouch before walk_rough_v2 steps off.
      runup_standup_steps_remaining_ = 15;
    }
  }
}

void PolicyRunner::set_frozen_map(const grid_map_msgs::msg::GridMap& map) {
  map_res_ = map.info.resolution;
  map_len_x_ = map.info.length_x;
  map_len_y_ = map.info.length_y;
  map_center_x_ = map.info.pose.position.x;
  map_center_y_ = map.info.pose.position.y;

  int elev_idx = -1, var_idx = -1;
  for (size_t i = 0; i < map.layers.size(); ++i) {
    if (map.layers[i] == "elevation") elev_idx = static_cast<int>(i);
    if (map.layers[i] == "variance") var_idx = static_cast<int>(i);
  }
  if (elev_idx < 0 || static_cast<size_t>(elev_idx) >= map.data.size()) {
    return;
  }
  const auto& elev_arr = map.data[elev_idx];
  if (elev_arr.layout.dim.size() < 2) return;
  // grid_map stores column-major [col_index, row_index] with dim[0]=cols, dim[1]=rows (or standard Eigen layout).
  map_cols_ = static_cast<int>(elev_arr.layout.dim[0].size);
  map_rows_ = static_cast<int>(elev_arr.layout.dim[1].size);
  map_elev_ = elev_arr.data;
  if (var_idx >= 0 && static_cast<size_t>(var_idx) < map.data.size()) {
    map_var_ = map.data[var_idx].data;
  } else {
    map_var_.assign(map_elev_.size(), 0.0f);
  }
  has_frozen_map_ = (map_rows_ > 0 && map_cols_ > 0 &&
                     static_cast<int>(map_elev_.size()) == map_rows_ * map_cols_);
}

bool PolicyRunner::lookup_frozen_map(double wx, double wy, double& elev_out, double& var_out) const {
  if (!has_frozen_map_) return false;
  // Standard grid_map_msgs convention: row 0 = +x max edge (center_x + len_x/2), col 0 = +y max edge (center_y + len_y/2).
  const double dx = (map_center_x_ + 0.5 * map_len_x_) - wx;
  const double dy = (map_center_y_ + 0.5 * map_len_y_) - wy;
  const int r = static_cast<int>(std::floor(dx / map_res_));
  const int c = static_cast<int>(std::floor(dy / map_res_));
  if (r < 0 || r >= map_rows_ || c < 0 || c >= map_cols_) return false;
  const int idx = c * map_rows_ + r;
  const float e = map_elev_[idx];
  if (!std::isfinite(e)) return false;
  elev_out = static_cast<double>(e);
  var_out = (idx < static_cast<int>(map_var_.size()) && std::isfinite(map_var_[idx]))
                ? static_cast<double>(map_var_[idx])
                : 0.0;
  return true;
}

void PolicyRunner::trigger_jump(const JumpTarget& target) {
  if (mode_ == DogMode::FALL_RECOVERY) {
    return;
  }
  jump_target_ = target;
  jump_step_count_ = 0;
  jump_session_selected_ = false;
  use_stepup_session_ = false;
  use_runup_session_ = false;
  use_runup_stepup_session_ = false;
  runup_standup_steps_remaining_ = 0;
  last_action_.fill(0.0);
  had_failure_contact_ = false;
  mode_ = DogMode::JUMP_HOLD;
}

void PolicyRunner::begin_pre_runup_standup() {
  runup_standup_steps_remaining_ = kRunupStandupSteps;
  last_action_.fill(0.0);
}

bool PolicyRunner::advance_pre_runup_standup() {
  if (runup_standup_steps_remaining_ <= 0) {
    return false;
  }
  q_target_jnt_ = default_jnt_pos_;
  last_action_.fill(0.0);
  --runup_standup_steps_remaining_;
  return true;
}

void PolicyRunner::set_mode(DogMode mode) {
  if (mode != mode_) {
    last_action_.fill(0.0);
    reset_hidden_states();
  }
  mode_ = mode;
}

std::vector<float> PolicyRunner::build_walk_obs(const mjData* data) const {
  std::vector<float> obs;
  obs.reserve(47);
  // 0..2: base_ang_vel
  for (int i = 0; i < 3; ++i) obs.push_back(static_cast<float>(data->sensordata[imu_ang_vel_adr_ + i]));
  // 3..5: projected_gravity = R^T * [0, 0, -1] = [-R(2,0), -R(2,1), -R(2,2)]
  const mjtNum* R = &data->xmat[9 * base_body_id_];
  obs.push_back(static_cast<float>(-R[6]));
  obs.push_back(static_cast<float>(-R[7]));
  obs.push_back(static_cast<float>(-R[8]));
  // 6..8: twist command
  obs.push_back(static_cast<float>(walk_cmd_.vx));
  obs.push_back(static_cast<float>(walk_cmd_.vy));
  obs.push_back(static_cast<float>(walk_cmd_.wz));
  // 9..10: gait phase (zeroed when standing)
  if (std::hypot(walk_cmd_.vx, walk_cmd_.vy) < 0.05 && std::abs(walk_cmd_.wz) < 0.05) {
    obs.push_back(0.0f);
    obs.push_back(0.0f);
  } else {
    const double ang = 2.0 * M_PI * std::fmod(walk_time_s_, kPhasePeriod) / kPhasePeriod;
    obs.push_back(static_cast<float>(std::sin(ang)));
    obs.push_back(static_cast<float>(std::cos(ang)));
  }
  // 11..22: joint_pos_rel
  for (int i = 0; i < 12; ++i) {
    obs.push_back(static_cast<float>(data->qpos[jnt_qpos_adr_[i]] - default_jnt_pos_[i]));
  }
  // 23..34: joint_vel
  for (int i = 0; i < 12; ++i) {
    obs.push_back(static_cast<float>(data->qvel[jnt_dof_adr_[i]]));
  }
  // 35..46: last_action
  for (int i = 0; i < 12; ++i) {
    obs.push_back(static_cast<float>(last_action_[i]));
  }
  return obs;
}

void PolicyRunner::sample_height_grid(
    const mjModel* model,
    const mjData* data,
    bool use_raycast_fallback,
    float* hgrid_out,
    float* unc_out) const {
  double sx, sy, sz, yaw;
  if (scan_site_id_ >= 0) {
    sx = data->site_xpos[3 * scan_site_id_ + 0];
    sy = data->site_xpos[3 * scan_site_id_ + 1];
    sz = data->site_xpos[3 * scan_site_id_ + 2];
    yaw = yaw_from_xmat(&data->site_xmat[9 * scan_site_id_]);
  } else {
    const mjtNum* R = &data->xmat[9 * base_body_id_];
    yaw = yaw_from_xmat(R);
    sx = data->qpos[root_qpos_adr_ + 0] + 0.7 * std::cos(yaw);
    sy = data->qpos[root_qpos_adr_ + 1] + 0.7 * std::sin(yaw);
    sz = data->qpos[root_qpos_adr_ + 2];
  }
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  const mjtByte geomgroup[6] = {1, 0, 0, 0, 0, 0};
  const mjtNum vec[3] = {0.0, 0.0, -1.0};

  for (size_t i = 0; i < grid_x_.size(); ++i) {
    const double wx = sx + c * grid_x_[i] - s * grid_y_[i];
    const double wy = sy + s * grid_x_[i] + c * grid_y_[i];

    if (!use_raycast_fallback) {
      double elev = 0.0, var = 0.0;
      if (has_frozen_map_ && lookup_frozen_map(wx, wy, elev, var)) {
        const double dist = sz - elev;
        if (dist < 0.0) {
          // Match MuJoCo/Warp mj_ray: ray origin inside a raised solid (elev > sz) returns 0.0.
          hgrid_out[i] = 0.0f;
        } else if (dist > max_distance_) {
          hgrid_out[i] = 1.0f;
        } else {
          hgrid_out[i] = static_cast<float>(dist / max_distance_);
        }
        unc_out[i] = static_cast<float>(std::clamp(std::sqrt(std::max(0.0, var)), 0.0, 1.0));
      } else {
        // Never silently fall back to ground-truth mj_ray at runtime.
        hgrid_out[i] = use_runup_stepup_session_ ? 0.45f : 1.0f;
        unc_out[i] = use_runup_stepup_session_ ? 0.02f : 1.0f;
      }
      if (use_runup_stepup_session_) {
        // Keep uncertainty inside map_synthesis_calibration.yaml [0.01, 0.025] so shadowed pit cells
        // never inject a +250-sigma OOD spike into EmpiricalNormalization.
        unc_out[i] = std::clamp(unc_out[i], 0.01f, 0.025f);
      }
    } else {
      mjtNum pnt[3] = {wx, wy, sz};
      int geomid = -1;
      mjtNum dist = mj_ray(model, data, pnt, vec, geomgroup, 1, -1, &geomid, nullptr);
      if (dist < 0.0) {
        pnt[0] += 1e-6;
        dist = mj_ray(model, data, pnt, vec, geomgroup, 1, -1, &geomid, nullptr);
      }
      if (dist < 0.0 || dist > max_distance_) {
        hgrid_out[i] = 1.0f;
      } else {
        hgrid_out[i] = static_cast<float>(dist / max_distance_);
      }
      unc_out[i] = 0.0f;
    }
  }
}

std::vector<float> PolicyRunner::build_jump_obs(
    const mjModel* model, const mjData* data, bool use_raycast_fallback) const {
  std::vector<float> obs(596, 0.0f);
  // 0..2: base_ang_vel
  for (int i = 0; i < 3; ++i) obs[i] = static_cast<float>(data->sensordata[imu_ang_vel_adr_ + i]);
  // 3..5: projected_gravity
  const mjtNum* R = &data->xmat[9 * base_body_id_];
  obs[3] = static_cast<float>(-R[6]);
  obs[4] = static_cast<float>(-R[7]);
  obs[5] = static_cast<float>(-R[8]);
  // 6..9: jump_command [go, x_b, y_b, yaw_b]
  const float ep_time = static_cast<float>(jump_step_count_) * static_cast<float>(kStepDt);
  const float go = (ep_time >= static_cast<float>(jump_target_.hold_time_s)) ? 1.0f : 0.0f;
  const double yaw = yaw_from_xmat(R);
  const double dx = jump_target_.x - data->qpos[root_qpos_adr_ + 0];
  const double dy = jump_target_.y - data->qpos[root_qpos_adr_ + 1];
  const double c = std::cos(yaw), s = std::sin(yaw);
  obs[6] = go;
  obs[7] = static_cast<float>(c * dx + s * dy);
  obs[8] = static_cast<float>(-s * dx + c * dy);
  obs[9] = static_cast<float>(wrap_to_pi(jump_target_.yaw - yaw));
  // 10..21: joint_pos_rel
  for (int i = 0; i < 12; ++i) {
    obs[10 + i] = static_cast<float>(data->qpos[jnt_qpos_adr_[i]] - default_jnt_pos_[i]);
  }
  // 22..33: joint_vel
  for (int i = 0; i < 12; ++i) {
    obs[22 + i] = static_cast<float>(data->qvel[jnt_dof_adr_[i]]);
  }
  // 34..45: last_action
  for (int i = 0; i < 12; ++i) {
    obs[34 + i] = static_cast<float>(last_action_[i]);
  }
  // 46..320: height_grid (275), 321..595: uncertainty (275)
  sample_height_grid(model, data, use_raycast_fallback, &obs[46], &obs[321]);
  return obs;
}

void PolicyRunner::compute_control_step(
    const mjModel* model, const mjData* data, bool use_raycast_fallback) {
  // Check automatic fall-recovery hysteresis before dispatching active skill.
  if (fall_recovery_enabled_ && base_body_id_ >= 0) {
    const mjtNum* R = &data->xmat[9 * base_body_id_];
    const double proj_gz = -R[8];
    const double wx = data->qpos[root_qpos_adr_ + 0];
    const double wy = data->qpos[root_qpos_adr_ + 1];
    const double wz = data->qpos[root_qpos_adr_ + 2];
    double base_height_m = stand_z_;
    double min_foot_z = std::numeric_limits<double>::infinity();
    for (int f = 0; f < 4; ++f) {
      if (foot_geom_ids_[f] >= 0) {
        min_foot_z = std::min(min_foot_z, static_cast<double>(data->geom_xpos[3 * foot_geom_ids_[f] + 2]));
      }
    }
    if (std::isfinite(min_foot_z)) {
      base_height_m = wz - min_foot_z;
    } else {
      double ground_z = 0.0;
      double var_unused = 0.0;
      if (lookup_frozen_map(wx, wy, ground_z, var_unused)) {
        base_height_m = wz - ground_z;
      }
    }
    update_fall_recovery_state(proj_gz, base_height_m, kStepDt);
  }

  if (mode_ == DogMode::IDLE) {
    q_target_jnt_ = default_jnt_pos_;
    return;
  }

  Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  if (mode_ == DogMode::FALL_RECOVERY) {
    if (!recovery_slot_.session) {
      q_target_jnt_ = default_jnt_pos_;
      return;
    }
    const WalkCmd saved_cmd = walk_cmd_;
    walk_cmd_ = {0.0, 0.0, 0.0};
    auto obs = build_walk_obs(data);
    walk_cmd_ = saved_cmd;
    auto act = run_slot(recovery_slot_, obs, mem_info);
    for (int i = 0; i < 12; ++i) {
      last_action_[i] = act[i];
      q_target_jnt_[i] = default_jnt_pos_[i] + kWalkScale * act[i];
    }
    return;
  }

  if (mode_ == DogMode::WALK) {
    if (advance_pre_runup_standup()) {
      return;
    }
    if (!walk_slot_.session) {
      q_target_jnt_ = default_jnt_pos_;
      return;
    }
    auto obs = build_walk_obs(data);
    auto act = run_slot(walk_slot_, obs, mem_info);
    for (int i = 0; i < 12; ++i) {
      last_action_[i] = act[i];
      q_target_jnt_[i] = default_jnt_pos_[i] + kWalkScale * act[i];
    }
    walk_time_s_ += kStepDt;
    return;
  }

  // JUMP_HOLD or JUMP_GO
  if (!jump_session_selected_) {
    const double takeoff_ground_z = data->qpos[root_qpos_adr_ + 2] - stand_z_;
    const double target_dist = std::hypot(
        jump_target_.x - data->qpos[root_qpos_adr_ + 0],
        jump_target_.y - data->qpos[root_qpos_adr_ + 1]);
    const mjtNum* R_sel = &data->xmat[9 * base_body_id_];
    const double yaw_sel = yaw_from_xmat(R_sel);
    const double vx_w = data->qvel[root_dof_adr_ + 0];
    const double vy_w = data->qvel[root_dof_adr_ + 1];
    const double forward_speed = std::cos(yaw_sel) * vx_w + std::sin(yaw_sel) * vy_w;
    const bool want_runup = (jump_target_.use_runup || target_dist >= 1.80);
    const bool is_high_stepup = (jump_target_.z > takeoff_ground_z + 0.10);
    use_runup_stepup_session_ = (want_runup && is_high_stepup && runup_stepup_slot_.session != nullptr);
    use_runup_session_ = (want_runup && (use_runup_stepup_session_ || runup_slot_.session != nullptr));
    if (use_runup_session_) {
      if (forward_speed >= 0.50) {
        // ANYmal-Parkour-style live mid-stride momentum handoff: no stand-up pause, go=1.0 immediately.
        jump_target_.hold_time_s = 0.0;
        runup_standup_steps_remaining_ = 0;
        mode_ = DogMode::JUMP_GO;
      } else {
        if (jump_target_.hold_time_s > 0.30) {
          jump_target_.hold_time_s = 0.25;
        }
        begin_pre_runup_standup();
      }
    }
    use_stepup_session_ = (!use_runup_session_ && stepup_slot_.session != nullptr && jump_target_.z > takeoff_ground_z + 0.05);
    jump_session_selected_ = true;
    reset_hidden_states();
    action_delay_buf_.reset(perturb_cfg_.enabled ? std::max(0, perturb_cfg_.actuator_delay_steps) : 0);
  }
  if (advance_pre_runup_standup()) {
    return;
  }
  OnnxPolicySlot* active_slot = &jump_slot_;
  if (use_runup_stepup_session_ && runup_stepup_slot_.session) {
    active_slot = &runup_stepup_slot_;
  } else if (use_runup_session_ && runup_slot_.session) {
    active_slot = &runup_slot_;
  } else if (use_stepup_session_ && stepup_slot_.session) {
    active_slot = &stepup_slot_;
  }
  if (!active_slot->session) {
    q_target_jnt_ = default_jnt_pos_;
    return;
  }
  const float ep_time = static_cast<float>(jump_step_count_) * static_cast<float>(kStepDt);
  if (mode_ == DogMode::JUMP_HOLD && ep_time >= static_cast<float>(jump_target_.hold_time_s)) {
    mode_ = DogMode::JUMP_GO;
  }
  auto obs = build_jump_obs(model, data, use_raycast_fallback);
  auto act = run_slot(*active_slot, obs, mem_info);
  std::array<double, 12> clamped_act{};
  for (int i = 0; i < 12; ++i) {
    clamped_act[i] = std::clamp(act[i], -kJumpClip, kJumpClip);
    last_action_[i] = clamped_act[i];
  }
  const auto exec_act = perturb_cfg_.enabled ? action_delay_buf_.push_and_pop(clamped_act) : clamped_act;
  for (int i = 0; i < 12; ++i) {
    q_target_jnt_[i] = default_jnt_pos_[i] + kJumpScale * exec_act[i];
  }
  ++jump_step_count_;
}

void PolicyRunner::apply_dc_motors(const mjModel* model, mjData* data) {
  (void)model;
  double max_torque_pct = 0.0;
  double max_vel_pct = 0.0;
  double total_power_w = 0.0;
  const double eff_torque_scale = perturb_cfg_.enabled ? perturb_cfg_.torque_scale : 1.0;
  for (int i = 0; i < 12; ++i) {
    const int ji = act_jnt_idx_[i];
    const double q = data->qpos[jnt_qpos_adr_[ji]];
    const double qd = data->qvel[jnt_dof_adr_[ji]];
    double tau = dc_motor_torque(
        q, qd, q_target_jnt_[ji], kp_[i], kd_[i], effort_lim_[i], vel_lim_[i], sat_effort_[i]);
    if (eff_torque_scale != 1.0) {
      tau = apply_torque_scale(tau, eff_torque_scale, effort_lim_[i]);
    }
    data->ctrl[act_ids_[i]] = tau;
    max_torque_pct = std::max(max_torque_pct, std::abs(tau) / effort_lim_[i] * 100.0);
    max_vel_pct = std::max(max_vel_pct, std::abs(qd) / vel_lim_[i] * 100.0);
    total_power_w += std::abs(tau * qd);
  }
  safety_telemetry_.peak_torque_pct = std::max(safety_telemetry_.peak_torque_pct, max_torque_pct);
  safety_telemetry_.peak_vel_pct = std::max(safety_telemetry_.peak_vel_pct, max_vel_pct);
  safety_telemetry_.peak_power_w = std::max(safety_telemetry_.peak_power_w, total_power_w);
  const double dt = (model && model->opt.timestep > 0.0) ? static_cast<double>(model->opt.timestep) : 0.005;
  safety_telemetry_.total_energy_j += total_power_w * dt;
}

void PolicyRunner::check_contacts(const mjModel* model, const mjData* data) {
  if (terrain_body_id_ < 0) return;
  std::array<double, 4> foot_grf = {0.0, 0.0, 0.0, 0.0};
  for (int i = 0; i < data->ncon; ++i) {
    const int g1 = data->contact[i].geom1;
    const int g2 = data->contact[i].geom2;
    const bool g1_fail = std::find(failure_geom_ids_.begin(), failure_geom_ids_.end(), g1) != failure_geom_ids_.end();
    const bool g2_fail = std::find(failure_geom_ids_.begin(), failure_geom_ids_.end(), g2) != failure_geom_ids_.end();
    if ((g1_fail && model->geom_bodyid[g2] == terrain_body_id_) ||
        (g2_fail && model->geom_bodyid[g1] == terrain_body_id_)) {
      had_failure_contact_ = true;
    }
    int foot_idx = -1;
    if (model->geom_bodyid[g2] == terrain_body_id_) {
      for (int f = 0; f < 4; ++f) {
        if (foot_geom_ids_[f] >= 0 && g1 == foot_geom_ids_[f]) foot_idx = f;
      }
    } else if (model->geom_bodyid[g1] == terrain_body_id_) {
      for (int f = 0; f < 4; ++f) {
        if (foot_geom_ids_[f] >= 0 && g2 == foot_geom_ids_[f]) foot_idx = f;
      }
    }
    if (foot_idx >= 0) {
      mjtNum cforce[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      mj_contactForce(model, data, i, cforce);
      foot_grf[foot_idx] += std::sqrt(cforce[0] * cforce[0] + cforce[1] * cforce[1] + cforce[2] * cforce[2]);
    }
  }
  const double peak_foot = *std::max_element(foot_grf.begin(), foot_grf.end());
  if (peak_foot > safety_telemetry_.peak_foot_grf_n) {
    safety_telemetry_.peak_foot_grf_n = peak_foot;
    safety_telemetry_.peak_foot_grf_bw = peak_foot / kGo2BodyWeightN;
  }
}

}  // namespace dog_bird_sim
