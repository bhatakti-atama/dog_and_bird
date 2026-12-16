#pragma once

#include <algorithm>
#include <array>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include <grid_map_msgs/msg/grid_map.hpp>
#include <mujoco/mujoco.h>
#include <onnxruntime_cxx_api.h>

#include "dog_bird_sim/robot_config.hpp"

namespace dog_bird_sim {

enum class DogMode {
  IDLE = 0,
  WALK = 1,
  JUMP_HOLD = 2,
  JUMP_GO = 3,
  FALL_RECOVERY = 4,
};

struct WalkCmd {
  double vx{0.0};
  double vy{0.0};
  double wz{0.0};
};

struct JumpTarget {
  double x{0.0};
  double y{0.0};
  double z{0.0};
  double yaw{0.0};
  double hold_time_s{0.5};
  bool use_runup{false};
};

struct SafetyTelemetry {
  double peak_foot_grf_n{0.0};
  double peak_foot_grf_bw{0.0};
  double peak_torque_pct{0.0};
  double peak_vel_pct{0.0};
  double peak_power_w{0.0};
  double total_energy_j{0.0};
};

struct Sim2RealPerturbConfig {
  bool enabled{false};
  int actuator_delay_steps{0};
  double torque_scale{1.0};
  double friction_scale{1.0};
};

/// Ring-buffer action delay matching Python Sim2RealPerturbCfg and Warp DelayedJointPositionAction.
class ActionDelayBuffer {
 public:
  void reset(int delay_steps) {
    delay_steps_ = std::max(0, delay_steps);
    buf_.clear();
    std::array<double, 12> zeros{};
    zeros.fill(0.0);
    for (int i = 0; i < delay_steps_; ++i) {
      buf_.push_back(zeros);
    }
  }

  std::array<double, 12> push_and_pop(const std::array<double, 12>& act) {
    if (delay_steps_ <= 0) {
      return act;
    }
    buf_.push_back(act);
    auto out = buf_.front();
    buf_.pop_front();
    return out;
  }

 private:
  int delay_steps_{0};
  std::deque<std::array<double, 12>> buf_;
};

inline double apply_torque_scale(double tau, double torque_scale, double effort_lim) {
  return std::clamp(tau * torque_scale, -effort_lim, effort_lim);
}

/// In-process 50 Hz ONNX policy runner for both DogBird-GO2-Walk and DogBird-GO2-StandJump.
/// Runs in lockstep with the 200 Hz MuJoCo physics loop using exact sim2sim.py DC-motor math.
class PolicyRunner {
 public:
  PolicyRunner();

  /// Bind to Go2 joints, actuators, sensors, and collision geoms in `model`.
  void bind(
      const mjModel* model,
      const RobotConfig& cfg,
      const std::string& prefix = "dog/");

  /// Load ONNX policies (empty path skips loading that policy).
  void load_policies(
      const std::string& walk_onnx,
      const std::string& jump_onnx,
      const std::string& stepup_onnx = "",
      const std::string& runup_onnx = "",
      const std::string& recovery_onnx = "",
      const std::string& runup_stepup_onnx = "");

  /// Enable or disable automatic fall-recovery hysteresis monitoring (enabled automatically when recovery_onnx is loaded).
  void set_fall_recovery_enabled(bool enabled) { fall_recovery_enabled_ = enabled; }

  /// Update fall-recovery hysteresis state machine with projected gravity z and base height above ground.
  /// Enters FALL_RECOVERY when proj_gz > -0.40 or height < 0.14 m for >= 0.25 s;
  /// exits back to WALK when proj_gz < -0.92 and height > 0.28 m for >= 0.50 s.
  bool update_fall_recovery_state(double proj_gz, double base_height_m, double dt_s);
  int recovery_count() const { return recovery_count_; }

  /// Reset Dog pose to (x, y, z, yaw), default joint angles, IDLE mode.
  void reset(const mjModel* model, mjData* data, double x, double y, double z, double yaw = 0.0);

  /// Set walking velocity command (switches IDLE -> WALK if nonzero).
  void set_walk_cmd(const WalkCmd& cmd);

  /// Store a frozen GridMap (elevation + variance layers) for jump observations.
  void set_frozen_map(const grid_map_msgs::msg::GridMap& map);

  /// Trigger a standing jump (enters JUMP_HOLD with zeroed last_action, then JUMP_GO after hold_time_s).
  void trigger_jump(const JumpTarget& target);

  /// 0.40 s (20 steps @ 50 Hz) nominal upright stand-up transition before run-up JUMP_HOLD.
  static constexpr int kRunupStandupSteps = 20;
  void begin_pre_runup_standup();
  bool advance_pre_runup_standup();
  int runup_standup_steps_remaining() const { return runup_standup_steps_remaining_; }
  const std::array<double, 12>& q_target_jnt() const { return q_target_jnt_; }
  const std::array<double, 12>& default_jnt_pos() const { return default_jnt_pos_; }
  const std::array<double, 12>& last_action() const { return last_action_; }

  /// Return to IDLE / WALK mode.
  void set_mode(DogMode mode);
  DogMode mode() const { return mode_; }

  /// Run one 50 Hz policy step: compute observation -> ONNX inference -> return 12 joint targets.
  /// Call apply_dc_motors() on each of the 4 physics substeps (dt = 0.005 s), then mj_forward().
  void compute_control_step(const mjModel* model, const mjData* data, bool use_raycast_fallback = false);

  /// Compute DC-motor torques for current joint state and write into data->ctrl (call at 200 Hz).
  void apply_dc_motors(const mjModel* model, mjData* data);

  /// Check current contacts for trunk/knee failure contact against terrain body.
  void check_contacts(const mjModel* model, const mjData* data);

  bool had_failure_contact() const { return had_failure_contact_; }
  void clear_failure_contact() { had_failure_contact_ = false; }
  const SafetyTelemetry& safety_telemetry() const { return safety_telemetry_; }
  void reset_safety_telemetry() { safety_telemetry_ = {}; }

  const std::vector<std::string>& joint_names() const { return joint_names_; }
  const std::array<int, 12>& jnt_qpos_adr() const { return jnt_qpos_adr_; }
  const std::array<int, 12>& jnt_dof_adr() const { return jnt_dof_adr_; }
  int base_body_id() const { return base_body_id_; }
  int root_qpos_adr() const { return root_qpos_adr_; }
  int root_dof_adr() const { return root_dof_adr_; }
  int imu_ang_vel_adr() const { return imu_ang_vel_adr_; }
  int imu_lin_acc_adr() const { return imu_lin_acc_adr_; }
  double stand_z() const { return stand_z_; }
  bool is_jump_policy_recurrent() const { return jump_slot_.is_recurrent; }
  void reset_hidden_states();

  /// Configure sim-to-real perturbations (actuator delay, torque gain scale, foot friction scale).
  void set_sim2real_perturb(const Sim2RealPerturbConfig& cfg, mjModel* model = nullptr);
  const Sim2RealPerturbConfig& sim2real_perturb() const { return perturb_cfg_; }

 private:
  struct OnnxPolicySlot {
    std::unique_ptr<Ort::Session> session;
    std::string obs_in_name;
    std::string act_out_name;
    bool is_recurrent{false};
    std::string h_in_name;
    std::string h_out_name;
    std::vector<int64_t> h_shape;
    std::vector<float> h_state;

    void reset_hidden() { std::fill(h_state.begin(), h_state.end(), 0.0f); }
  };

  void load_slot(OnnxPolicySlot& slot, const std::string& onnx_path, Ort::SessionOptions& opts);
  std::array<double, 12> run_slot(OnnxPolicySlot& slot, std::vector<float>& obs, Ort::MemoryInfo& mem_info);

  std::vector<float> build_walk_obs(const mjData* data) const;
  std::vector<float> build_jump_obs(const mjModel* model, const mjData* data, bool use_raycast_fallback) const;
  void sample_height_grid(
      const mjModel* model,
      const mjData* data,
      bool use_raycast_fallback,
      float* hgrid_out,
      float* unc_out) const;
  bool lookup_frozen_map(double wx, double wy, double& elev_out, double& var_out) const;

  Ort::Env ort_env_;
  OnnxPolicySlot walk_slot_;
  OnnxPolicySlot jump_slot_;
  OnnxPolicySlot stepup_slot_;
  OnnxPolicySlot runup_slot_;
  OnnxPolicySlot runup_stepup_slot_;
  OnnxPolicySlot recovery_slot_;
  Sim2RealPerturbConfig perturb_cfg_{};
  ActionDelayBuffer action_delay_buf_{};
  std::array<double, 4> orig_foot_friction_{1.0, 1.0, 1.0, 1.0};
  bool has_orig_foot_friction_{false};
  bool use_stepup_session_{false};
  bool use_runup_session_{false};
  bool use_runup_stepup_session_{false};
  bool jump_session_selected_{false};
  int runup_standup_steps_remaining_{0};
  bool fall_recovery_enabled_{false};
  double fall_detect_s_{0.0};
  double recovery_upright_s_{0.0};
  int recovery_count_{0};

  int base_body_id_{-1};
  int terrain_body_id_{-1};
  int scan_site_id_{-1};
  int root_qpos_adr_{-1};
  int root_dof_adr_{-1};
  int imu_ang_vel_adr_{-1};
  int imu_lin_acc_adr_{-1};

  std::vector<std::string> joint_names_;
  std::array<int, 12> jnt_qpos_adr_{};
  std::array<int, 12> jnt_dof_adr_{};
  std::array<int, 12> act_ids_{};
  std::array<int, 12> act_jnt_idx_{};
  std::array<double, 12> kp_{};
  std::array<double, 12> kd_{};
  std::array<double, 12> effort_lim_{};
  std::array<double, 12> vel_lim_{};
  std::array<double, 12> sat_effort_{};
  std::array<double, 12> default_jnt_pos_{};
  std::array<double, 12> q_target_jnt_{};
  std::array<double, 12> last_action_{};
  double stand_z_{0.32};

  std::vector<int> failure_geom_ids_;
  std::array<int, 4> foot_geom_ids_{-1, -1, -1, -1};

  // 11 (y) x 25 (x) = 275 scan grid matching stand_jump.py
  std::vector<double> grid_x_;
  std::vector<double> grid_y_;
  double max_distance_{5.0};

  DogMode mode_{DogMode::IDLE};
  WalkCmd walk_cmd_{};
  JumpTarget jump_target_{};
  double walk_time_s_{0.0};
  int jump_step_count_{0};
  bool had_failure_contact_{false};
  SafetyTelemetry safety_telemetry_{};

  // Frozen GridMap cache (stored in plain vectors for fast lock-free sampling inside 50 Hz loop).
  bool has_frozen_map_{false};
  double map_res_{0.05};
  double map_len_x_{0.0};
  double map_len_y_{0.0};
  double map_center_x_{0.0};
  double map_center_y_{0.0};
  int map_rows_{0};
  int map_cols_{0};
  std::vector<float> map_elev_;
  std::vector<float> map_var_;
};

}  // namespace dog_bird_sim
