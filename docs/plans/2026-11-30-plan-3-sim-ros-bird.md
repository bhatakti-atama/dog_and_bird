# Plan 3 of 7: Stage 1 — Simulator Node, ROS Plumbing, and Bird Companion Flight

> **Status: EXECUTED & VERIFIED (2026-11-30)** on branch `plan-3/sim-ros-bird`. All 8 tasks completed; full `ros2_ws` test suite (13/13) and live Stage 1 E2E ORACLE demo passed. See [Plan 3 lessons](../lessons/2026-11-30-plan-3-sim-ros-bird.md) and [Stage 1 verification media](../media/2026-11-30_plan-3-stage1-oracle/README.md).

> **For Antigravity:** Use the `.agents/skills/execute-plan` skill (with `update_steps`, `invoke_subagent`, and `.agents/runs/`) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire both robots (Unitree Go2 EDU "Dog" and Skydio X2 "Bird") into a single native ROS 2 Jazzy + C++ MuJoCo simulator node with an in-process ONNX policy runner (walk + jump), a separate EGL camera rendering thread, Bird companion flight, and strictly quarantined **oracle** stand-ins (`oracle_dog_pose`, `oracle_map`) so the full walk-to-edge → freeze-map → standing-jump pipeline runs end to end.

**Architecture:**
- **`training/`** (Python 3.11 uv, outside ROS): stays isolated. Tests `parkour_mjlab` PIE as a walker first (Task 1), trains `DogBird-GO2-Walk` if PIE fails, exports `walk_policy.onnx`, and adds Plan 1's deferred edge-strike physics parity check (Task 2).
- **`ros2_ws/src/dog_bird_interfaces`** (`ament_cmake` + `rosidl`): defines only the two custom types from the spec (`action/Jump.action` and `msg/RouteDecision.msg`).
- **`ros2_ws/src/dog_bird_sim`** (`ament_cmake` + `rclcpp_components`, MuJoCo 3.11.0 C API + ONNX Runtime C++): runs the 200 Hz (`0.005 s`) MuJoCo physics loop, the 50 Hz lockstep ONNX policy runner (switching cleanly between `walk_policy.onnx` and `jump_policy.onnx`, using `sim2sim.py`'s exact DC-motor torque curve and post-decimation `mj_forward`), a 200 Hz cascaded PID rotor controller for the Skydio X2, and a dedicated 15–30 Hz EGL offscreen rendering thread that writes pixels directly into ROS `sensor_msgs/Image` buffers.
- **`ros2_ws/src/dog_bird_planner`** (Python `rclpy`): `dog_commander` (serves the `Jump` action: walks Dog to take-off, freezes `/fused_map` to `/dog/jump_map`, triggers jump, monitors 2 s post-landing stability) and `bird_flight` (keeps Bird in companion buddy position 1–2 m above/beside Dog and supports scout-over-landing hover via `/bird/cmd_vel`).
- **`ros2_ws/src/dog_bird_bringup`** (Python `rclpy` + launch + RViz): `oracle_dog_pose`, `oracle_map`, the mechanical ground-truth quarantine guard (`gt_quarantine_guard`), `stage1_sim.launch.py` (`mode:=oracle|real`), and `stage1.rviz`.

**Tech Stack:** ROS 2 Jazzy (native, system Python 3.12), C++17 (`rclcpp`, `rclcpp_components`, `grid_map_ros`, `tf2_ros`), MuJoCo 3.11.0 C API, ONNX Runtime C++ (CPU), EGL/OpenGL offscreen rendering, `colcon`, `pytest` / `gtest`. Training side remains Python 3.11 (uv), mjlab 1.6.0, MuJoCo Warp 3.11.0.

**Spec:** [docs/specs/2026-11-27-bird-guided-blind-jump/](../specs/2026-11-27-bird-guided-blind-jump/README.md). Tasks draw primarily from `14-delivery-stages.md` (Stage 1 scope, oracle rules, PIE walking gate), `05-architecture.md` (C++/Python split, in-node policy runner, rendering thread, interfaces, ground-truth quarantine), `06-dog-control.md` (frozen-map sampling), `08-bird-flight.md` (buddy position, VIO drift noise), `11-hardware-and-running.md` (CPU/GPU budgets, native Jazzy), `12-left-to-builder.md` (package layout), and `13-sensors.md` (Go2 & X2 cameras/assets). Read [Plan 1 lessons](../lessons/2026-11-27-plan-1-training-foundations.md), [Plan 2 lessons](../lessons/2026-11-29-plan-2-jump-experiment.md), and [training/README.md](../../training/README.md) first.

**Plan series:** Stage 0 is Plan 1 & Plan 2 (done; Go2 cleared 0.60 m at 100% across all drops and 0.70 m at 94%). **Stage 1 is Plan 3 (this plan).** Plans 4–7 follow; see `14-delivery-stages.md`.

**Demo at the end of this plan:** Dog and Bird in one MuJoCo scene launched via ROS 2 Jazzy in `mode:=oracle` (visibly labelled **ORACLE**). The Bird takes off and tracks the Dog in companion buddy position; `dog_commander` walks the Dog to the take-off pose behind a 0.50 m drop-down gap, freezes the oracle `GridMap`, triggers the standing jump, and the Dog lands cleanly (0 trunk/knee contact) and holds for 2 s while RViz displays TF, `/fused_map`, and both robots' camera views.

---

## Decisions in this plan

**User decision required before execution (Plan 2 exit gate):**
- **Keep Go2 EDU and the scene as designed:** Plan 2 measured a **0.70 m** max gap (94% at 0.05 m drop) and **0.60 m at 100%** across all four drops in CPU MuJoCo ONNX — exceeding the ≥ 0.50 m threshold. This plan proceeds with Go2 EDU and the designed scene dimensions; confirm or overrule before starting Task 1.

**Agent-proposed defaults** (each can be overruled before execution):
1. **ROS 2 workspace & package layout:** Create `ros2_ws/src/` at the repo root with four packages matching `12-left-to-builder.md`: `dog_bird_interfaces`, `dog_bird_sim`, `dog_bird_planner`, and `dog_bird_bringup`.
2. **Pinned C++ dependencies outside git:** Install official MuJoCo **3.11.0** C SDK (matching `training/.venv`'s MuJoCo 3.11.0 for physics parity) and ONNX Runtime C++ CPU SDK into `$DOGBIRD_DATA/deps/` via a reproducible `scripts/install_cpp_deps.sh` script, passed to `colcon build` via `CMAKE_PREFIX_PATH`. Never commit binaries to git or pollute `/usr/local`.
3. **Physics timestep (`0.005 s`):** Run `mujoco_sim` at `dt = 0.005 s` (200 Hz) with `decimation = 4` (50 Hz policy rate), matching Plan 2 training (`05-architecture.md` sketched 1–2 ms, but Plan 2 lessons proved `0.005 s` + post-decimation `mj_forward` is required for < 2 cm Warp-to-CPU parity).
4. **Walking policy (Task 1 gate):** Test `parkour_mjlab` PIE first per `14-delivery-stages.md`. If it fails the ≤ 10 cm take-off-pose stopping accuracy, depth-render timing, or integration-cost gate (expected, since PIE uses MuJoCo 3.5.0 + depth CNN + GRU), train `DogBird-GO2-Walk` (~15 min on RTX 3080) from `unitree_rl_mjlab`'s `Unitree-GO2-Flat` using our `go2_entity_cfg()` (exact same DC-motor actuators & `config/robots/go2_edu.yaml` limits) and export `walk_policy.onnx`.
5. **Two policies, one in-node runner:** `mujoco_sim` loads both `walk_policy.onnx` (47-float proprioceptive obs) and `jump_policy.onnx` (596-float obs: proprioception + 289 height cells + 289 uncertainty cells sampled from frozen `/dog/jump_map`). Mode transitions (`IDLE` / `WALK` / `JUMP_HOLD` / `JUMP_GO`) zero `last_action` and hold at default pose for `hold_time = 0.5 s` before setting `go = 1.0`, matching Plan 2 training.
6. **Bird control split:** A 200 Hz cascaded PID inside `mujoco_sim` maps `/bird/cmd_vel` (`geometry_msgs/Twist`: `vx, vy, vz, yaw_rate`) to Skydio X2's 4 thrust actuators (0–13 N). High-level companion flight (`bird_flight` in Python) publishes `/bird/cmd_vel` from `/dog/odom` and `/bird/odom` (which carries simulated VIO drift noise: random walk reaching ~2–4 cm over 60 s).
7. **Sensors in Plan 3 vs Plan 4:** Plan 3 implements EGL offscreen RGB + Depth rendering for both Bird and Dog cameras (retiring the rendering-thread and zero-extra-copy transport risks) and fills all Go2 URDF sensor mounts in `config/robots/go2_edu.yaml`. Unitree L1 LiDAR ray-casting (`/dog/lidar/points`) and real perception/fusion are implemented in Plan 4 (Stage 2).
8. **Sim reset service:** Use standard `std_srvs/srv/Trigger` on `/sim/reset` so custom interfaces stay strictly limited to `Jump.action` and `RouteDecision.msg`.
9. **Component execution:** `dog_bird_sim` is registered as an `rclcpp_components` component (`dog_bird_sim::MujocoSimNode`) and launched as its own standalone process by default (per `05-architecture.md`).

---

## Global Constraints

- **Environment separation:** `training/.venv` (Python 3.11) and `training/third_party/parkour_mjlab/.venv` stay completely separate from ROS 2 Jazzy (system Python 3.12). Only exported `.onnx` files and plain MJCF/YAML configs cross the boundary.
- **Stop points (never loosen tolerances or limits):**
  - Model joint ranges or torques exceeding `config/robots/go2_edu.yaml`.
  - Warp vs CPU MuJoCo (or C++ `dog_bird_sim` vs Python `sim2sim.py`) disagreeing by **> 2 cm** on physics parity tests.
- **Ground-truth quarantine:** Only `/ground_truth/...` carries true poses/terrain. In `mode:=real`, zero runtime nodes may subscribe; in `mode:=oracle`, only `oracle_*` nodes may subscribe, and every oracle log/media output must carry a visible **ORACLE** label.
- **Actuator realism:** C++ `dog_bird_sim` must load `config/robots/go2_edu.yaml` (including `thigh_front` and `thigh_rear`), enforce limits at startup, and compute torques with `sim2sim.py`'s exact flat-top FOC/PMSM `dc_motor_torque` (`saturation_effort = 2 * effort_limit`).
- **Sim time & namespaces:** `use_sim_time: true` on every node, `/clock` from `mujoco_sim`; topics under `/dog/...` and `/bird/...`; TF frames prefixed `dog/...` and `bird/...`.
- **GPU rule:** Never run training (Task 1) while `mujoco_sim` or RViz is running.
- **Data & media:** Large checkpoints, ONNX policies, and bags go under `$DOGBIRD_DATA` (default `~/dogbird_data`). Short verification media (< 1 MB) and `README.md` go under `docs/media/YYYY-MM-DD_<feature>_<commit>/`.

---

## Review Focus

1. **C++ vs Python physics & policy parity:** A subtle bug in joint ordering, quaternion convention, `dc_motor_torque`, `mj_forward` timing, or `GridMap` height sampling will silently break jumps. Pinned by `test_cpp_vs_python_jump_parity` (< 2 cm over a live 0.50 m gap jump) and `test_edge_strike_short_window_parity` (< 2 cm Warp vs CPU).
2. **Ground-truth quarantine leak:** Any non-`oracle_*` node subscribing to `/ground_truth/*`, or any node subscribing in `mode:=real`, invalidates the project's core honesty claim. Pinned by `test_gt_quarantine_blocks_real_mode` and `test_gt_quarantine_blocks_non_oracle_node`.
3. **Physics loop blocking on EGL rendering:** If the 200 Hz physics loop waits on GPU readback or holds a lock during `mjr_render`, control jitter degrades jumps and real-time factor collapses. Pinned by `test_sim_realtime_factor_and_jitter` (RTF ≥ 0.9×, 50 Hz control step jitter < 1 ms with all 4 camera streams active).
4. **Actuator/joint-limit drift in C++:** If `dog_bird_sim` skips reading `config/robots/go2_edu.yaml` or mishandles `thigh_front` vs `thigh_rear`, the simulated Go2 could silently exceed real hardware limits. Pinned by `test_robot_config_limits_enforced` (C++ gtest).
5. **Walk → Jump handoff stability:** Switching from `walk_policy.onnx` to `jump_policy.onnx` while the Dog is still drifting or with stale `last_action` can cause a pre-jump knee contact or fall. Pinned by `test_stage1_end_to_end_oracle_jump` (walks ≥ 1.0 m to take-off, holds, jumps 0.50 m gap with 0 trunk/knee contact, stands 2 s).

---

## Tasks

### Task 1: Test `parkour_mjlab` PIE as walker; train `DogBird-GO2-Walk` if it fails

**Files:**
- Create: `training/offshelf/pie_walk_test.py`
- Create: `training/dogbird_training/tasks/walk.py` (if PIE fails)
- Create: `training/tests/test_walk_task.py` (if PIE fails)
- Modify: `training/dogbird_training/tasks/__init__.py` (register `DogBird-GO2-Walk` if PIE fails)
- Modify: `training/README.md` (record PIE walking test measurements & pass/fail verdict, plus `DogBird-GO2-Walk` training record)

**Interfaces:**
- Consumes: `training/third_party/parkour_mjlab/logs/rsl_rl/go2_pie/policy.onnx`, `dogbird_training.robot.go2_entity_cfg`, `unitree_rl_mjlab`'s `unitree_go2_flat_env_cfg`.
- Produces: `$DOGBIRD_DATA/offshelf/pie_walk_results.csv`; if PIE fails, `DogBird-GO2-Walk` gym task and `$DOGBIRD_DATA/logs/rsl_rl/go2_walk/<run>/policy.onnx` (47-float obs: `base_ang_vel[3]`, `projected_gravity[3]`, `twist_cmd[3]`, `phase[2]`, `joint_pos_rel[12]`, `joint_vel[12]`, `last_action[12]`; 12-float action, scale `0.25`, `dt = 0.005 s`, `decimation = 4`).

**Steps:**
- [ ] Write `training/offshelf/pie_walk_test.py` to test PIE in `parkour_mjlab/.venv` (`MUJOCO_GL=egl`) on a flat take-off platform: command it via proportional velocity controller to walk 1.5 m to a take-off pose `(x_goal, y_goal, yaw_goal)` and hold still for 2 s across 10 trials. Measure: (a) final position error (pass: ≤ 0.10 m on ≥ 9/10 trials), (b) hold-still drift (pass: < 0.05 m/s), (c) per-step EGL depth render + inference time (pass: fits 50 Hz with headroom), and (d) integration cost vs training `Unitree-GO2-Flat`.
- [ ] Run `pie_walk_test.py` and record the raw numbers and explicit PASS/FAIL verdict in `training/README.md`.
- [ ] If PIE fails (expected): write failing tests in `training/tests/test_walk_task.py` verifying `DogBird-GO2-Walk` uses `go2_entity_cfg()` (DC motors matching `config/robots/go2_edu.yaml`), has 47-float actor obs, and steps cleanly.
- [ ] Implement `training/dogbird_training/tasks/walk.py` wrapping `unitree_go2_flat_env_cfg` with `go2_entity_cfg()` (so walk and jump share identical DC-motor physics and joint limits) and register `DogBird-GO2-Walk` in `dogbird_training/tasks/__init__.py`.
- [ ] Train `DogBird-GO2-Walk` via `train_resumable.py` (4096 envs, ~1000 iterations, ~15 min on RTX 3080), export `policy.onnx`, and verify in CPU MuJoCo that a proportional pose controller reaches a 1.5 m waypoint within ≤ 0.10 m and holds still (< 0.05 m/s) on 10/10 trials.
- [ ] Run `cd training && uv run pytest -v` and record metrics in `training/README.md`.
- [ ] Commit: `feat(training): evaluate PIE walker baseline and train Go2 flat walking policy`

---

### Task 2: Edge-strike physics parity test & Go2 URDF sensor mounts

**Files:**
- Modify: `training/tests/test_physics_parity.py`
- Modify: `config/robots/go2_edu.yaml`
- Modify: `training/tests/test_robot_config.py`
- Modify: `training/README.md` (close edge-strike open item)

**Interfaces:**
- Consumes: `dogbird_training.physics_parity`, Unitree's official `go2_description.urdf` (verified from upstream/submodule, never guessed).
- Produces: `test_edge_strike_short_window_parity` (comparing CPU MuJoCo vs MuJoCo Warp over a controlled 0.25 s post-impact window on a knee/hip edge strike, tolerance ≤ 2 cm), populated `sensor_mounts` (`lidar_l1`, `depth_d435i`, `front_rgb`) in `config/robots/go2_edu.yaml`.

**Steps:**
- [ ] Write `test_edge_strike_short_window_parity` in `training/tests/test_physics_parity.py`: launch Go2 horizontally at 1.5 m/s toward a landing ledge edge so a front knee/calf strikes the edge, hold fixed joint targets, and compare base position and orientation between CPU MuJoCo and MuJoCo Warp over the 0.25 s impact window (pre-tumble). **Stop point:** if divergence exceeds 2 cm, stop and report to the user before proceeding.
- [ ] Run `cd training && uv run pytest tests/test_physics_parity.py -v` and record measured divergence in `training/README.md`.
- [ ] Extract exact `pos` and `quat` of `lidar_l1`, `depth_d435i`, and `front_rgb` relative to `base_link` from Unitree's `go2_description.urdf` (and `unitree_go2/xmls/go2.xml`), citing source line numbers in `config/robots/go2_edu.yaml`.
- [ ] Add `test_sensor_mounts_populated` in `training/tests/test_robot_config.py` asserting all three mounts have valid 3-element `pos` and unit-norm 4-element `quat`.
- [ ] Run `cd training && uv run pytest -v`.
- [ ] Commit: `test(training): add edge-strike physics parity test and populate Go2 URDF sensor mounts`

---

### Task 3: ROS 2 workspace, C++ dependencies, and `dog_bird_interfaces`

**Files:**
- Create: `scripts/install_cpp_deps.sh`
- Create: `ros2_ws/src/dog_bird_interfaces/package.xml`
- Create: `ros2_ws/src/dog_bird_interfaces/CMakeLists.txt`
- Create: `ros2_ws/src/dog_bird_interfaces/action/Jump.action`
- Create: `ros2_ws/src/dog_bird_interfaces/msg/RouteDecision.msg`
- Modify: `.gitignore` (ignore `ros2_ws/build/`, `ros2_ws/install/`, `ros2_ws/log/`)

**Interfaces:**
- Produces:
  - `$DOGBIRD_DATA/deps/mujoco-3.11.0/` (`include/mujoco/mujoco.h`, `lib/libmujoco.so`)
  - `$DOGBIRD_DATA/deps/onnxruntime/` (`include/onnxruntime_cxx_api.h`, `lib/libonnxruntime.so`)
  - `dog_bird_interfaces/action/Jump`:
    - Goal: `geometry_msgs/PoseStamped takeoff_pose`, `geometry_msgs/PoseStamped landing_target`
    - Result: `bool success`, `float32 final_error_m`, `string reason`
    - Feedback: `uint8 phase` (`WALKING_TO_TAKEOFF=0`, `FREEZING_MAP=1`, `JUMPING=2`, `LANDED=3`, `FAILED=4`), `float32 distance_to_takeoff_m`
  - `dog_bird_interfaces/msg/RouteDecision`:
    - `std_msgs/Header header`, `string route_id`, `string gap_id`, `float32 measured_width_m`, `float32 measured_drop_m`, `float32 foothold_score`, `uint8 decision` (`JUMP=0`, `REFUSE=1`, `INFEASIBLE=2`), `string reason`

**Steps:**
- [ ] Install required Jazzy apt packages if missing: `ros-jazzy-grid-map-msgs`, `ros-jazzy-grid-map-ros`, `ros-jazzy-grid-map-rviz-plugin`, `ros-jazzy-yaml-cpp-vendor`.
- [ ] Write and run `scripts/install_cpp_deps.sh` (defensive bash: `set -euo pipefail`, idempotent) to download and unpack pinned MuJoCo 3.11.0 Linux x86_64 C release and ONNX Runtime Linux x64 release into `$DOGBIRD_DATA/deps/`.
- [ ] Update `.gitignore` to ignore `ros2_ws/build/`, `ros2_ws/install/`, `ros2_ws/log/`.
- [ ] Create `ros2_ws/src/dog_bird_interfaces` with `Jump.action` and `RouteDecision.msg`.
- [ ] Build with `source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --packages-select dog_bird_interfaces` and verify with `ros2 interface show dog_bird_interfaces/action/Jump` and `ros2 interface show dog_bird_interfaces/msg/RouteDecision`.
- [ ] Commit: `feat(ros): initialize ros2_ws, C++ deps script, and dog_bird_interfaces`

---

### Task 4: Combined Dog + Bird + Gap MuJoCo scene and Skydio X2 asset

**Files:**
- Create: `ros2_ws/src/dog_bird_sim/assets/skydio_x2/` (Menagerie `x2.xml` + meshes + LICENSE, Apache-2.0, with added gimbal RGB & stereo-depth cameras)
- Create: `ros2_ws/src/dog_bird_sim/scripts/build_stage1_scene.py`
- Create: `ros2_ws/src/dog_bird_sim/scenes/stage1_gap_050.xml` (generated MJCF scene, or generated at build/test time from `config/robots/go2_edu.yaml`)
- Create: `ros2_ws/src/dog_bird_sim/test/test_scene_loading.py`

**Interfaces:**
- Consumes: `config/robots/go2_edu.yaml`, Unitree's `go2.xml`, Menagerie's `skydio_x2`.
- Produces: Combined MJCF scene containing:
  - `dog/`-prefixed Go2 bodies/joints/actuators/sensors (`dog/base_link`, `dog/imu_ang_vel`, `dog/front_rgb`, `dog/depth_d435i`, plus a 12 cm visual AprilTag box on `dog/base_link` dorsal surface);
  - `bird/`-prefixed Skydio X2 body (`bird/base_link`, 1.325 kg, 4 thrust motors `bird/thrust1..4` clamped 0–13 N, `bird/gimbal_rgb` camera, `bird/stereo_depth` camera);
  - `terrain` body: 4 m flat takeoff platform, **0.50 m gap**, **0.15 m drop**, 4 m flat landing platform (inside Plan 2's 100% envelope).

**Steps:**
- [ ] Write failing test `ros2_ws/src/dog_bird_sim/test/test_scene_loading.py` checking that `stage1_gap_050.xml` compiles cleanly in MuJoCo 3.11.0, has all expected `dog/` and `bird/` bodies/joints/cameras/actuators, and that Go2 joint ranges do not exceed `config/robots/go2_edu.yaml`.
- [ ] Vendor Menagerie `skydio_x2` (Apache-2.0) into `ros2_ws/src/dog_bird_sim/assets/skydio_x2/` and add `bird/gimbal_rgb` (downward-tilted RGB) and `bird/stereo_depth` cameras per `13-sensors.md`.
- [ ] Write `build_stage1_scene.py` using `mujoco.MjSpec` (reusing `stand_jump_entity_cfg()`'s exact Go2 collision/actuator setup so physics matches Plan 2) to attach Go2 (`dog/` prefix), Skydio X2 (`bird/` prefix), Dog cameras at `config/robots/go2_edu.yaml` mounts, and the 0.50 m / 0.15 m gap terrain into `stage1_gap_050.xml`.
- [ ] Run `test_scene_loading.py` and verify PASS.
- [ ] Commit: `feat(sim): add Skydio X2 asset and combined Dog+Bird+Gap MuJoCo scene`

---

### Task 5: C++ `dog_bird_sim` core — physics loop, ONNX policy runner, Bird PID, and C++-vs-Python parity test

**Files:**
- Create: `ros2_ws/src/dog_bird_sim/package.xml`
- Create: `ros2_ws/src/dog_bird_sim/CMakeLists.txt`
- Create: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/robot_config.hpp`
- Create: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/dc_motor.hpp`
- Create: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/policy_runner.hpp`
- Create: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/bird_controller.hpp`
- Create: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/mujoco_sim_node.hpp`
- Create: `ros2_ws/src/dog_bird_sim/src/robot_config.cpp`
- Create: `ros2_ws/src/dog_bird_sim/src/policy_runner.cpp`
- Create: `ros2_ws/src/dog_bird_sim/src/bird_controller.cpp`
- Create: `ros2_ws/src/dog_bird_sim/src/mujoco_sim_node.cpp`
- Create: `ros2_ws/src/dog_bird_sim/src/mujoco_sim_main.cpp`
- Create: `ros2_ws/src/dog_bird_sim/test/test_robot_config.cpp`
- Create: `ros2_ws/src/dog_bird_sim/test/test_dc_motor.cpp`
- Create: `ros2_ws/src/dog_bird_sim/test/test_bird_controller.cpp`
- Create: `ros2_ws/src/dog_bird_sim/test/test_cpp_vs_python_parity.cpp` (and helper comparison script)

**Interfaces:**
- Consumes:
  - `config/robots/go2_edu.yaml`, `stage1_gap_050.xml`, `walk_policy.onnx`, `jump_policy.onnx`
  - Topics: `/dog/cmd_vel` (`geometry_msgs/Twist`), `/dog/jump_cmd` (`geometry_msgs/PoseStamped`, landing target + triggers `JUMP_HOLD` → `JUMP_GO`), `/dog/jump_map` (`grid_map_msgs/GridMap`, frozen map sampled by `PolicyRunner`), `/bird/cmd_vel` (`geometry_msgs/Twist`)
  - Service: `/sim/reset` (`std_srvs/srv/Trigger`)
- Produces:
  - Component `dog_bird_sim::MujocoSimNode` + standalone executable `mujoco_sim_node`
  - Topics: `/clock` (`rosgraph_msgs/Clock`), `/dog/joint_states` (`sensor_msgs/JointState`), `/dog/imu` (`sensor_msgs/Imu`), `/dog/jump_state` (`std_msgs/String` or status for commander), `/bird/odom` (`nav_msgs/Odometry`, GT + simulated VIO drift noise), `/ground_truth/dog/odom` (`nav_msgs/Odometry`), `/ground_truth/bird/odom` (`nav_msgs/Odometry`), `/ground_truth/failure_contact` (`std_msgs/Bool`)

**Steps:**
- [ ] Write failing gtests:
  - `test_robot_config.cpp`: loads `config/robots/go2_edu.yaml` (including `thigh_front` and `thigh_rear`), rejects any MJCF joint range or torque exceeding config (`test_robot_config_limits_enforced`).
  - `test_dc_motor.cpp`: verifies `dc_motor_torque` matches Python `sim2sim.py` to `< 1e-9` across standstill, mid-speed, and velocity-limit rolloff with `saturation_effort = 2 * effort_limit`.
  - `test_bird_controller.cpp`: verifies Skydio X2 hovers stably at `z = 2.0 m` (± 0.05 m) and tracks `vx = 0.5 m/s` with rotor thrusts clamped to `[0, 13]` N.
- [ ] Implement `robot_config`, `dc_motor`, `bird_controller` (200 Hz cascaded PID + VIO drift noise generator), and `policy_runner` (ONNX Runtime C++ CPU session for both `walk_policy.onnx` and `jump_policy.onnx`, sampling frozen `grid_map_msgs/GridMap` into the 289-cell height + uncertainty observation with exact `sim2sim.py` ordering and post-decimation `mj_forward`).
- [ ] Implement `MujocoSimNode` (`rclcpp_components`, 200 Hz physics loop, 50 Hz policy lockstep, `/sim/reset` service).
- [ ] Write and run `test_cpp_vs_python_parity`: run the same 0.50 m / 0.15 m gap jump in C++ `PolicyRunner` (fed an oracle `GridMap` of the scene) and in Python `sim2sim.py`, asserting base trajectory agrees within **< 2 cm** over the entire jump. **Stop point:** if divergence > 2 cm, stop and diagnose before continuing.
- [ ] Build and run `colcon test --packages-select dog_bird_sim` and verify all gtests PASS.
- [ ] Commit: `feat(sim): implement C++ mujoco_sim node with walk/jump ONNX runner and Bird PID`

---

### Task 6: Separate EGL offscreen rendering thread in `dog_bird_sim`

**Files:**
- Create: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/egl_renderer.hpp`
- Create: `ros2_ws/src/dog_bird_sim/src/egl_renderer.cpp`
- Modify: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/mujoco_sim_node.hpp`
- Modify: `ros2_ws/src/dog_bird_sim/src/mujoco_sim_node.cpp`
- Modify: `ros2_ws/src/dog_bird_sim/CMakeLists.txt` (link EGL / OpenGL)
- Create: `ros2_ws/src/dog_bird_sim/test/test_renderer_and_timing.py`

**Interfaces:**
- Consumes: Shared double-buffered kinematic snapshot (`qpos`, `time`) from `MujocoSimNode` physics loop.
- Produces (published at configurable 15–30 Hz, default 15 Hz, 640×480 RGB & 320×240 Depth, writing pixels directly into `sensor_msgs::msg::Image::data`):
  - `/bird/camera/image_raw` (`rgb8`), `/bird/camera/depth/image_raw` (`32FC1`, metres, with stereo-like quadratic distance noise per `13-sensors.md`), `/bird/camera/camera_info`
  - `/dog/camera/image_raw` (`rgb8`), `/dog/camera/depth/image_raw` (`32FC1`, metres), `/dog/camera/camera_info`

**Steps:**
- [ ] Write failing integration test `test_renderer_and_timing.py`: launches `mujoco_sim_node`, checks all 6 camera/info topics publish non-empty, non-all-zero frames at ≥ 15 Hz, checks depth values are finite metres, and asserts physics real-time factor ≥ 0.9× and 50 Hz control step jitter < 1 ms (`test_sim_realtime_factor_and_jitter`).
- [ ] Implement `EglRenderer` owning its own headless EGL context (`eglInitialize`, pbuffer surface, `mjrContext`), own `mjData` copy, and `std::thread`. The physics thread only copies `qpos` + `time` under a try-lock / double-buffer swap (never blocks on rendering).
- [ ] Linearize MuJoCo's OpenGL depth buffer (`znear`, `zfar`) to metric depth (`32FC1`), apply stereo quadratic noise model to `/bird/camera/depth/image_raw`, and populate `sensor_msgs/CameraInfo` from `model->cam_fovy` and image dimensions.
- [ ] Wire `EglRenderer` into `MujocoSimNode` (with parameter `enable_rendering: true` so headless unit tests can toggle if needed) and run `test_renderer_and_timing.py`.
- [ ] Commit: `feat(sim): add dedicated EGL offscreen rendering thread for Dog and Bird cameras`

---

### Task 7: Oracle stand-ins, ground-truth quarantine guard, `dog_commander`, and `bird_flight`

**Files:**
- Create: `ros2_ws/src/dog_bird_planner/package.xml`
- Create: `ros2_ws/src/dog_bird_planner/setup.py`
- Create: `ros2_ws/src/dog_bird_planner/dog_bird_planner/dog_commander.py`
- Create: `ros2_ws/src/dog_bird_planner/dog_bird_planner/bird_flight.py`
- Create: `ros2_ws/src/dog_bird_planner/test/test_dog_commander.py`
- Create: `ros2_ws/src/dog_bird_planner/test/test_bird_flight.py`
- Create: `ros2_ws/src/dog_bird_bringup/package.xml`
- Create: `ros2_ws/src/dog_bird_bringup/setup.py`
- Create: `ros2_ws/src/dog_bird_bringup/dog_bird_bringup/oracle_dog_pose.py`
- Create: `ros2_ws/src/dog_bird_bringup/dog_bird_bringup/oracle_map.py`
- Create: `ros2_ws/src/dog_bird_bringup/dog_bird_bringup/gt_quarantine_guard.py`
- Create: `ros2_ws/src/dog_bird_bringup/test/test_gt_quarantine.py`

**Interfaces:**
- `oracle_dog_pose` (oracle mode only): subscribes `/ground_truth/dog/odom` → publishes `/dog/odom` (`nav_msgs/Odometry`) + TF `map → dog/base_link` and `map → bird/base_link` (from `/bird/odom`). Logs `[ORACLE]`.
- `oracle_map` (oracle mode only): samples true scene terrain XML → publishes `/fused_map` (`grid_map_msgs/GridMap`, 0.05 m resolution, layers `elevation`, `variance = 1e-4`, `source = 3.0` for oracle). Logs `[ORACLE]`.
- `gt_quarantine_guard`: inspects `get_subscriptions_info_by_topic` for every `/ground_truth/*` topic. In `mode:=real`, fails/aborts if ANY node subscribes; in `mode:=oracle`, fails/aborts if any node not prefixed `oracle_` subscribes.
- `dog_commander`: serves `/dog/jump` (`dog_bird_interfaces/action/Jump`), subscribes `/dog/odom`, `/fused_map`, `/dog/jump_state`; publishes `/dog/cmd_vel`, `/dog/jump_map`, `/dog/jump_cmd`.
- `bird_flight`: subscribes `/dog/odom`, `/bird/odom`, `/bird/mode` (`std_msgs/String`: `BUDDY`, `SCOUT`, `HOVER`); publishes `/bird/cmd_vel` (`geometry_msgs/Twist`). Buddy offset: `(dx = +0.5 m, dy = -0.8 m, dz = +1.5 m)` relative to Dog, yaw pointing toward Dog.

**Steps:**
- [ ] Write failing unit/integration tests:
  - `test_gt_quarantine.py`: `test_gt_quarantine_blocks_real_mode` (spawns a dummy subscriber in `mode:=real`, asserts guard flags violation) and `test_gt_quarantine_blocks_non_oracle_node` (spawns `rogue_node` in `mode:=oracle`, asserts guard flags violation; allows `oracle_dog_pose`).
  - `test_dog_commander.py`: tests walk-to-takeoff velocity law, `< 0.10 m` arrival gate, map freeze publication, and action state transitions.
  - `test_bird_flight.py`: tests buddy-position tracking velocity command and velocity clamping.
- [ ] Implement `oracle_dog_pose.py`, `oracle_map.py`, and `gt_quarantine_guard.py` in `dog_bird_bringup`.
- [ ] Implement `dog_commander.py` and `bird_flight.py` in `dog_bird_planner`.
- [ ] Build and run `colcon test --packages-select dog_bird_planner dog_bird_bringup` and verify all tests PASS.
- [ ] Commit: `feat(ros): add oracle stand-ins, ground-truth quarantine guard, dog_commander, and bird_flight`

---

### Task 8: Stage 1 bringup launch, RViz config, end-to-end oracle demo, and verification media

**Files:**
- Create: `ros2_ws/src/dog_bird_bringup/launch/stage1_sim.launch.py`
- Create: `ros2_ws/src/dog_bird_bringup/config/stage1.rviz`
- Create: `ros2_ws/src/dog_bird_bringup/test/test_stage1_e2e_oracle.py`
- Create: `docs/media/YYYY-MM-DD_plan-3-stage1-oracle_<commit>/README.md` + `< 1 MB` demo video/GIF (visibly stamped **ORACLE**)
- Create: `docs/lessons/YYYY-MM-DD-plan-3-sim-ros-bird.md`
- Modify: `README.md` (update Stage 1 progress row and add Stage 1 showcase media/instructions after merge)

**Interfaces:**
- Launch arguments for `stage1_sim.launch.py`: `mode` (`oracle` | `real`, default `oracle`), `rviz` (`true` | `false`, default `true`), `scene_xml` (default `stage1_gap_050.xml`), `walk_policy` (path), `jump_policy` (path).
- Every node receives `use_sim_time: true`. Oracle stand-ins are conditionally launched ONLY when `mode == 'oracle'`.

**Steps:**
- [ ] Create `stage1_sim.launch.py` and `config/stage1.rviz` (TF tree, `/fused_map` GridMap, `/bird/camera/image_raw`, `/dog/camera/image_raw`, `/bird/camera/depth/image_raw`).
- [ ] Write and run `test_stage1_e2e_oracle.py` (`test_stage1_end_to_end_oracle_jump`): launches `stage1_sim.launch.py mode:=oracle rviz:=false`, sends a `Jump` action goal (`takeoff_pose` 0.30 m behind the 0.50 m gap edge, `landing_target` 0.45 m past the far edge), and asserts:
  1. `gt_quarantine_guard` reports 0 violations;
  2. Bird takes off and tracks Dog within 0.5 m of buddy offset;
  3. Dog walks ≥ 1.0 m to `takeoff_pose` within 0.10 m;
  4. `dog_commander` freezes `/fused_map` → `/dog/jump_map` and triggers jump;
  5. Dog clears the 0.50 m gap with `failure_contact == False`, lands within 0.15 m of `landing_target`, holds stable for 2 s, and `Jump` action returns `success == True`;
  6. `/sim/reset` resets both robots cleanly.
- [ ] Record a short (< 1 MB) Stage 1 demo video/GIF showing the Bird following the Dog, the Dog walking to the edge and jumping the 0.50 m gap, and RViz TF/map/camera views — **visibly labelled ORACLE** — and save it with a full `README.md` verification record under `docs/media/YYYY-MM-DD_plan-3-stage1-oracle_<commit>/`.
- [ ] Run the full verification suites (`cd training && uv run pytest -v` and `cd ros2_ws && colcon test && colcon test-result --verbose`).
- [ ] Write `docs/lessons/YYYY-MM-DD-plan-3-sim-ros-bird.md` capturing measured RTF, rendering latency, camera-to-ROS delay (needed for Plan 4/5), and any open items for Plan 4.
- [ ] Commit: `feat(bringup): add Stage 1 launch, RViz config, E2E oracle test, and verification media`
