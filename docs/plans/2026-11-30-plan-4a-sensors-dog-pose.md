# Plan 4a: Stage 2a — Sensors, Visibility Rule, and Real Dog Pose Estimation

**Status:** Executed, reviewed, and ready for squash-merge into `main` (`plan-4a/sensors-dog-pose`)
**Date:** 2026-11-30
**Branch (planned):** `plan-4a/sensors-dog-pose`

## Header

- **Goal:** Swap out the first Stage 1 oracle stand-in (`oracle_dog_pose` → real `apriltag_ros` + `dog_leg_odom` + `robot_localization` EKF), add the missing Dog/Bird sensor plumbing (Unitree L1 LiDAR, static sensor TFs, Bird TF, real `tag36h11` texture), and enforce the automatic visibility rule on the Stage 2 scene — while keeping `oracle_map` temporarily so pose accuracy is verified cleanly before touching map fusion (Plan 4b).
- **Architecture:**
  - `dog_bird_sim` (C++, existing): add real `tag36h11` ID 0 dorsal texture + `stage2_gap_050.xml` (visibility-checked), Unitree L1 LiDAR ray-casting (`/dog/lidar/points`), D435i range noise + `enable_dog_depth` toggle (Go2 X compatibility), static sensor TFs from the compiled `mjModel`, and dynamic `map -> bird/base_link` TF from noisy `/bird/odom`.
  - `dog_bird_perception` (new C++ `rclcpp_components` package): `dog_leg_odom` (Go2 FK + IMU odometry, no foot-force dependency) and `bird_tag_pose` (`apriltag_ros` detection → capture-timestamped `map`-frame `PoseWithCovarianceStamped`).
  - Pose filter: `ros-jazzy-apriltag-ros` (`apriltag_node`) + `ros-jazzy-robot-localization` (`ekf_node` with `smooth_lagged_data: true`) fusing `/dog/leg_odom`, `/dog/imu`, and lagged `/bird/dog_pose_est` into `/dog/odom` + `map -> dog/odom` TF.
  - `dog_bird_bringup`: `stage2a_pose.launch.py` (`oracle_dog_pose` OFF, real pose stack ON, `oracle_map` still ON for Stage 2a verification — still labelled `ORACLE (map only)` until Plan 4b replaces `oracle_map`).
- **Tech Stack:** ROS 2 Jazzy (native), C++17 (`rclcpp_components`, MuJoCo 3.11.0, `tf2_ros`), `ros-jazzy-apriltag-ros` (`3.4.0`), `ros-jazzy-robot-localization` (`3.8.4`), Python 3.12 (`rclpy`, `launch`).
- **Spec Links:**
  - [05-architecture.md](../specs/2026-11-27-bird-guided-blind-jump/05-architecture.md)
  - [07-perception-fusion-planning.md](../specs/2026-11-27-bird-guided-blind-jump/07-perception-fusion-planning.md)
  - [09-world-and-knowledge.md](../specs/2026-11-27-bird-guided-blind-jump/09-world-and-knowledge.md)
  - [13-sensors.md](../specs/2026-11-27-bird-guided-blind-jump/13-sensors.md)
  - [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md)
- **Prior Lessons:** [Plan 3 lessons](../lessons/2026-11-30-plan-3-sim-ros-bird.md).
- **Plan Series Position:** Plan 4a (first half of Stage 2: Real eyes). Retires pose-estimation, TF, LiDAR, and visibility risks before Plan 4b (`elevation_mapping_cupy` gate, map fusion, and full `mode:=real`).
- **Demo at the End of This Plan:** Dog walks 1.5 m to take-off and clears the 0.50 m gap with **0 trunk/knee contact** using the **real** `robot_localization` + AprilTag + leg/IMU pose estimate (`oracle_dog_pose` removed; `≤ 5 cm` pose error at take-off), with live L1 LiDAR `/dog/lidar/points` and full sensor TF tree visible in RViz (`oracle_map` remains temporarily until Plan 4b).

---

## Decisions in This Plan

### Locked by Approved Specs / User
- **One stand-in swapped at a time:** Swap `oracle_dog_pose` → real now (`14-delivery-stages.md`); keep `oracle_map` until Plan 4b.
- **Test existing packages first:** Use off-the-shelf `ros-jazzy-apriltag-ros` and `ros-jazzy-robot-localization` (`05-architecture.md`, `07-perception-fusion-planning.md`).
- **Automatic visibility rule check:** From take-off, Dog's LiDAR and depth camera must see the near edge and return **0** hits on the landing surface (`09-world-and-knowledge.md`).
- **Go2 X compatibility:** `dog_leg_odom` must not depend on EDU-only foot force sensors; `mujoco_sim` exposes `enable_dog_depth:=false` (`13-sensors.md`).
- **Ground-truth quarantine:** No perception or EKF node may subscribe to `/ground_truth/...`. Only `oracle_map` (and only in `mode:=oracle`) reads ground truth in Stage 2a.

### Agent-Proposed Defaults (Confirm or Overrule Before Execution)
1. **Stage 2 visibility geometry (`stage2_gap_050.xml`):** On `stage1_gap_050.xml` (0.50 m gap, 0.15 m drop, no occluder), Dog's chin `lidar_l1` (`x = +0.289 m`) and head `depth_d435i` (`x = +0.333 m`) have direct line-of-sight to the flat landing. Default: create `stage2_gap_050.xml` with a **0.50 m gap, 0.40 m drop** (where `gap_v4` is measured at **94% CPU / 96% Warp**) plus a low far-side occluder/recessed edge if needed so the automated visibility checker confirms **0 Dog hits on the landing** while `gap_v4` clears it cleanly with 0-N contact.
2. **AprilTag spec:** `tag36h11` ID `0`, `0.10 m` black-border tag on the `0.12 m` white dorsal plate at `dog/base_link` `pos = [0.0, 0.0, 0.064]`.
3. **TF ownership in `mujoco_sim`:** Broadcast static `dog/base_link -> {front_rgb_optical, depth_d435i_optical, lidar_l1, apriltag}` and `bird/base_link -> {gimbal_rgb_optical, stereo_depth_optical}` directly from the compiled `mjModel`, plus dynamic `map -> bird/base_link` from noisy `/bird/odom` (removing Bird TF from `oracle_dog_pose`).
4. **Separate processes by default:** `dog_leg_odom` and `bird_tag_pose` are built as `rclcpp_components` and launched as separate processes (`05-architecture.md`).

---

## Global Constraints

- **Stop points for the user:** Model joint ranges wider than `config/robots/go2_edu.yaml`, or Warp vs CPU MuJoCo disagreeing by > 2 cm. Never loosen limits or tolerances.
- **Sim time everywhere:** `use_sim_time: true` on every ROS node; `/clock` from `mujoco_sim`.
- **GPU budget (RTX 3080, 10 GB):** Never run training alongside the live simulator; maintain sim RTF `≥ 0.90×` with 4 EGL cameras + 11 Hz L1 LiDAR + AprilTag + EKF active.
- **Pre-merge documentation gate:** Before squash-merging `plan-4a/sensors-dog-pose` into `main`, update `README.md`, `AGENTS.md`, `training/README.md`, this plan's status banner, and `docs/lessons/2026-11-30-plan-4a-sensors-dog-pose.md`.

---

## Review Focus (Failure Modes & Pinning Tests)

1. **Visibility rule violation (Dog sees the landing):** Dog's chin LiDAR or head D435i hits the landing surface from take-off.
   - *Pinned by:* `ros2_ws/src/dog_bird_sim/test/test_visibility_rule.py::test_dog_sees_near_edge_and_not_landing`
2. **Optical-frame / TF convention mismatch (MuJoCo `-Z` forward vs ROS optical `+Z` forward):** AprilTag pose or LiDAR rays project flipped/rotated into `map`.
   - *Pinned by:* `ros2_ws/src/dog_bird_sim/test/test_sensor_tf_and_lidar.cpp::OpticalFrameProjectsFlatGroundToZeroZ` and `ros2_ws/src/dog_bird_perception/test/test_bird_tag_pose.cpp::TagPoseRecoversDogBaseInMapFrame`
3. **Lagged AprilTag corrections destabilizing the Dog EKF:** 50–100 ms delayed tag sightings cause pose jumps or > 5 cm steady-state error at take-off.
   - *Pinned by:* `ros2_ws/src/dog_bird_perception/test/test_dog_pose_ekf.py::test_ekf_converges_with_lagged_tag_and_leg_odom`
4. **Ground-truth leak in perception/EKF nodes:** Any node in `dog_bird_perception` or `robot_localization` subscribes to `/ground_truth/...`.
   - *Pinned by:* `gt_quarantine_guard` during Task 4 live E2E check (asserting ONLY `oracle_map` subscribes to `/ground_truth/...`, zero other subscribers).

---

## Tasks

### Task 1: Real AprilTag Texture, Visibility Checker, and `stage2_gap_050.xml`

Upgrade the dorsal AprilTag from a placeholder square to a real `tag36h11` ID 0 texture, implement the automatic visibility-rule checker (`09-world-and-knowledge.md`), and generate `stage2_gap_050.xml`.

- **Files:**
  - Create: `ros2_ws/src/dog_bird_sim/scripts/generate_apriltag_texture.py`
  - Create: `ros2_ws/src/dog_bird_sim/assets/apriltag/tag36h11_0.png`
  - Create: `ros2_ws/src/dog_bird_sim/scripts/build_stage2_scene.py`
  - Create: `ros2_ws/src/dog_bird_sim/scenes/stage2_gap_050.xml`
  - Test: `ros2_ws/src/dog_bird_sim/test/test_visibility_rule.py`
- **Interfaces:**
  - Consumes: `config/robots/go2_edu.yaml`, `stand_jump_entity_cfg()`, `GapDropTerrainCfg`, `skydio_x2/x2.xml`.
  - Produces:
    - `stage2_gap_050.xml` with `dog/apriltag_plate` textured with `tag36h11_0.png` (`0.10 m` black-border tag on `0.12 m` white plate) and `dog/apriltag` site at exact tag center.
    - `check_scene_visibility(xml_path, takeoff_xy=(3.70, 2.0), landing_x_min=4.50) -> VisibilityReport` asserting near-edge LiDAR hits `≥ 20` and landing-surface hits `== 0` for both `dog/lidar_l1` and `dog/depth_d435i`.
- **Steps:**
  - [ ] Write failing test `test_visibility_rule.py` checking: (a) `stage2_gap_050.xml` loads and satisfies `config/robots/go2_edu.yaml` limits, (b) `dog/apriltag` site and `tag36h11_0.png` texture exist, (c) `test_dog_sees_near_edge_and_not_landing` passes at take-off, and (d) `gap_v4` ONNX clears `stage2_gap_050.xml` with 0-N contact (`≥ 9/10` trials in `sim2sim.py`).
  - [ ] Implement `generate_apriltag_texture.py` and `build_stage2_scene.py`, tuning drop/occluder geometry until visibility and `gap_v4` jumpability both pass.
  - [ ] Run `cd training && uv run pytest ../ros2_ws/src/dog_bird_sim/test/test_visibility_rule.py -v` and confirm all pass.
  - [ ] Commit: `feat(sim): add real tag36h11 texture, visibility checker, and stage2_gap_050 scene`.

---

### Task 2: Unitree L1 LiDAR Ray-Casting, D435i Noise/Toggle, and Static + Bird TFs in `dog_bird_sim`

Close all Plan 3 simulator sensor/TF open items: L1 LiDAR `/dog/lidar/points`, D435i range noise + `enable_dog_depth` toggle, static sensor TFs from `mjModel`, and `map -> bird/base_link` TF from noisy `/bird/odom`.

- **Files:**
  - Create: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/lidar_l1.hpp`
  - Create: `ros2_ws/src/dog_bird_sim/src/lidar_l1.cpp`
  - Modify: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/mujoco_sim_node.hpp`
  - Modify: `ros2_ws/src/dog_bird_sim/src/mujoco_sim_node.cpp`
  - Modify: `ros2_ws/src/dog_bird_sim/src/egl_renderer.cpp`
  - Modify: `ros2_ws/src/dog_bird_sim/CMakeLists.txt`, `ros2_ws/src/dog_bird_sim/package.xml`
  - Modify: `ros2_ws/src/dog_bird_bringup/dog_bird_bringup/oracle_dog_pose.py` (remove duplicate Bird TF broadcast now owned by `mujoco_sim`)
  - Test: `ros2_ws/src/dog_bird_sim/test/test_sensor_tf_and_lidar.cpp`
- **Interfaces:**
  - Produces (on `mujoco_sim_node`):
    - `/dog/lidar/points` (`sensor_msgs/PointCloud2`, `frame_id: dog/lidar_l1`, 11 Hz, ~2,000 pts/scan non-repeating 360° × 90° pattern, `[0.05, 20.0]` m, `±0.02 m` Gaussian range noise, `dog/` body geoms excluded).
    - Static TF (`/tf_static`): `dog/base_link -> {dog/front_rgb_optical, dog/depth_d435i_optical, dog/lidar_l1, dog/apriltag}` and `bird/base_link -> {bird/gimbal_rgb_optical, bird/stereo_depth_optical}` (converting MuJoCo camera `-Z` forward / `+Y` up to ROS optical `+Z` forward / `+Y` down via `R_ros_from_mj = diag(1, -1, -1)`).
    - Dynamic TF (`/tf`): `map -> bird/base_link` from `/bird/odom`.
    - Parameter `enable_dog_depth` (default `true`; disables `/dog/camera/depth/*` when `false`).
- **Steps:**
  - [ ] Write failing gtest `test_sensor_tf_and_lidar.cpp`:
    - `LidarL1ProducesNonRepeatingPointsWithNoise`: verifies 2,000 pts/scan, range bounds, non-repeating scan phases, and flat ground hits at `z = 0 ± 0.05 m` through `dog/base_link -> dog/lidar_l1`.
    - `OpticalFrameProjectsFlatGroundToZeroZ`: verifies `R_ros_from_mj` projects depth rays from `bird/stereo_depth_optical` and `dog/depth_d435i_optical` onto `z = 0.0` within `< 1 cm`.
  - [ ] Implement `LidarL1Scanner` (decoupled 11 Hz ray-caster on a copied `qpos` snapshot so physics never blocks), add `tf2_ros::StaticTransformBroadcaster` + Bird `TransformBroadcaster` to `MujocoSimNode`, and add D435i noise + `enable_dog_depth` to `EglRenderer`.
  - [ ] Build & test: `source /opt/ros/jazzy/setup.bash && colcon build --packages-select dog_bird_sim dog_bird_bringup && colcon test --packages-select dog_bird_sim dog_bird_bringup && colcon test-result --verbose`.
  - [ ] Commit: `feat(sim): add Unitree L1 LiDAR ray-caster, D435i noise/toggle, and sensor/Bird TFs`.

---

### Task 3: `dog_bird_perception` C++ Package (`dog_leg_odom` + `bird_tag_pose`)

Create `dog_bird_perception` (`rclcpp_components`) providing high-rate Go2 leg/IMU odometry (without EDU-only foot force sensors) and capture-timestamped `map`-frame AprilTag pose conversion.

- **Files:**
  - Create: `ros2_ws/src/dog_bird_perception/package.xml`
  - Create: `ros2_ws/src/dog_bird_perception/CMakeLists.txt`
  - Create: `ros2_ws/src/dog_bird_perception/include/dog_bird_perception/go2_kinematics.hpp`
  - Create: `ros2_ws/src/dog_bird_perception/src/go2_kinematics.cpp`
  - Create: `ros2_ws/src/dog_bird_perception/include/dog_bird_perception/dog_leg_odom_node.hpp`
  - Create: `ros2_ws/src/dog_bird_perception/src/dog_leg_odom_node.cpp`
  - Create: `ros2_ws/src/dog_bird_perception/include/dog_bird_perception/bird_tag_pose_node.hpp`
  - Create: `ros2_ws/src/dog_bird_perception/src/bird_tag_pose_node.cpp`
  - Test: `ros2_ws/src/dog_bird_perception/test/test_go2_kinematics.cpp`
  - Test: `ros2_ws/src/dog_bird_perception/test/test_bird_tag_pose.cpp`
- **Interfaces:**
  - `dog_leg_odom` (`rclcpp_components`):
    - Consumes: `/dog/joint_states` (`sensor_msgs/JointState`), `/dog/imu` (`sensor_msgs/Imu`).
    - Produces: `/dog/leg_odom` (`nav_msgs/Odometry`, `frame_id: dog/odom`, `child_frame_id: dog/base_link`, 200 Hz, with covariance; broadcasts `dog/odom -> dog/base_link` TF).
  - `bird_tag_pose` (`rclcpp_components`):
    - Consumes: `/bird/apriltag/detections` (`apriltag_msgs/AprilTagDetectionArray`), TF (`map -> bird/gimbal_rgb_optical` at `detection.header.stamp`, static `dog/apriltag -> dog/base_link`).
    - Produces: `/bird/dog_pose_est` (`geometry_msgs/PoseWithCovarianceStamped`, `frame_id: map`, stamped at **image capture time**, with range-dependent covariance) and `/perception/tag_delay_ms` (`std_msgs/Float32`).
- **Steps:**
  - [ ] Install `ros-jazzy-apriltag-ros` and `ros-jazzy-robot-localization` via apt.
  - [ ] Write failing gtests:
    - `test_go2_kinematics.cpp::Go2StandingFKMatchesDefaultHeight` & `LegOdomTracksConstantVelocityWalk`.
    - `test_bird_tag_pose.cpp::TagPoseRecoversDogBaseInMapFrame` (synthetic tag detection in `bird/gimbal_rgb_optical` → recovers `dog/base_link` in `map` within `< 1 mm`, preserving capture timestamp).
  - [ ] Implement `go2_kinematics`, `DogLegOdomNode`, and `BirdTagPoseNode` (`RCLCPP_COMPONENTS_REGISTER_NODE` + standalone executables).
  - [ ] Build & test `dog_bird_perception` with `colcon build && colcon test`.
  - [ ] Commit: `feat(perception): add dog_leg_odom and bird_tag_pose C++ component nodes`.

---

### Task 4: `robot_localization` Dog Pose EKF, `stage2a_pose.launch.py`, and Live E2E Verification

Configure `apriltag_ros` + `robot_localization` (`ekf_node`), verify lagged-measurement convergence, and run the full walk + 0.50 m jump E2E on **real Dog pose** (`oracle_dog_pose` OFF, `oracle_map` still ON).

- **Files:**
  - Create: `ros2_ws/src/dog_bird_bringup/config/apriltag_36h11.yaml`
  - Create: `ros2_ws/src/dog_bird_bringup/config/dog_ekf.yaml`
  - Create: `ros2_ws/src/dog_bird_bringup/launch/stage2a_pose.launch.py`
  - Create: `ros2_ws/src/dog_bird_bringup/scripts/stage2a_pose_e2e_verify.py`
  - Create: `docs/lessons/2026-11-30-plan-4a-sensors-dog-pose.md`
  - Test: `ros2_ws/src/dog_bird_perception/test/test_dog_pose_ekf.py`
  - Modify (pre-merge doc gate): `README.md`, `AGENTS.md`, `training/README.md`, and this plan's status banner.
- **Interfaces:**
  - `apriltag_node`: `/bird/camera/rgb/{image_raw,camera_info}` → `/bird/apriltag/detections`.
  - `ekf_node` (`robot_localization`): consumes `/dog/leg_odom`, `/dog/imu`, `/bird/dog_pose_est` (`smooth_lagged_data: true`, `history_length: 1.0`) → publishes `/dog/odom` + TF `map -> dog/odom`.
  - `stage2a_pose.launch.py`: launches `mujoco_sim`, `apriltag_node`, `dog_leg_odom`, `bird_tag_pose`, `ekf_node`, `oracle_map` (explicitly labelled `ORACLE (map only)`), `gt_quarantine_guard`, `dog_commander`, `bird_flight`, and optional `rviz2`.
- **Pass Criteria:**
  1. `test_dog_pose_ekf.py::test_ekf_converges_with_lagged_tag_and_leg_odom` passes (`< 4 cm` XY error, `< 0.05 rad` yaw error under 80 ms tag lag).
  2. Live `stage2a_pose_e2e_verify.py`:
     - `apriltag_node` detects `tag36h11:0` at `≥ 10 Hz` during approach & take-off; measured `/perception/tag_delay_ms` logged.
     - Real `/dog/odom` tracks ground truth within `≤ 5 cm` at take-off; **0** perception/EKF subscriptions to `/ground_truth/...`.
     - Dog walks 1.5 m to take-off on real `/dog/odom` and clears the 0.50 m gap with **0 trunk/knee contact**, landing within `≤ 0.15 m` of target and holding 2.0 s.
     - Live `/dog/lidar/points` publishes at `~11 Hz` (~2,000 pts/scan); sim RTF `≥ 0.90×`.
  3. Regression check: `stage1_sim.launch.py mode:=oracle`, full `colcon test`, and `cd training && uv run pytest -v -m "not gpu"` all pass 100%.
- **Steps:**
  - [ ] Write failing test `test_dog_pose_ekf.py` and implement `apriltag_36h11.yaml`, `dog_ekf.yaml`, and `stage2a_pose.launch.py`.
  - [ ] Run `stage2a_pose_e2e_verify.py`, record measured pose error, AprilTag rate/delay, LiDAR rate, and sim RTF in `docs/lessons/2026-11-30-plan-4a-sensors-dog-pose.md`.
  - [ ] Run full ROS + non-GPU training test suites and complete the pre-merge documentation gate before squash-merging into `main`.
  - [ ] Commit: `feat(stage-2a): wire real AprilTag + leg/IMU Dog pose EKF and verify E2E jump`.
