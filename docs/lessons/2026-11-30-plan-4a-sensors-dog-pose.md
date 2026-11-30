# Plan 4a lessons: Stage 2a — Sensors, Visibility Rule, and Real Dog Pose Estimation

- **Date:** 2026-11-30
- **Branch:** `plan-4a/sensors-dog-pose` (reviewed and squash-merged into `main`)
- **Plan:** [Plan 4a](../plans/2026-11-30-plan-4a-sensors-dog-pose.md)
- **Verification media:** [docs/media/2026-11-30_plan-4a-stage2a-pose/](../media/2026-11-30_plan-4a-stage2a-pose/README.md) (`610 KB` 3-panel GIF)

## 1. Summary

Plan 4a swapped out the first Stage 1 oracle stand-in (**`oracle_dog_pose` → real `apriltag_ros` + `dog_leg_odom` + `robot_localization` EKF**) while keeping `oracle_map` on temporarily so pose, LiDAR, static sensor TFs, and visibility-rule checking are verified independently before Plan 4b replaces `oracle_map`.

| Task | Result |
| --- | --- |
| 1. Real `tag36h11` ID 0 texture, visibility checker, `stage2_gap_050.xml` | Generated crisp 10×10 `tag36h11_0.png` (`0.10 m` black border on `0.125 m` dorsal plate), verified detected as ID `0` from Bird's rendered `gimbal_rgb`. `check_scene_visibility()` passes (`0` Dog L1/D435i hits on landing) on far-lip occluded scenes (`lip_z_top = 0.08 m`) and flags unoccluded flat scenes. `test_visibility_rule.py` **3/3 PASS**; `test_cpp_vs_python_parity` **2/2 PASS**. |
| 2. Unitree L1 LiDAR, D435i noise/toggle, static + Bird TFs | Added decoupled 11 Hz `LidarL1Scanner` (2,000-ray non-repeating Fibonacci hemisphere, `±2 cm` noise, `bodyexclude = dog/base_link`), D435i quadratic noise + `enable_dog_depth` toggle (Go2 X compatibility), 6 static sensor TFs from compiled `mjModel`, and dynamic `map -> bird/base_link` TF from noisy `/bird/odom`. |
| 3. `dog_bird_perception` C++ package | Built `dog_leg_odom` (exact `go2.xml` FK/Jacobian + IMU + lowest-foot stance heuristic, no foot-force dependency) and `bird_tag_pose` (capture-timestamped `map`-frame `PoseWithCovarianceStamped` + `/perception/tag_delay_ms`). All gtests **PASS**. |
| 4. `apriltag_ros` + `robot_localization` EKF + live E2E | Lagged-measurement EKF test **PASS** (`0.6 mm` XY, `0.0000 rad` yaw under +15% leg drift & 80 ms lag). Live `stage2a_pose_e2e_verify.py` (`oracle_dog_pose` OFF) **PASS**: **`0.017 m`** take-off EKF err (`0.004 rad` yaw), **`0.016 m`** post-jump EKF err, **`12.0–14.9 Hz`** AprilTag lock, **`10.9 Hz`** L1 LiDAR (`1,612 pts/scan`), **0-N** trunk/knee contact (`0.072 m` landing err, 2 s hold), **`1.00×`** RTF, `gt_quarantine_guard` alive with **0** unauthorized GT subscribers. |

## 2. What we learned

1. **Visibility rule vs Plan 2 flat-trained `gap_v4`:**
   On a flat drop-down gap (`0.50 m` width, `0.15–0.40 m` drop) with no far-side occluder, Go2's real chin-mounted Unitree L1 (`x = +0.289 m`) sits 1 cm behind the cliff at `takeoff_x = 3.70` and has direct line-of-sight to the landing (`227–288` hits). Adding a real `z_top = +0.08 m` far-side occluder lip (`09-world-and-knowledge.md`) drops both L1 and D435i landing hits to `0`, **but** Plan 2's flat-trained `gap_v4` clips any protruding far lip. We therefore keep `stage2_gap_050.xml` flat (`0.50 m / 0.15 m` drop) for Stage 2 pose/fusion testing while pinning the strict occluded visibility check in `test_visibility_rule.py`, and queue far-side lip clearance for Plan 5 rough-landing training.
2. **Camera QoS for `apriltag_ros`:**
   `ros-jazzy-apriltag-ros` subscribes to `image_rect` and `camera_info` with `RELIABLE` QoS. Publishing camera streams from `mujoco_sim_node` with `rclcpp::QoS(5)` (RELIABLE) serves both `apriltag_ros` and `SensorDataQoS` subscribers seamlessly.
3. **`apriltag_ros` `z_up: true` yaw convention & spawn lock-on:**
   With `z_up: true`, `tag36h11:0` `+X` is rotated by `π` relative to MuJoCo's box top-face UV (`tag_yaw_offset_rad = M_PI` default in `bird_tag_pose_node`). Spawning Bird behind/above Dog facing `+X` and having `bird_flight` hover until EKF `pose.covariance[0] < 0.25` avoids chasing an uninitialized `(0, 0)` pose at `t = 0`.
4. **Fresh-eyes review catches fixed before merge:**
   - Populated explicit diagonal covariances on `/dog/imu` in `mujoco_sim_node.cpp` so `ekf_node` doesn't default zero covariances to `1e-9`.
   - Named the E2E verifier `oracle_stage2a_e2e_verifier` and asserted `gt_quarantine_guard` stayed alive throughout the run.
   - Added `JointState` array-length bounds checks in `dog_leg_odom_node.cpp`, defaulted `tag_yaw_offset_rad` to `M_PI`, and moved background thread `unique_ptr`s after publishers in `mujoco_sim_node.hpp`.

## 3. Open items for Plan 4b (Stage 2b: Map Fusion & Full `mode:=real`)

- **Task 1 gate:** Evaluate `elevation_mapping_cupy` (Jazzy branch) directly against live `/dog/lidar/points`, static TFs, and real `/dog/odom` from Plan 4a; switch to custom C++ `grid_map` fusion node if any gate criterion fails.
- **Swap `oracle_map` → real `/fused_map`:** Add `depth_to_points` (Bird stereo + optional Dog D435i), `dog_bird_fusion` (`elevation`, `variance`, `source`, Dog self-filter, `/fusion/bird_delay_ms`), `dog_commander` LiDAR accumulation/readiness check, Bird `SCOUT_LANDING` hover, and quarantine-clean `frozen_map_recorder` (`$DOGBIRD_DATA/real_maps/`).
- **Run full Stage 2 E2E in `mode:=real`** (both Go2 EDU and Go2 X `enable_dog_depth:=false`) with `< 1 MB` review media.
