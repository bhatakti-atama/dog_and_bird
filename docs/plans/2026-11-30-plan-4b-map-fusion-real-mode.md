# Plan 4b: Stage 2b — Map Fusion & Full `mode:=real`

> **Status:** Executed, reviewed, and squash-merged into `main` (2026-11-30). All 5 tasks complete; ROS 2 `35/35` PASS; live `mode:=real` E2E PASS for both Go2 EDU and Go2 X (LiDAR-only).
> **Target repo path on approval:** `docs/plans/2026-11-30-plan-4b-map-fusion-real-mode.md`
> **Branch:** `plan-4b/map-fusion-real-mode` (squash-merged into `main` after pre-merge doc gate)
> **Spec links:** [14-delivery-stages.md](file:///home/bhatakti_atama/projects/ros_projects/dog_and_bird_antigravity/docs/specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md) · [07-perception-fusion-planning.md](file:///home/bhatakti_atama/projects/ros_projects/dog_and_bird_antigravity/docs/specs/2026-11-27-bird-guided-blind-jump/07-perception-fusion-planning.md) · [05-architecture.md](file:///home/bhatakti_atama/projects/ros_projects/dog_and_bird_antigravity/docs/specs/2026-11-27-bird-guided-blind-jump/05-architecture.md) · [08-bird-flight.md](file:///home/bhatakti_atama/projects/ros_projects/dog_and_bird_antigravity/docs/specs/2026-11-27-bird-guided-blind-jump/08-bird-flight.md) · [13-sensors.md](file:///home/bhatakti_atama/projects/ros_projects/dog_and_bird_antigravity/docs/specs/2026-11-27-bird-guided-blind-jump/13-sensors.md) · [06-dog-control.md](file:///home/bhatakti_atama/projects/ros_projects/dog_and_bird_antigravity/docs/specs/2026-11-27-bird-guided-blind-jump/06-dog-control.md)
> **Prior lessons:** [Plan 4a lessons](file:///home/bhatakti_atama/projects/ros_projects/dog_and_bird_antigravity/docs/lessons/2026-11-30-plan-4a-sensors-dog-pose.md)

## Goal Description

Plan 4b completes **Stage 2 ("Real eyes")** by swapping out the last remaining Stage 1 oracle stand-in (`oracle_map`) for live two-robot elevation map fusion, bringing the entire Dog & Bird stack into **`mode:=real`** with **zero** `/ground_truth/*` subscribers:

1. **Test `elevation_mapping_cupy` first** (Task 1 gate) against the three spec criteria (multi-input variance fusion, fixed gap-anchored map frame, and running alongside MuJoCo EGL on the RTX 3080). If any criterion fails, switch immediately to our custom C++ `grid_map` fusion node.
2. **Project depth images to 3D point clouds** (`depth_to_points_node` in C++) for Bird stereo depth and (optionally) Dog D435i depth, preserving exact image capture timestamps.
3. **Fuse Dog + Bird point clouds into a fixed, gap-anchored `grid_map_msgs/GridMap`** (`/fused_map`, plus `/dog/elevation_map` and `/bird/elevation_map` for ablation/visualization) with `elevation`, `variance`, and `source` (`1=Dog`, `2=Bird`, `3=Both`) layers, Dog chassis self-filtering, and `/fusion/bird_delay_ms` latency telemetry.
4. **Coordinate Bird scout-and-return & Dog LiDAR accumulation** before map freeze, and record paired `(fused_map, ground_truth_terrain)` `.npz` + `.json` snapshots to `$DOGBIRD_DATA/real_maps/` (quarantine-clean) to calibrate Plan 5 rough-landing training.
5. **Run the full Stage 2 E2E jump in `mode:=real`** for both **Go2 EDU** (`enable_dog_depth:=true`) and **Go2 X** (`enable_dog_depth:=false`, LiDAR-only), with `< 1 MB` review media showing side-by-side Dog/Bird views and the live source-colored fused height map.

### Demo at the end of this plan

In `mode:=real` (`gt_quarantine_guard` active with `0` unauthorized `/ground_truth/*` subscribers):
- Bird locks onto Dog's `tag36h11:0` dorsal plate, escorts Dog to take-off `(3.70, 2.00)` on `stage2_gap_050.xml` (`0.50 m` gap, `0.15 m` drop), then scouts ahead to map the landing while Dog stands still accumulating 11 Hz Unitree L1 LiDAR scans on the near edge.
- Once both near-edge and landing ROIs meet coverage and variance thresholds, `dog_commander` freezes `/fused_map` → `/dog/jump_map`, Bird returns to buddy vantage, and Dog clears the `0.50 m` gap with **0-N trunk/knee contact** and lands within `≤ 0.15 m` of `(4.95, 2.00)` for a 2 s hold — verified for both Go2 EDU and Go2 X (LiDAR-only).

---

## User Review Required

> [!IMPORTANT]
> **Key design decisions (agent-proposed defaults — confirm or override before execution):**
> 1. **`elevation_mapping_cupy` gate (Task 1):** System inspection shows `nvcc` and Python 3.12 `cupy` are not installed on this host, while `ros-jazzy-grid-map-core/ros/msgs/rviz-plugin`, `ros-jazzy-pcl-conversions`, and `ros-jazzy-tf2-sensor-msgs` are already installed via apt. Task 1 will run a clean, time-boxed (≤ 30 min) check of `elevation_mapping_cupy`'s ROS 2 Jazzy branch against the 3 spec criteria without polluting system Python, record the verdict, and proceed straight to the custom C++ `grid_map` node (`elevation_fusion_node`) if any criterion fails.
> 2. **Package placement:** Place `depth_to_points_node` and `elevation_fusion_node` as `rclcpp_components` inside the existing `dog_bird_perception` C++ package (keeping the 5-package layout documented in `AGENTS.md`).
> 3. **Quarantine-clean E2E ground-truth verification in `mode:=real`:** In `mode:=real`, `gt_quarantine_guard` aborts if *any* ROS node subscribes to `/ground_truth/*`. Rather than adding an allowlist exception for the test script, add an optional `eval_summary_path` parameter (default `""`) to `mujoco_sim_node` that writes `{final_dog_xyz, had_failure_contact, sim_time}` to JSON on shutdown. That way **literally zero** nodes subscribe to `/ground_truth/*` during `mode:=real` E2E runs while tests still assert exact physics ground truth.
> 4. **Stage 2b scene (`stage2_gap_050.xml`):** Keep the flat `0.50 m / 0.15 m` drop scene from Plan 4a (since Plan 2's flat-trained `gap_v4` clips protruding far-side occluder lips; lip clearance + rough landings are Plan 5). To prove fusion genuinely relies on Bird for the landing, we will verify the `source` layer has Bird-only/Both coverage on the landing and add a unit/integration check confirming the fused map achieves `< 0.03 m` RMSE on both near-edge and landing ROIs.
> 5. **`source` layer encoding:** `NaN` = unobserved, `1.0` = Dog-only, `2.0` = Bird-only, `3.0` = Both (cleanly replacing `oracle_map`'s placeholder `3.0 = ORACLE`).

---

## Global Constraints & Review Focus

### Global Constraints (from `AGENTS.md`)
- **No ground truth at run time:** `mode:=real` runs `gt_quarantine_guard` with `abort_on_violation:=True`; zero nodes may subscribe to `/ground_truth/*`.
- **Go2 X compatibility:** `enable_dog_depth:=false` must pass the full Stage 2b E2E jump using only Dog L1 LiDAR + Bird stereo depth.
- **No hardcoded terrain:** Take-off and landing geometry in the jump policy come strictly from `/fused_map` → `/dog/jump_map` (never from `scene_xml` at runtime; `frozen_map_recorder` uses `scene_xml` strictly offline/post-freeze for logging ground-truth comparison error).
- **Sim time & namespaces:** `use_sim_time: true` everywhere; `/dog/...`, `/bird/...`, `dog/base_link`, `bird/base_link`; C++ nodes registered as `rclcpp_components` running in separate processes.
- **Large data & review media:** Recorded frozen maps go to `$DOGBIRD_DATA/real_maps/`; review media (`< 1 MB`) + verification `README.md` go to `docs/media/2026-11-30_plan-4b-stage2b-fusion/`.

### Review Focus (concrete failure modes pinned by tests)
1. **Phantom bump from Dog's own body in `/fused_map`:** Bird's downward stereo camera sees the Dog's back (`z ≈ 0.38 m`) at take-off; without EKF-pose OBB self-filtering, `elevation_fusion_node` fuses a `+0.38 m` bump onto the take-off platform and breaks the jump policy. **Pinned by:** `test_elevation_fusion.cpp::DogSelfFilterRejectsChassisKeepsGround`.
2. **Inverse-variance fusion & `source` attribution:** Overlapping Dog LiDAR (`σ ≈ 2 cm`) and Bird stereo (`σ ≈ 2.5–4 cm`) cells must weight the lower-variance source higher and mark `source = 3.0` (Both), while Dog-only (`1.0`) and Bird-only (`2.0`) stay distinct. **Pinned by:** `test_elevation_fusion.cpp::InverseVarianceFusionAndSourceLayer`.
3. **GridMap memory layout parity with `PolicyRunner`:** `grid_map::GridMapRosConverter::toMessage()` column-major `[column_index, row_index]` indexing (`row 0 = +x max`, `col 0 = +y max`) must match `PolicyRunner::lookup_frozen_map` cell-for-cell (including `NaN` → `hgrid = 1.0, unc = 1.0`). **Pinned by:** `test_elevation_fusion.cpp::GridMapLayoutMatchesPolicyRunner`.
4. **Premature map freeze before Bird scouts landing or Dog accumulates L1 LiDAR:** Freezing before both near-edge and landing ROIs meet coverage & variance thresholds hands `gap_v4` an incomplete map. **Pinned by:** `test_planner_unit.py::test_map_readiness_requires_near_and_landing_coverage`.
5. **Ground-truth quarantine breach in `mode:=real`:** Any node subscribing to `/ground_truth/*` must fail the run. **Pinned by:** `stage2b_real_e2e_verify.py` (asserts `gt_quarantine_guard` alive, `/quarantine/violations == ""`, and `0` `/ground_truth/*` subscribers).

---

## Architecture Overview

```mermaid
flowchart LR
  subgraph SIM["mujoco_sim_node (C++)"]
    LIDAR["/dog/lidar/points (11 Hz)"]
    BDEPTH["/bird/camera/depth/{image_raw,camera_info}"]
    DDEPTH["/dog/camera/depth/{image_raw,camera_info}<br/>(EDU only)"]
    BRGB["/bird/camera/{image_raw,camera_info}"]
    PR["PolicyRunner (50 Hz ONNX)<br/>sub: /dog/jump_map, /dog/jump_cmd"]
  end

  subgraph POSE["Real Pose Stack (Plan 4a)"]
    TAG["apriltag_node + bird_tag_pose"]
    LEG["dog_leg_odom"]
    EKF["robot_localization EKF<br/>/dog/odom + TF map->dog/base_link"]
    BRGB --> TAG --> EKF
    LEG --> EKF
  end

  subgraph PERC["New Perception & Fusion (Plan 4b, dog_bird_perception)"]
    BD2P["bird_depth_to_points<br/>/bird/depth/points"]
    DD2P["dog_depth_to_points (EDU)<br/>/dog/depth/points"]
    FUSE["elevation_fusion_node<br/>grid_map (elevation, variance, source)<br/>/fused_map, /fusion/bird_delay_ms"]
    BDEPTH --> BD2P --> FUSE
    DDEPTH --> DD2P --> FUSE
    LIDAR --> FUSE
    EKF -. "TF (Dog self-filter & cloud xform)" .-> FUSE
  end

  subgraph CTRL["Coordination & Recording (Plan 4b)"]
    CMD["dog_commander<br/>walk -> accumulate + scout -> freeze -> jump"]
    BF["bird_flight<br/>BUDDY <-> SCOUT_LANDING"]
    REC["frozen_map_recorder<br/>$DOGBIRD_DATA/real_maps/*.npz"]
    FUSE --> CMD
    CMD -- "/bird/mode, /bird/scout_target" --> BF
    CMD -- "/dog/jump_map, /dog/jump_cmd" --> PR
    CMD -- "/dog/jump_map" --> REC
  end
```

---

## Proposed Changes

### Task 1: `elevation_mapping_cupy` Gate (Test Existing Package First)

- [ ] **Files**
  - Create: `docs/experiments/2026-11-30-elevation-mapping-cupy-gate.md` (gate report & measured outcome)
- **Pass criteria (all 3 required to adopt `elevation_mapping_cupy`):**
  1. Installs/builds cleanly on native ROS 2 Jazzy (Python 3.12) without breaking system ROS packages or requiring unsupported CUDA toolkits.
  2. Supports multi-input variance-weighted fusion (`/dog/lidar/points` + `/bird/depth/points` + optional `/dog/depth/points`) into a **fixed, gap-anchored `map` frame** (not robot-centric scrolling) publishing `grid_map_msgs/GridMap` with `elevation` and `variance`.
  3. Runs alongside `mujoco_sim_node` EGL rendering on the RTX 3080 (10 GB) at `RTF ≥ 0.90×` with stable VRAM headroom.
- **Steps:**
  1. Inspect `leggedrobotics/elevation_mapping_cupy` ROS 2 Jazzy branch requirements (`cupy`, `nvcc`/CUDA toolkit, `pybind11`, `grid_map` Python bindings, `move_robot_frame` vs fixed frame).
  2. Check host build/runtime feasibility (`nvcc` absent, no `cupy` in system Python 3.12; test whether an isolated wheel or ROS 2 Jazzy build is viable within the 30-min time box).
  3. Record exact evidence and PASS/FAIL verdict for each of the 3 criteria in `docs/experiments/2026-11-30-elevation-mapping-cupy-gate.md`.
  4. If ANY criterion fails (expected), switch immediately to the custom C++ `grid_map` fusion node in Tasks 2–3.
- **Verification:** Gate report committed with explicit pass/fail table and command outputs.
- **Commit:** `docs(plan-4b): record elevation_mapping_cupy Stage 2b gate evaluation`

---

### Task 2: `depth_to_points_node` C++ Component (`dog_bird_perception`)

- [ ] **Files**
  - Create: `ros2_ws/src/dog_bird_perception/include/dog_bird_perception/depth_to_points_node.hpp`
  - Create: `ros2_ws/src/dog_bird_perception/src/depth_to_points_node.cpp`
  - Create: `ros2_ws/src/dog_bird_perception/test/test_depth_to_points.cpp`
  - Modify: `ros2_ws/src/dog_bird_perception/CMakeLists.txt`
  - Modify: `ros2_ws/src/dog_bird_perception/package.xml`
- **Interfaces**
  - **Consumes:**
    - `image` (`sensor_msgs/Image`, `32FC1`, meters, `NaN` for invalid; remapped to `/bird/camera/depth/image_raw` or `/dog/camera/depth/image_raw`)
    - `camera_info` (`sensor_msgs/CameraInfo`; remapped to corresponding `camera_info`)
  - **Produces:**
    - `points` (`sensor_msgs/PointCloud2`, standard `x, y, z` float32 fields in the image's optical frame, **preserving exact `img->header.stamp`**)
  - **Parameters:** `stride` (int, default `2`), `min_range_m` (double, default `0.25`), `max_range_m` (double, default `8.0`)
- **Pure helper function** (`project_depth_image_to_xyz`) separated from ROS node for fast gtest coverage:
  - Given `32FC1` depth buffer, `fx, fy, cx, cy`, `stride`, `min_range_m`, `max_range_m`: back-projects finite pixels `z ∈ [min_range_m, max_range_m]` to `( (u - cx) * z / fx, (v - cy) * z / fy, z )`.
- **Tests (written first):**
  - `test_depth_to_points.cpp`:
    - Center pixel `(cx, cy)` with depth `2.0 m` → `(0, 0, 2.0)`.
    - Off-axis pixel back-projection accuracy `< 1e-5 m`.
    - `NaN`, `< min_range_m`, and `> max_range_m` pixels are skipped.
    - `stride = 2` reduces output count by ~4× while preserving geometry.
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --packages-select dog_bird_perception && colcon test --packages-select dog_bird_perception --ctest-args -R test_depth_to_points && colcon test-result --verbose
  ```
- **Commit:** `feat(perception): add depth_to_points C++ component node with unit tests`

---

### Task 3: `elevation_fusion_node` C++ Component on `grid_map` (`dog_bird_perception`)

- [ ] **Files**
  - Create: `ros2_ws/src/dog_bird_perception/include/dog_bird_perception/elevation_fusion.hpp` (pure `ElevationFusionGrid` core class, ROS-independent for unit testing)
  - Create: `ros2_ws/src/dog_bird_perception/src/elevation_fusion.cpp`
  - Create: `ros2_ws/src/dog_bird_perception/include/dog_bird_perception/elevation_fusion_node.hpp`
  - Create: `ros2_ws/src/dog_bird_perception/src/elevation_fusion_node.cpp`
  - Create: `ros2_ws/src/dog_bird_perception/test/test_elevation_fusion.cpp`
  - Modify: `ros2_ws/src/dog_bird_perception/CMakeLists.txt` (link `grid_map_core`, `grid_map_ros`, `grid_map_msgs`, `tf2_sensor_msgs`, `std_srvs`)
  - Modify: `ros2_ws/src/dog_bird_perception/package.xml`
- **Interfaces**
  - **Consumes:**
    - `/dog/lidar/points` (`sensor_msgs/PointCloud2`, SensorDataQoS)
    - `/dog/depth/points` (`sensor_msgs/PointCloud2`, SensorDataQoS, optional — silent when Go2 X `enable_dog_depth:=false`)
    - `/bird/depth/points` (`sensor_msgs/PointCloud2`, SensorDataQoS)
    - TF tree (`map <- sensor_frame`, `map <- dog/base_link`) at **exact cloud capture timestamp**
    - `/fusion/reset` (`std_srvs/Trigger`) — clears all map layers
  - **Produces:**
    - `/fused_map` (`grid_map_msgs/GridMap`, frame `map`, layers `["elevation", "variance", "source"]`, `basic_layers: ["elevation"]`, 5 Hz)
    - `/dog/elevation_map` (`grid_map_msgs/GridMap`, Dog-only elevation & variance, 5 Hz)
    - `/bird/elevation_map` (`grid_map_msgs/GridMap`, Bird-only elevation & variance, 5 Hz)
    - `/fusion/bird_delay_ms` (`std_msgs/Float32`, `(now - bird_cloud.stamp) * 1000` on each fused Bird frame)
  - **Parameters:**
    - `map_frame` (`"map"`), `dog_base_frame` (`"dog/base_link"`), `resolution` (`0.05`), `length_x` (`10.0`), `length_y` (`6.0`), `center_x` (`4.5`), `center_y` (`2.0`), `publish_hz` (`5.0`)
    - Noise model params: `lidar_sigma_m` (`0.02`), `dog_depth_quad_coeff` (`0.0015`), `bird_depth_quad_coeff` (`0.002`), `bird_pose_sigma_m` (`0.025`), `min_variance_m2` (`1e-4`), `max_point_z_m` (`1.5`), `min_point_z_m` (`-2.5`)
    - Dog self-filter OBB in `dog/base_link`: `dog_box_half_x` (`0.45`), `dog_box_half_y` (`0.28`), `dog_box_min_z` (`-0.22`), `dog_box_max_z` (`0.30`)
- **Core math (`ElevationFusionGrid`):**
  - Uses `grid_map::GridMap({"elevation", "variance", "source"})` + internal Dog-only and Bird-only `grid_map::GridMap`s.
  - Per-point variance:
    - Dog L1 LiDAR: $\sigma^2 = \sigma_{\text{lidar}}^2 + (0.005\,r)^2$
    - Dog D435i depth: $\sigma^2 = \max(0.015, c_{\text{dog}} r^2)^2$
    - Bird stereo depth: $\sigma^2 = \max(0.02, c_{\text{bird}} r^2)^2 + \sigma_{\text{bird\_pose}}^2$
  - Self-filter: transform `p_map` into `dog/base_link` via `T_dog_map = T_map_dog^{-1}`; drop if `|x_d| < half_x && |y_d| < half_y && z_d > min_z && z_d < max_z`.
  - Inverse-variance cell update:
    - Unobserved cell → initialize `(z, v_meas)`.
    - Observed cell → `w_old = 1/var`, `w_new = 1/v_meas`, `elev = (w_old*elev + w_new*z)/(w_old + w_new)`, `var = max(min_var, 1/(w_old + w_new))`.
  - Source layer: `1.0` if only Dog updated cell, `2.0` if only Bird updated cell, `3.0` if both updated cell, `NaN` if neither.
- **Tests (written first):**
  - `test_elevation_fusion.cpp`:
    - `InverseVarianceFusionAndSourceLayer`: Dog (`z=0.00, σ=0.02`) + Bird (`z=0.06, σ=0.04`) fuses to weighted mean `0.012 m`, variance drops below both inputs, `source = 3.0`; Dog-only cell has `source = 1.0`, Bird-only cell has `source = 2.0`.
    - `DogSelfFilterRejectsChassisKeepsGround`: Bird points hitting Dog's back (`z=0.38` at `(3.70, 2.0)`) are rejected while ground points (`z=0.00` at `(3.70, 2.0)` and `(4.80, 2.0)`) are fused.
    - `GridMapLayoutMatchesPolicyRunner`: Convert `grid_map::GridMap` via `grid_map::GridMapRosConverter::toMessage()` and run the exact `PolicyRunner::lookup_frozen_map` indexing formula (`c * rows + r`) to verify `< 1e-6 m` match across known cells and `NaN` on unobserved cells.
    - `ResetClearsAllLayers`: `reset()` restores all cells to `NaN`.
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --packages-select dog_bird_perception && colcon test --packages-select dog_bird_perception && colcon test-result --verbose
  ```
- **Commit:** `feat(perception): add C++ grid_map elevation_fusion_node with self-filtering and tests`

---

### Task 4: Bird Scout-and-Return, `dog_commander` Map Readiness & Accumulation, and `frozen_map_recorder`

- [ ] **Files**
  - Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/bird_flight.py`
  - Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/dog_commander.py`
  - Modify: `ros2_ws/src/dog_bird_planner/test/test_planner_unit.py`
  - Create: `ros2_ws/src/dog_bird_bringup/dog_bird_bringup/frozen_map_recorder.py`
  - Create: `ros2_ws/src/dog_bird_bringup/test/test_frozen_map_recorder.py`
  - Modify: `ros2_ws/src/dog_bird_bringup/setup.py`
- **Interfaces & behavior**
  1. **`bird_flight.py`:**
     - Add subscription to `/bird/scout_target` (`geometry_msgs/PoseStamped`).
     - Support mode `"SCOUT_LANDING"` on `/bird/mode`: fly to `(target_x - 0.90, target_y, max(1.55, target_z + 1.75))` facing `+X` toward `(target_x, target_y)` so the `60°`-downward `stereo_depth` camera squarely covers the landing surface (`x ∈ [target_x - 0.5, target_x + 0.6]`).
     - Keep `"BUDDY"` and `"HOVER"` modes unchanged (still waiting for `dog_odom.pose.covariance[0] < 0.25`).
  2. **`dog_commander.py`:**
     - Add pure helper `check_map_readiness(grid_map, takeoff_xy, landing_xy, min_coverage=0.80, max_mean_var=0.025) -> tuple[bool, dict]` that inspects the `elevation` and `variance` layers of `/fused_map` over:
       - Near-edge ROI: `x ∈ [takeoff_x - 0.20, takeoff_x + 0.28]`, `y ∈ [takeoff_y - 0.35, takeoff_y + 0.35]`
       - Landing ROI: `x ∈ [landing_x - 0.35, landing_x + 0.35]`, `y ∈ [landing_y - 0.35, landing_y + 0.35]`
     - After arriving at take-off and stopping (`vel = 0`):
       - Publish `/bird/scout_target = goal.landing_target` and `/bird/mode = "SCOUT_LANDING"`.
       - Hold still accumulating L1 LiDAR scans (`min_accum_s = 1.5 s`, `max_accum_s = 10.0 s`) until `check_map_readiness()` returns `True` AND at least `min_accum_s` has elapsed.
       - Publish `/bird/mode = "BUDDY"`, wait `0.4 s` sim time (or immediately freeze the ready map while Dog is still), publish frozen `/fused_map` → `/dog/jump_map`, and trigger `/dog/jump_cmd`.
       - Publish `Jump.Feedback.PHASE_ACCUMULATING` during the accumulation/scout phase (reusing existing `Jump.action` constants — check `Jump.action` first to verify exact phase constant name!).
  3. **`frozen_map_recorder.py` (quarantine-clean):**
     - Subscribes ONLY to `/dog/jump_map` (`GridMap`) and `/dog/odom` (`Odometry`) — **zero `/ground_truth/*` subscriptions**.
     - Parameters: `output_dir` (default `$DOGBIRD_DATA/real_maps`), `scene_xml` (for offline ground-truth terrain rasterization via `build_oracle_grid_map`), `tag` (string label, e.g. `edu` or `go2x`).
     - On each `/dog/jump_map`, writes `<stamp>_<tag>.npz` (`elevation`, `variance`, `source`, `gt_elevation`, `resolution`, `center_x`, `center_y`, `length_x`, `length_y`, `dog_odom_xyz`) and `<stamp>_<tag>.json` (near-edge RMSE, landing RMSE, valid coverage %, Dog-only / Bird-only / Both cell counts).
- **Tests (written first):**
  - `test_planner_unit.py`:
    - `test_scout_landing_command`: verifies Bird flies to `(target_x - 0.90, target_y, 1.60)` facing toward target.
    - `test_map_readiness_requires_near_and_landing_coverage`: verifies Dog-only map (missing landing) returns `False`, high-variance map returns `False`, and complete low-variance fused map returns `True`.
  - `test_frozen_map_recorder.py`:
    - Verifies `.npz` + `.json` creation, exact RMSE computation against `stage2_gap_050.xml` terrain boxes, and zero `/ground_truth/*` subscription in the node.
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --packages-select dog_bird_planner dog_bird_bringup && colcon test --packages-select dog_bird_planner dog_bird_bringup && colcon test-result --verbose
  ```
- **Commit:** `feat(planner,bringup): add Bird scout-and-return, map readiness gate, and frozen_map_recorder`

---

### Task 5: `stage2_real.launch.py`, `eval_summary_path`, Live `mode:=real` E2E (Go2 EDU & Go2 X), RViz, and Review Media

- [ ] **Files**
  - Modify: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/mujoco_sim_node.hpp` & `src/mujoco_sim_node.cpp` (add optional `eval_summary_path` parameter, default `""`, writing `{final_dog_xyz, had_failure_contact, sim_time}` JSON on clean shutdown)
  - Create: `ros2_ws/src/dog_bird_bringup/launch/stage2_real.launch.py` (`mode:=real|oracle`, `enable_dog_depth:=true|false`, `record_maps:=true|false`, `eval_summary_path:=""`, `rviz:=false|true`)
  - Create: `ros2_ws/src/dog_bird_bringup/config/stage2.rviz` (shows TF, `/fused_map` colored by `source` + `elevation`, `/dog/lidar/points`, `/bird/depth/points`, Bird & Dog camera feeds)
  - Create: `ros2_ws/src/dog_bird_bringup/scripts/stage2b_real_e2e_verify.py` (runs full `mode:=real` E2E for both Go2 EDU and Go2 X LiDAR-only, verifies zero `/ground_truth/*` subscribers, `gt_quarantine_guard` alive, `0-N` failure contact, landing error `≤ 0.15 m`, near-edge & landing RMSE `< 0.04 m`, `source` breakdown has both Dog and Bird contributions, `/fusion/bird_delay_ms` measured, `RTF ≥ 0.90×`, and saved `.npz` + `.json` in `$DOGBIRD_DATA/real_maps/`)
  - Create: `ros2_ws/src/dog_bird_bringup/scripts/record_stage2b_media.py` (records `< 1 MB` 3-panel GIF/MP4: Bird RGB + Dog RGB + live source-colored `/fused_map` with Dog/Bird footprints during scout & jump)
  - Create: `docs/media/2026-11-30_plan-4b-stage2b-fusion/README.md` + media file (`< 1 MB`)
- **Verification Plan:**
  1. **Full ROS 2 test suite:**
     ```bash
     source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build && colcon test && colcon test-result --verbose
     ```
  2. **Non-GPU training/scene test suite:**
     ```bash
     cd training && uv run pytest -v -m "not gpu"
     ```
  3. **Live Stage 2b E2E (`mode:=real`) — Go2 EDU (`enable_dog_depth:=true`):**
     ```bash
     source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash && python3 ros2_ws/src/dog_bird_bringup/scripts/stage2b_real_e2e_verify.py --mode edu
     ```
  4. **Live Stage 2b E2E (`mode:=real`) — Go2 X LiDAR-only (`enable_dog_depth:=false`):**
     ```bash
     source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash && python3 ros2_ws/src/dog_bird_bringup/scripts/stage2b_real_e2e_verify.py --mode go2x
     ```
  5. **Review media & pre-merge doc gate:**
     - Generate `< 1 MB` review media in `docs/media/2026-11-30_plan-4b-stage2b-fusion/` with complete verification `README.md`.
     - Write `docs/lessons/2026-11-30-plan-4b-map-fusion-real-mode.md`.
     - Update `README.md`, `AGENTS.md`, and plan status banner before squash-merging `plan-4b/map-fusion-real-mode` into `main`.
- **Commit:** `feat(bringup): add stage2_real launch, Go2 EDU/X mode:=real E2E verification, and review media`
