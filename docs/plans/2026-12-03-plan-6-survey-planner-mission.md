# Plan 6: Stage 4 — Opening Survey, Envelope Planner, Refusals, Routes & Full Mission

> **Status:** Executed, reviewed, and squash-merged into `main` (2026-12-03). All 8 tasks complete; `50/50` ROS 2 + `84/84` training/visibility tests PASS; live `mode:=real` E2E PASS on Go2 EDU (`0.362 m` target err), Go2 X LiDAR-only (`0.335 m` target err), and Infeasible negative control (`0` jumps).
> **Target repo path:** `docs/plans/2026-12-03-plan-6-survey-planner-mission.md`
> **Branch (on execution):** `plan-6/survey-planner-mission` (squash-merged into `main` after pre-merge doc gate)
> **Plan series position:** Plan 6 of 7 — **Stage 4 ("Real decisions")**, following Plan 5 (Stage 3 rough landings & 3D `jump_envelope.yaml`) and feeding Plan 7 (Stage 5 evaluation harness & showcase video).
> **Spec links:** [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md) · [01-intent-and-scene.md](../specs/2026-11-27-bird-guided-blind-jump/01-intent-and-scene.md) · [05-architecture.md](../specs/2026-11-27-bird-guided-blind-jump/05-architecture.md) · [07-perception-fusion-planning.md](../specs/2026-11-27-bird-guided-blind-jump/07-perception-fusion-planning.md) · [08-bird-flight.md](../specs/2026-11-27-bird-guided-blind-jump/08-bird-flight.md) · [09-world-and-knowledge.md](../specs/2026-11-27-bird-guided-blind-jump/09-world-and-knowledge.md) · [12-left-to-builder.md](../specs/2026-11-27-bird-guided-blind-jump/12-left-to-builder.md)
> **Prior lessons:** [Plan 3 lessons](../lessons/2026-11-30-plan-3-sim-ros-bird.md) · [Plan 4a lessons](../lessons/2026-11-30-plan-4a-sensors-dog-pose.md) · [Plan 4b lessons](../lessons/2026-11-30-plan-4b-map-fusion-real-mode.md) · [Plan 5 lessons](../lessons/2026-12-01-plan-5-rough-landings.md)

## Goal Description

Plan 6 delivers **Stage 4 ("Real decisions")** — the complete end-to-end autonomous mission in **`mode:=real`** with zero hardcoded terrain or gap geometry:

1. **Test existing components first (Task 1 gate):** Before writing custom mapping or retraining policies, build the multi-route canyon mission scene (`stage4_mission_canyon.xml`) and validate:
   - reusing the existing C++ `elevation_fusion_node` as a second coarse-resolution (`0.25 m`) survey mapper (`/bird/coarse_map`) at Bird survey altitude (`z = 4.8 m`) with `RTF ≥ 0.95×`;
   - running `rough_v4` + `walk_v1` post-jump handoff (`JUMP_GO -> WALK`) on Gap B under the strict visibility check (`check_scene_visibility()`).
2. **Two-layer mapping (coarse survey + gap-anchored fine map):** Add a `/fusion/anchor_center` (`geometry_msgs/PointStamped`) re-anchoring topic and `require_dog_self_filter` parameter to `elevation_fusion_node` so one C++ binary powers both the persistent `0.25 m` coarse survey map (`/bird/coarse_map`) and each fresh `0.05 m` gap-anchored fine map (`/fused_map`). No new custom ROS message types are added.
3. **Bird opening survey & companion flight (`bird_flight`):** Add `SURVEY` mode (climb to `z = 4.8 m`, fly a short 3-point survey hover pattern covering the route bounding box, descend back to `BUDDY`) and `JUMP_VANTAGE` mode (view both Dog at take-off and landing during the jump), preserving smooth AprilTag lock across route turns.
4. **Envelope-driven Gap Analyzer & Jump-or-Refuse Planner (`envelope.py` + `gap_analyzer.py`):** Measure gap width, drop height, landing roughness, and foothold score strictly from the fine `/fused_map` (zero hardcoded gap geometry), compare against Plan 5's measured `config/jump_envelope.yaml` (`≥ 90%`, strict 0-N), select the best foothold landing target & take-off pose, and emit `dog_bird_interfaces/msg/RouteDecision` (`DECISION_JUMP`, `DECISION_REFUSE`, or `DECISION_INFEASIBLE`).
5. **Coarse Route Ranker & Gap-Ahead Detector (`route_planner.py`):** Load only authored mission target + candidate route waypoints (`nav_msgs/Path`), rank routes on `/bird/coarse_map` by length and obvious wall blockages (**never** deciding jumpability from the coarse map), and detect upcoming drops along the active route to trigger close-up scouting.
6. **Full Mission Manager (`mission_manager`):** Orchestrate `WAIT_FOR_LOCK -> SURVEY -> RANK_ROUTES -> FOLLOW_ROUTE -> SCOUT_GAP -> (REFUSE & DETOUR | JUMP) -> TARGET_REACHED / MISSION_INFEASIBLE`, driving Dog via `/dog/cmd_vel` and `/dog/jump`, Bird via `/bird/mode` and `/bird/{survey,scout}_target`, and publishing `/planner/route_decision`, `/planner/active_route`, `/mission/state`, and `/planner/decision_marker`.
7. **Stage 4 live `mode:=real` verification & review media:** Verify the complete mission (`SURVEY -> REFUSE Gap A -> DETOUR Route B -> JUMP Gap B -> REACH TARGET ≤ 1.0 m`) in `mode:=real` (`gt_quarantine_guard` active, **0** `/ground_truth/*` subscribers) for **Go2 EDU**, **Go2 X (LiDAR-only)**, and an **all-routes-infeasible** negative control (`DECISION_INFEASIBLE`, 0 jumps attempted).

### Demo at the end of this plan

In `mode:=real` (`gt_quarantine_guard` active, **0** `/ground_truth/*` subscribers, zero hardcoded gap geometry):
- On `stage4_mission_canyon.xml` with `config/missions/stage4_canyon.yaml` (authored: GPS target `(8.2, 0.0, -0.25)` and two candidate routes `route_A` and `route_B`):
  1. Bird locks onto Dog's AprilTag, climbs to `z = 4.8 m`, flies the 3-point opening survey to build `/bird/coarse_map`, and returns to `BUDDY`.
  2. Planner ranks `route_A` #1 (shorter) on `/bird/coarse_map`; Dog walks along `route_A` with Bird escorting low beside it.
  3. Gap-ahead detector spots the drop ahead of Dog → fine `/fused_map` anchors at the gap → Bird scouts Gap A (`0.80 m` wide) → Planner measures `~0.80 m > 0.50 m` envelope max → publishes **`RouteDecision(DECISION_REFUSE)`** and switches to `route_B`.
  4. Dog detours back through the safe plateau junction onto `route_B` → Gap-ahead detector spots Gap B (`0.45 m` wide, `0.25 m` drop, `0.02 m` uneven 20 cm rubble) → fine `/fused_map` anchors at Gap B → Bird scouts Gap B → Planner measures Gap B inside `config/jump_envelope.yaml`, picks the best foothold target & take-off pose, publishes **`RouteDecision(DECISION_JUMP)`**, and triggers `/dog/jump`.
  5. Dog accumulates L1 LiDAR at take-off, freezes `/fused_map` → `/dog/jump_map`, jumps Gap B with **0-N trunk/knee contact** (`final_err ≤ 0.15 m`, 2 s hold), resumes walking (`JUMP_GO -> WALK`), and stops within **`≤ 1.0 m`** of the GPS target on the lower ledge (`MISSION_COMPLETE`).
- Passes for both **Go2 EDU** (`enable_dog_depth:=true`) and **Go2 X** (`enable_dog_depth:=false`, LiDAR-only), plus the **infeasible mission** test (`DECISION_INFEASIBLE`, 0 jumps), backed by `< 1 MB` review media.

---

## Decisions in This Plan

> [!IMPORTANT]
> **Agent-proposed defaults (please confirm or overrule before execution):**
> 1. **Reuse `elevation_fusion_node` for `/bird/coarse_map` (zero new C++ mapping node):** Launch a second process of `elevation_fusion_node` (`coarse_elevation_fusion`) with `resolution: 0.25`, `length_x: 16.0`, `length_y: 14.0`, `publish_hz: 2.0`, `require_dog_self_filter: false`, subscribing only to `/bird/depth/points` and remapping `/fused_map -> /bird/coarse_map`. Gate-tested in Task 1 for CPU/RTF (`≥ 0.95×`).
> 2. **Re-anchor fine `/fused_map` via standard `geometry_msgs/PointStamped` (`/fusion/anchor_center`):** Preserves `05-architecture.md`'s rule of only two custom interfaces (`Jump.action`, `RouteDecision.msg`). Each gap gets a clean `6.0 m × 6.0 m` (`0.05 m` cell) map anchored when Bird starts close-up scouting.
> 3. **Survey altitude `z = 4.8 m` with a 3-point overhead hover pattern:** Stays well inside Bird's stereo depth `max_range_m = 8.0` (avoiding quadratic noise blow-up per `09-world-and-knowledge.md` and `13-sensors.md`) while covering the `~12 m × 8 m` canyon in ~`12–15 s` sim time.
> 4. **Stage 4 mission world gap parameters (matched to Plan 5's measured `config/jump_envelope.yaml`):**
>    - **Gap A (refused):** `0.80 m` wide, `0.25 m` drop, `0.02 m` rubble — decisively outside the `0.50 m` measured envelope max.
>    - **Gap B (jumped):** `0.45 m` wide, `0.25 m` drop, `0.02 m` uneven 20 cm rubble — squarely inside `config/jump_envelope.yaml`'s `≥ 90%` passing cell (`0.50 m` max at `0.25 m` drop / `0.02 m` rough).
>    - **Strict blind-landing occluder on Gap B:** Per Plan 5's open item #1, Task 1 tests whether a stepped/low far-side occluder lip achieves `landing_lidar_hits == 0` AND `landing_depth_hits == 0` with `rough_v4` (`≥ 90%` 0-N); if a `+0.08–0.12 m` lip is required and `rough_v4` clips it, Task 1 triggers a short warm-start lip fine-tune (`rough_v4_lip`, ~15 min on RTX 3080) rather than loosening the visibility rule.
> 5. **Post-jump walker (`walk_v1` vs `walk_rough_v2`):** Use `walk_v1` by default (holds `0.31 m` standing height matching `rough_v4` take-off) and verify in Task 1 that `walk_v1` walks cleanly off `0.02 m` 20 cm rubble after `JUMP_GO -> WALK` handoff; if `walk_v1` snags on `0.02 m` rubble, add a `0.5 s` stand-up transition in `PolicyRunner` and switch to `walk_rough_v2`.
> 6. **Safe detour routing via shared upstream junction waypoint:** Authored `route_A` and `route_B` share a safe plateau junction waypoint (`(2.5, 0.0)`, `1.5 m` behind Gap A's near edge), so when `route_A` is refused, `mission_manager` backtracks to the junction before turning onto `route_B` — never cutting diagonally across an unmapped cliff.

---

## Global Constraints & Review Focus

### Global Constraints (from `AGENTS.md`)
- **Stop points for the user (never loosen tolerances):**
  - Model joint ranges wider than `config/robots/go2_edu.yaml`.
  - MuJoCo Warp vs CPU MuJoCo disagreeing by **> 2 cm** (if a Task 1 lip fine-tune is triggered).
- **No ground truth at run time:** Stage 4 runs strictly in `mode:=real` with `gt_quarantine_guard` (`abort_on_violation:=True`, **0** `/ground_truth/*` subscribers). Only `/bird/odom` (GT + VIO drift noise) is used for Bird pose.
- **No hardcoded terrain or gaps:** Mission YAML contains **only** the target coordinate (`PoseStamped`) and candidate route waypoints (`nav_msgs/Path`). Every gap's location, width, drop, roughness, take-off pose, and landing target must be measured live from sensor-built maps.
- **Coarse map boundary rule (`09-world-and-knowledge.md`):** `/bird/coarse_map` is used only for route ranking and triggering close-up scouting — **never** for jump-or-refuse decisions and **never** for the jump policy.
- **Strict 0-N contact & visibility rule:** Gap B must pass `check_scene_visibility()`, and live jumps must satisfy upright landing, 0-N `is_failure_contact_geom`, `≤ 0.15 m` landing error, and 2 s hold.
- **Go2 X compatibility:** Full Stage 4 mission must pass both Go2 EDU (`enable_dog_depth:=true`) and Go2 X (`enable_dog_depth:=false`, LiDAR-only).
- **Data & media hygiene:** Recorded maps/logs go under `$DOGBIRD_DATA`; `< 1 MB` review media + `README.md` go under `docs/media/2026-12-03_plan-6-stage4-mission/`.

### Review Focus (concrete failure modes pinned by tests)
1. **Hardcoded gap geometry or coarse-map jumpability leak:** If the planner decides jump/refuse from `/bird/coarse_map` or reads gap coordinates from config, the mission violates `09-world-and-knowledge.md`. **Pinned by:** `test_route_planner.py::test_coarse_ranker_never_refuses_wide_gap` and `test_gap_analyzer.py::test_measures_gap_purely_from_fine_grid_map`.
2. **Stale cells from Gap A polluting Gap B's fine map:** Without re-anchoring and clearing `/fused_map` when switching gaps, Gap A's points could corrupt Gap B's height/roughness estimate. **Pinned by:** `test_elevation_fusion.cpp::RecenterClearsOldDataAndMovesGrid`.
3. **Envelope threshold mismatch (jumping an unsafe gap or refusing a jumpable one):** Optimistic extrapolation past `config/jump_envelope.yaml`'s `≥ 90%` cells would cause crashes on wide/rough gaps. **Pinned by:** `test_gap_analyzer.py::test_refuses_outside_envelope_and_accepts_inside` and `test_mission_manager.py::test_all_routes_refused_ends_infeasible`.
4. **Post-jump `JUMP_GO -> WALK` handoff stall or fall:** After landing on uneven 20 cm rubble, transitioning back to `walk_v1` must walk cleanly to the GPS target without tripping or losing AprilTag lock. **Pinned by:** Task 1 gate check + Task 8 live `mode:=real` E2E (`final_target_dist_m <= 1.0`).
5. **Ground-truth quarantine violation in new mission nodes:** Any accidental subscription to `/ground_truth/*` by `mission_manager`, `bird_flight`, or `coarse_elevation_fusion` invalidates real-mode results. **Pinned by:** `test_gt_quarantine.py` + live `gt_quarantine_guard` (`abort_on_violation:=True`, `0` GT subs) in Task 8.

---

## Architecture Overview

```mermaid
flowchart LR
  subgraph CFG["Authored at Spawn (Zero Terrain)"]
    MYAML["config/missions/stage4_canyon.yaml<br/>(GPS target + route_A, route_B waypoints)"]
    ENVY["config/jump_envelope.yaml<br/>(Plan 5 measured 3D >=90% envelope)"]
  end

  subgraph SIM["mujoco_sim_node (C++ MuJoCo 3.11 + ONNX)"]
    WORLD["stage4_mission_canyon.xml<br/>(Gap A 0.80 m, Gap B 0.45 m rough)"]
    SENS["Bird RGB/Depth + Dog L1/Depth/IMU/Joints"]
    POL["PolicyRunner (50 Hz lockstep)<br/>walk_v1 <-> rough_v4"]
    WORLD --> SENS
  end

  subgraph PERC["Perception & Two-Layer Fusion (C++, mode:=real)"]
    EKF["apriltag_ros + bird_tag_pose<br/>+ dog_leg_odom + EKF -> /dog/odom"]
    COARSE["coarse_elevation_fusion (0.25 m)<br/>Bird depth -> /bird/coarse_map"]
    FINE["elevation_fusion (0.05 m, gap-anchored)<br/>Dog + Bird -> /fused_map<br/>(re-anchored via /fusion/anchor_center)"]
    SENS --> EKF
    SENS --> COARSE
    SENS --> FINE
  end

  subgraph PLAN["Stage 4 Decision & Mission Stack (Python, dog_bird_planner)"]
    MM["mission_manager<br/>SURVEY -> RANK -> FOLLOW -> SCOUT<br/>-> REFUSE/DETOUR | JUMP -> TARGET"]
    RP["route_planner.py<br/>coarse ranking + gap-ahead trigger"]
    GA["gap_analyzer.py + envelope.py<br/>fine-map width/drop/roughness/foothold<br/>-> RouteDecision"]
    BF["bird_flight<br/>SURVEY / BUDDY / SCOUT_LANDING / JUMP_VANTAGE"]
    DC["dog_commander<br/>/dog/jump action (freeze + jump + 2s hold)"]

    MYAML --> MM
    ENVY --> GA
    COARSE --> RP --> MM
    FINE --> GA --> MM
    EKF --> MM
    MM --> BF --> SIM
    MM --> DC --> POL
    MM -- "/dog/cmd_vel" --> POL
    MM -- "/fusion/anchor_center" --> FINE
  end
```

---

## Tasks

### Task 1: Existing-Component Gate — Stage 4 Mission World, Coarse Fusion Reuse & `rough_v4`/`walk_v1` Handoff

**Goal:** Build the procedural Stage 4 multi-route canyon scene (`stage4_mission_canyon.xml`) + infeasible variant (`stage4_infeasible_canyon.xml`) + authored mission YAML (`config/missions/stage4_canyon.yaml`), then gate-test existing components before building custom code:
1. Verify `elevation_fusion_node` reused at `0.25 m` (`16 × 14 m`) maps the canyon from `z = 4.8 m` at `RTF ≥ 0.95×`.
2. Verify `check_scene_visibility()` on Gap B and run a 20-trial CPU MuJoCo `rough_v4` + post-jump `walk_v1` handoff check.

- **Files:**
  - Create: `ros2_ws/src/dog_bird_sim/scripts/build_stage4_mission_scene.py`
  - Create: `ros2_ws/src/dog_bird_sim/scenes/stage4_mission_canyon.xml`
  - Create: `ros2_ws/src/dog_bird_sim/scenes/stage4_infeasible_canyon.xml`
  - Create: `config/missions/stage4_canyon.yaml`
  - Create: `config/missions/stage4_infeasible.yaml`
  - Create: `docs/experiments/2026-12-03-plan-6-stage4-gate.md`
  - Test: `ros2_ws/src/dog_bird_sim/test/test_visibility_rule.py` (append Stage 4 scene & Go2 joint-limit tests)
- **Interfaces:**
  - Produces: `build_stage4_mission_scene(out_path, gap_a_width=0.80, gap_b_width=0.45, drop=0.25, roughness=0.02, seed=4)` -> `Path`
  - Produces: Mission YAML schema `{target: {x, y, z, yaw}, survey_altitude_m: 4.8, routes: [{id: "route_A", waypoints: [[x, y], ...]}, {id: "route_B", waypoints: [[x, y], ...]}]}` (zero gap geometry!)
- **Steps:**
  - [ ] Write failing test `test_stage4_mission_scene_loads_and_passes_visibility_and_limits` in `ros2_ws/src/dog_bird_sim/test/test_visibility_rule.py` (checks Go2 joint ranges vs `config/robots/go2_edu.yaml`, both Gap A and Gap B terrain exist, and Gap B passes `check_scene_visibility()`).
  - [ ] Implement `build_stage4_mission_scene.py` generating:
    - Upper plateau (`x ∈ [-1.0, 4.0]`, `y ∈ [-5.0, 3.0]`, `z = 0.0`) with canyon channel along `x > 4.0`:
      - North lane (`y ∈ [-1.2, +1.2]`): **Gap A** (`0.80 m` wide, `x ∈ [4.0, 4.80]`), landing at `z = -0.25 m`.
      - South lane (`y ∈ [-4.2, -1.8]`): **Gap B** (`0.45 m` wide, `x ∈ [4.0, 4.45]`), landing at `z = -0.25 m` with `0.02 m` 20 cm uneven rubble patch (`1.8 × 1.8 m`) and far-side occluder lip passing `check_scene_visibility()`.
      - Dividing canyon barrier (`y ∈ [-1.8, -1.2]`, `x > 4.0`) separating lanes cleanly, opening onto the shared lower target ledge (`x ∈ [6.2, 10.0]`, `y ∈ [-4.5, 2.5]`, `z = -0.25 m`) where GPS target `(8.2, 0.0, -0.25)` sits.
  - [ ] Author `config/missions/stage4_canyon.yaml` and `stage4_infeasible.yaml` with **only** target pose and candidate route waypoints (`route_A` shorter via `(1.5,0)->(2.5,0)->(6.5,0)->(8.2,0)`, `route_B` longer detour via `(1.5,0)->(2.5,0)->(2.5,-3.0)->(6.5,-3.0)->(8.2,-3.0)->(8.2,0)`).
  - [ ] Run the Task 1 gate checks (20-trial CPU MuJoCo `rough_v4` on Gap B + `JUMP_GO -> WALK` 2 m walk-off with `walk_v1`; coarse-resolution `elevation_fusion_node` RTF benchmark) and write `docs/experiments/2026-12-03-plan-6-stage4-gate.md`.
    - *If `rough_v4` fails `< 90%` on Gap B's strict occluder lip:* run a targeted warm-start fine-tune segment (`rough_v4_lip`, `training/.venv`) and verify `< 2 cm` CPU–Warp parity before continuing.
    - *If `walk_v1` snags on `0.02 m` rubble after landing:* add a `0.5 s` stand-up transition in `PolicyRunner` and switch to `walk_rough_v2`.
- **Verification:**
  ```bash
  cd training && uv run python -m pytest ../ros2_ws/src/dog_bird_sim/test/test_visibility_rule.py -v
  ```
- **Commit:** `feat(sim): add stage4 multi-route canyon scene, mission yaml, and task 1 gate report`

---

### Task 2: Gap-Anchored Fine Fusion (`/fusion/anchor_center`) & Coarse Survey Mode (`dog_bird_perception`)

**Goal:** Enable one `elevation_fusion_node` binary to serve both the persistent `0.25 m` coarse survey map (`/bird/coarse_map`) and the re-anchorable `0.05 m` gap-anchored fine map (`/fused_map`).

- **Files:**
  - Modify: `ros2_ws/src/dog_bird_perception/include/dog_bird_perception/elevation_fusion.hpp`
  - Modify: `ros2_ws/src/dog_bird_perception/src/elevation_fusion.cpp`
  - Modify: `ros2_ws/src/dog_bird_perception/include/dog_bird_perception/elevation_fusion_node.hpp`
  - Modify: `ros2_ws/src/dog_bird_perception/src/elevation_fusion_node.cpp`
  - Test: `ros2_ws/src/dog_bird_perception/test/test_elevation_fusion.cpp`
- **Interfaces:**
  - Consumes: `/fusion/anchor_center` (`geometry_msgs/PointStamped`) — clears grid and sets `(center_x, center_y) = (point.x, point.y)`
  - Consumes: ROS parameter `require_dog_self_filter` (`bool`, default `true`; set `false` on `coarse_elevation_fusion` so survey mapping works even if Dog TF is temporarily unavailable)
  - Produces: `ElevationFusionGrid::recenter(double center_x, double center_y)`
- **Steps:**
  - [ ] Write failing GTest `RecenterClearsOldDataAndMovesGrid` in `test_elevation_fusion.cpp` asserting that after inserting points near `(4.0, 0.0)` and calling `recenter(4.0, -3.0)`, the old points are gone, the grid pose center is `(4.0, -3.0)`, and points near `(4.0, -3.0)` fuse cleanly.
  - [ ] Implement `ElevationFusionGrid::recenter(double center_x, double center_y)` in `elevation_fusion.{hpp,cpp}` (updates `cfg_.center_x/y`, re-initializes `grid_map::GridMap` position via `setGeometry` + `reset()`).
  - [ ] Add `require_dog_self_filter_` parameter and `/fusion/anchor_center` (`geometry_msgs/PointStamped`) subscription in `ElevationFusionNode` (thread-safe under `map_mutex_`, logs anchor move).
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --packages-select dog_bird_perception && colcon test --packages-select dog_bird_perception && colcon test-result --verbose
  ```
- **Commit:** `feat(perception): add /fusion/anchor_center recentering and coarse-survey self-filter toggle`

---

### Task 3: Bird Opening Survey & Jump-Vantage Flight Modes (`bird_flight.py`)

**Goal:** Extend `bird_flight.py` with `SURVEY` (climb to `z = 4.8 m`, fly survey hover waypoints) and `JUMP_VANTAGE` (hold vantage seeing both Dog at take-off and landing during the jump), while preserving `BUDDY`, `SCOUT`, `SCOUT_LANDING`, and `HOVER`.

- **Files:**
  - Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/bird_flight.py`
  - Test: `ros2_ws/src/dog_bird_planner/test/test_planner_unit.py`
- **Interfaces:**
  - Consumes: `/bird/mode` (`std_msgs/String`: `BUDDY | SCOUT | SCOUT_LANDING | SURVEY | JUMP_VANTAGE | HOVER`), `/bird/survey_target` (`geometry_msgs/PoseStamped`), `/bird/scout_target` (`geometry_msgs/PoseStamped`)
  - Produces: `/bird/cmd_vel` (`geometry_msgs/Twist`), helper functions `compute_survey_cmd(bird_xyz, bird_yaw, target_xyz, target_yaw, max_xy_speed=1.2, max_z_speed=0.8)` and `compute_jump_vantage_cmd(bird_xyz, bird_yaw, takeoff_xy, landing_xyz, jump_yaw)`
- **Steps:**
  - [ ] Write failing unit tests in `test_planner_unit.py`:
    - `test_survey_cmd_climbs_and_clamps_velocity` (checks climb from `z = 1.8` to `4.8 m`, speed clamping, zero output at target).
    - `test_jump_vantage_cmd_sees_takeoff_and_landing` (checks lateral offset + altitude placing both take-off and landing inside the gimbal FOV).
  - [ ] Implement `compute_survey_cmd` and `compute_jump_vantage_cmd` in `bird_flight.py` and wire `/bird/survey_target` subscription + `SURVEY` / `JUMP_VANTAGE` branches in `BirdFlight._on_timer()`.
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --packages-select dog_bird_planner && colcon test --packages-select dog_bird_planner && colcon test-result --verbose
  ```
- **Commit:** `feat(planner): add SURVEY and JUMP_VANTAGE flight modes to bird_flight`

---

### Task 4: Envelope Loader & Fine-Map Gap Analyzer (`envelope.py` + `gap_analyzer.py`)

**Goal:** Build the core Stage 4 decision logic: load `config/jump_envelope.yaml` and measure gap width, drop, landing roughness, and foothold quality strictly from the fine `/fused_map` to output `RouteDecision` (`JUMP` or `REFUSE`) plus optimal `takeoff_pose` and `landing_target`.

- **Files:**
  - Create: `ros2_ws/src/dog_bird_planner/dog_bird_planner/envelope.py`
  - Create: `ros2_ws/src/dog_bird_planner/dog_bird_planner/gap_analyzer.py`
  - Create: `ros2_ws/src/dog_bird_planner/test/test_gap_analyzer.py`
- **Interfaces:**
  - Produces: `JumpEnvelope.from_yaml(path) -> JumpEnvelope` with `.is_jumpable(width_m, drop_m, roughness_m, width_margin_m=0.0) -> tuple[bool, str]`
  - Produces: `GapAssessment` dataclass (`measured_width_m`, `measured_drop_m`, `measured_roughness_m`, `foothold_score`, `decision: int`, `reason: str`, `takeoff_pose: tuple[float, float, float, float] | None`, `landing_target: tuple[float, float, float, float] | None`)
  - Produces: `assess_gap_from_grid_map(grid_map: GridMap, dog_xy: tuple[float, float], jump_yaw: float, envelope: JumpEnvelope, ...) -> GapAssessment`
- **Steps:**
  - [ ] Write failing unit tests in `test_gap_analyzer.py`:
    - `test_envelope_loads_plan5_yaml_and_checks_boundaries` (accepts `(0.45, 0.25, 0.02)`, refuses `(0.80, 0.25, 0.02)`, refuses `(0.45, 0.25, 0.06)`, refuses step-up `drop = -0.10`).
    - `test_measures_gap_purely_from_fine_grid_map` (synthetic 5 cm `GridMap` for `0.45 m` rough gap and `0.80 m` wide gap → measured width/drop within `±0.05 m`, correct `DECISION_JUMP` vs `DECISION_REFUSE`).
    - `test_picks_flattest_lateral_foothold_patch` (landing with rough left side and smoother right side → picks right-side landing target with higher `foothold_score`).
    - `test_rotated_gap_heading_measurement` (`+90°` and `-45°` gaps measured accurately with aligned `takeoff_pose` / `landing_target`).
    - `test_real_stage3_npz_map_assesses_as_jumpable` (if `$DOGBIRD_DATA/real_maps/` has a Stage 3 `.npz` snapshot, convert to `GridMap` and verify `DECISION_JUMP` with accurate width/drop; skip cleanly if no local data).
  - [ ] Implement `envelope.py` (conservative grid-cell lookup: for a query `(w, d, r)`, checks that all bounding `(drop_bin, roughness_bin)` neighbours have `max_gap >= w + width_margin_m`, never extrapolating past measured max drop/roughness).
  - [ ] Implement `gap_analyzer.py` (longitudinal strip profiling along `jump_yaw` from Dog's position forward `0.2..2.5 m`, near-edge & far-edge detection, sliding `0.70 × 0.70 m` landing foothold window across lateral offsets `v ∈ [-0.50, +0.50] m`, `roughness = 0.5 * (p95 - p05)`, `foothold_score` combining valid coverage, low variance, and low roughness, returning `takeoff_pose` at `0.30 m` standoff behind `u_near`).
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon test --packages-select dog_bird_planner --pytest-args -k test_gap_analyzer && colcon test-result --verbose
  ```
- **Commit:** `feat(planner): add JumpEnvelope loader and fine-map GapAnalyzer`

---

### Task 5: Coarse Route Ranker & Gap-Ahead Detector (`route_planner.py`)

**Goal:** Load authored mission YAML (`target` + candidate routes), rank non-refused routes on `/bird/coarse_map` by length and tall blockages (never refusing gaps from the coarse map), and detect upcoming terrain drops along the active route to trigger close-up scouting.

- **Files:**
  - Create: `ros2_ws/src/dog_bird_planner/dog_bird_planner/route_planner.py`
  - Create: `ros2_ws/src/dog_bird_planner/test/test_route_planner.py`
- **Interfaces:**
  - Produces: `MissionConfig.from_yaml(path) -> MissionConfig` (`target_xyz_yaw`, `survey_altitude_m`, `routes: list[CandidateRoute]`)
  - Produces: `compute_survey_waypoints(mission: MissionConfig) -> list[tuple[float, float, float, float]]` (3-point overhead hover pattern covering the route bounding box at `survey_altitude_m`)
  - Produces: `rank_routes(routes, coarse_map: GridMap | None, refused_ids: set[str]) -> list[CandidateRoute]`
  - Produces: `detect_gap_ahead(grid_map: GridMap, dog_xy: tuple[float, float], route: CandidateRoute, wp_idx: int, lookahead_m: float = 1.6) -> tuple[bool, tuple[float, float], float]` (`found`, `gap_center_xy`, `crossing_yaw`)
- **Steps:**
  - [ ] Write failing unit tests in `test_route_planner.py`:
    - `test_coarse_ranker_never_refuses_wide_gap` (shorter `route_A` with a `0.80 m` gap is still ranked #1 over longer `route_B` on `/bird/coarse_map`).
    - `test_coarse_ranker_demotes_tall_wall_and_skips_refused` (tall wall `+0.60 m` demotes a route; adding `route_A` to `refused_ids` returns `[route_B]`; refusing all returns `[]`).
    - `test_detect_gap_ahead_triggers_before_drop_without_hardcoding` (detects drop `1.0 m` ahead along `+X` and `-Y` routes, ignores flat plateau).
    - `test_survey_waypoints_cover_route_bbox` (waypoints stay within `[4.0, 5.5] m` altitude and span the routes' XY bounding box).
  - [ ] Implement `route_planner.py`.
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon test --packages-select dog_bird_planner --pytest-args -k test_route_planner && colcon test-result --verbose
  ```
- **Commit:** `feat(planner): add coarse route ranker, survey pattern, and gap-ahead detector`

---

### Task 6: Full Mission Manager Node (`mission_manager.py`) & `dog_commander` Integration

**Goal:** Implement the `mission_manager` ROS 2 node orchestrating the complete Stage 4 state machine, wiring `/bird/coarse_map`, `/fused_map`, `/dog/odom`, `/bird/odom`, `/fusion/anchor_center`, `/bird/mode`, `/dog/cmd_vel`, `/dog/jump`, and publishing `/planner/route_decision`, `/planner/active_route`, `/mission/target`, `/mission/state`, and `/planner/decision_marker`.

- **Files:**
  - Create: `ros2_ws/src/dog_bird_planner/dog_bird_planner/mission_manager.py`
  - Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/dog_commander.py` (ensure Bird switches to `JUMP_VANTAGE` during `PHASE_JUMPING` and returns to `BUDDY` on landing)
  - Modify: `ros2_ws/src/dog_bird_planner/setup.py` (register `mission_manager = dog_bird_planner.mission_manager:main`)
  - Create: `ros2_ws/src/dog_bird_planner/test/test_mission_manager.py`
- **Interfaces:**
  - Consumes: `/dog/odom`, `/bird/odom`, `/bird/coarse_map`, `/fused_map`, `/dog/jump` (ActionClient), parameters `mission_yaml`, `envelope_yaml`, `target_tolerance_m` (default `0.40`, spec `≤ 1.0`), `auto_start` (default `true`)
  - Produces: `/dog/cmd_vel`, `/bird/mode`, `/bird/survey_target`, `/bird/scout_target`, `/fusion/anchor_center`, `/planner/route_decision` (`dog_bird_interfaces/msg/RouteDecision`), `/planner/active_route` (`nav_msgs/Path`), `/mission/target` (`geometry_msgs/PoseStamped`), `/mission/state` (`std_msgs/String`), `/planner/decision_marker` (`visualization_msgs/Marker`)
- **Steps:**
  - [ ] Write failing state-machine unit tests in `test_mission_manager.py` (using a pure `MissionStateMachine` core class decoupled from `rclpy` timers):
    - `test_mission_happy_path_survey_refuse_detour_jump_target`: simulates `SURVEY -> RANK(A) -> SCOUT(Gap A) -> REFUSE -> DETOUR(B) -> SCOUT(Gap B) -> JUMP -> FOLLOW -> MISSION_COMPLETE`, asserting exact `RouteDecision` sequence `[REFUSE(route_A), JUMP(route_B)]`.
    - `test_mission_all_routes_refused_ends_infeasible`: both routes refused → emits `RouteDecision(DECISION_INFEASIBLE)`, state `MISSION_INFEASIBLE`, `0` jump calls.
    - `test_detour_backtracks_to_shared_junction_waypoint`: after refusing Gap A at `(3.1, 0.0)`, Dog's next target waypoint on `route_B` is the safe upstream junction `(2.5, 0.0)`, not a diagonal cut across the canyon.
  - [ ] Implement `MissionStateMachine` and `MissionManagerNode` in `mission_manager.py`, register entry point in `setup.py`, and update `dog_commander.py` to publish `JUMP_VANTAGE` during `PHASE_JUMPING` and `BUDDY` on completion.
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --packages-select dog_bird_planner && colcon test --packages-select dog_bird_planner && colcon test-result --verbose
  ```
- **Commit:** `feat(planner): implement mission_manager state machine and RouteDecision publishing`

---

### Task 7: Stage 4 Launch File & RViz Visualization (`dog_bird_bringup`)

**Goal:** Wire the full Stage 4 stack into `stage4_mission.launch.py` and `stage4.rviz`, supporting `mode:=real|oracle`, Go2 EDU & Go2 X (`enable_dog_depth:=true|false`), and both canyon and infeasible missions.

- **Files:**
  - Create: `ros2_ws/src/dog_bird_bringup/launch/stage4_mission.launch.py`
  - Create: `ros2_ws/src/dog_bird_bringup/config/stage4.rviz`
  - Modify: `ros2_ws/src/dog_bird_bringup/setup.py` (verify `launch/` and `config/` install rules include new files)
- **Interfaces:**
  - Launch args: `mode` (`real`), `rviz` (`false`), `enable_rendering` (`true`), `enable_dog_depth` (`true`), `scene_xml` (`stage4_mission_canyon.xml`), `mission_yaml` (`config/missions/stage4_canyon.yaml`), `envelope_yaml` (`config/jump_envelope.yaml`), `walk_policy`, `jump_policy`, `record_maps` (`true`), `record_tag` (`stage4_edu`), `eval_summary_path` (`""`)
- **Steps:**
  - [ ] Create `stage4_mission.launch.py` launching:
    - `mujoco_sim_node` (spawn `dog_init: (1.5, 0.0, 0.32)`, `bird_init: (0.8, 0.0, 1.8)`)
    - `gt_quarantine_guard` (`mode:=mode`, `abort_on_violation:=True`)
    - Real pose & perception stack (`apriltag_node`, `dog_leg_odom`, `bird_tag_pose`, `ekf_filter_node`, `bird_depth_to_points`, conditional `dog_depth_to_points`)
    - **`coarse_elevation_fusion`** (`elevation_fusion_node` with `resolution: 0.25`, `length_x: 16.0`, `length_y: 14.0`, `center_x: 4.5`, `center_y: -1.5`, `publish_hz: 2.0`, `require_dog_self_filter: False`, remapped `/fused_map -> /bird/coarse_map` and `/dog/lidar/points -> /unused_lidar`, `/dog/depth/points -> /unused_dog_depth`)
    - **`elevation_fusion`** (gap-anchored fine map, `resolution: 0.05`, `length_x: 6.0`, `length_y: 6.0`, `center_x: 4.2`, `center_y: 0.0`, `publish_hz: 5.0`)
    - `dog_commander`, `bird_flight`, `mission_manager`, `frozen_map_recorder`, optional `rviz2` (`stage4.rviz`).
  - [ ] Create `stage4.rviz` showing `/bird/coarse_map`, `/fused_map`, `/planner/active_route`, `/mission/target`, `/planner/decision_marker`, TF, Bird RGB, and Dog front RGB.
  - [ ] Build workspace and verify `ros2 launch dog_bird_bringup stage4_mission.launch.py --show-args`.
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --packages-select dog_bird_bringup && ros2 launch dog_bird_bringup stage4_mission.launch.py --show-args
  ```
- **Commit:** `feat(bringup): add stage4_mission.launch.py and stage4.rviz`

---

### Task 8: Stage 4 Live `mode:=real` E2E Verification (Go2 EDU, Go2 X & Infeasible), Review Media & Pre-Merge Doc Gate

**Goal:** Prove the entire Stage 4 mission end-to-end in live `mode:=real` (`0` `/ground_truth/*` subscribers), record `< 1 MB` review media, run full test suites, and complete the pre-merge documentation gate.

- **Files:**
  - Create: `ros2_ws/src/dog_bird_bringup/scripts/stage4_mission_e2e_verify.py`
  - Create: `ros2_ws/src/dog_bird_bringup/scripts/record_stage4_media.py`
  - Create: `docs/media/2026-12-03_plan-6-stage4-mission/stage4_mission_real.gif` (`< 1 MB`)
  - Create: `docs/media/2026-12-03_plan-6-stage4-mission/README.md`
  - Create: `docs/lessons/2026-12-03-plan-6-survey-planner-mission.md`
  - Modify: `README.md`, `AGENTS.md`, `docs/plans/2026-12-03-plan-6-survey-planner-mission.md` (status banner)
- **Pass criteria (all in `mode:=real`, `gt_quarantine_guard` alive, `0` `/ground_truth/*` runtime subs):**
  1. **Go2 EDU (`enable_dog_depth:=true`):**
     - `SURVEY` populates `/bird/coarse_map` (`≥ 60%` route corridor coverage).
     - `RouteDecision` #1: `route_A` **`DECISION_REFUSE`** (`measured_width_m ∈ [0.70, 0.90]`).
     - `RouteDecision` #2: `route_B` **`DECISION_JUMP`** (`measured_width_m ∈ [0.38, 0.52]`).
     - Jump succeeds with **0-N trunk/knee contact**, `final_jump_err ≤ 0.15 m`, 2 s hold.
     - Dog walks to GPS target and finishes `MISSION_COMPLETE` with `gt_target_dist_m ≤ 1.0 m`, `RTF ≥ 0.90×`.
  2. **Go2 X LiDAR-only (`enable_dog_depth:=false`):** Same pass criteria!
  3. **Infeasible Mission (`stage4_infeasible_canyon.xml`):**
     - Refuses both `route_A` and `route_B`, publishes **`DECISION_INFEASIBLE`**, finishes `MISSION_INFEASIBLE`, **0** `/dog/jump` goals sent.
- **Steps:**
  - [ ] Implement `stage4_mission_e2e_verify.py` (monitors `/mission/state`, `/planner/route_decision`, `/bird/coarse_map`, `/fused_map`, `/dog/odom`, `/ground_truth/dog/odom` [external evaluator only, never runtime], `/ground_truth/failure_contact`, and `gt_quarantine_guard` health; exits 0 only if all pass criteria hold).
  - [ ] Run Go2 EDU, Go2 X LiDAR-only, and Infeasible live `mode:=real` E2E runs; save logs to `.agents/runs/plan-6-survey-planner-mission/`.
  - [ ] Implement `record_stage4_media.py` and record `< 1 MB` 3-panel GIF (`Bird RGB | Dog RGB | Top-down Coarse+Fused Map + RouteDecision HUD`) + `docs/media/2026-12-03_plan-6-stage4-mission/README.md`.
  - [ ] Run full regression suites:
    ```bash
    cd training && uv run python -m pytest -v -m "not gpu"
    source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon test && colcon test-result --verbose
    ```
  - [ ] Complete pre-merge doc gate: write `docs/lessons/2026-12-03-plan-6-survey-planner-mission.md`, update `README.md` (Stage 4 ✅ + new showcase GIF + Stage 4 run command), `AGENTS.md` (Stage 4 status + Plan 7 next up), and Plan 6 status banner, then squash-merge into `main`.
- **Commit:** `feat(stage4): verify full mode:=real mission (EDU, Go2 X, infeasible) and add media`
