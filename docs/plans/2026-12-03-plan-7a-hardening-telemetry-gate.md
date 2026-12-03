# Plan 7a: Stage 5a — System Hardening, Hardware-Safety Telemetry & Strict-Visibility Gate

> **Status:** Executed, reviewed, and squash-merged into `main` (2026-12-03).
> **Target repo path:** `docs/plans/2026-12-03-plan-7a-hardening-telemetry-gate.md`
> **Branch (on execution):** `plan-7a/hardening-telemetry-gate` (squash-merged into `main` after pre-merge doc gate)
> **Plan series position:** Plan 7a of 7 — **Stage 5a** (first half of Stage 5 "Proof"), following Plan 6 (Stage 4 full autonomous mission, squash-merged at `6792da2`) and preceding [Plan 7b](2026-12-03-plan-7b-eval-suite-showcase.md) (statistical evidence suite, ablations, and showcase video).
> **Tech Stack:** C++20 (`dog_bird_sim` MuJoCo 3.11.0 + ONNX Runtime 1.22.0, `dog_bird_perception` `grid_map`), Python 3.12 (ROS 2 Jazzy `dog_bird_planner`, `dog_bird_bringup`), Python 3.11 `uv` (`training/` mjlab 1.6.0 / MuJoCo Warp, `parkour_mjlab` `.venv` PIE baseline).
> **Spec links:** [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md) · [01-intent-and-scene.md](../specs/2026-11-27-bird-guided-blind-jump/01-intent-and-scene.md) · [05-architecture.md](../specs/2026-11-27-bird-guided-blind-jump/05-architecture.md) · [09-world-and-knowledge.md](../specs/2026-11-27-bird-guided-blind-jump/09-world-and-knowledge.md) · [10-constraints-and-go2.md](../specs/2026-11-27-bird-guided-blind-jump/10-constraints-and-go2.md) · [13-sensors.md](../specs/2026-11-27-bird-guided-blind-jump/13-sensors.md)
> **Prior lessons:** [Plan 5 lessons](../lessons/2026-12-01-plan-5-rough-landings.md) · [Plan 6 lessons](../lessons/2026-12-03-plan-6-survey-planner-mission.md)

## Goal Description

Plan 7a freezes and hardens the core Dog & Bird stack on `main` **before** Plan 7b runs the large statistical evaluation suite and showcase recording:

1. **Task 1 — Hardware-Safety Telemetry & Strict-Visibility Gate:** Instrument C++ `PolicyRunner` (`eval_summary.json`) and Python `CpuJumpRunner` (`sim2sim.py`) to log peak per-foot landing GRF (`N` & `BW` multiples), peak joint torque/velocity utilisation (`%` of `config/robots/go2_edu.yaml`), and peak total mechanical power (`∑ |τ_i · ω_i|` vs Go2's `3000 W` ceiling). Gate-test `rough_v4` and `parkour_mjlab` PIE on **strict 0-hit visibility-checked occluded rough gaps** (`landing_lidar_hits == 0` & `landing_depth_hits == 0`) with `±8 cm` takeoff jitter. Trigger a targeted warm-start lip/jitter fine-tune (`rough_v5_hardened`, identical 596-float ONNX ABI, `< 2 cm` CPU–Warp parity verified) only if `rough_v4` falls below `90%`.
2. **Task 2 — Robotics-Grade Hardening (removing Plan 6 shortcuts):**
   - **Cliff-aware fusion outlier gate** in `elevation_fusion.cpp` so non-grid-aligned (`x_near != 4.000`) and rotated gaps never smear `0.0 m` plateau and `-1.6 m` pit cells together.
   - **Vertical z-datum alignment** in `dog_commander.py` (anchoring `/dog/jump_map` elevation to Dog's standing ground plane at freeze time) to cancel Bird's VIO z-drift (`±4 cm` over long missions).
   - **Remove the magic `0.35..0.48 -> 1.16` jump-span override** in `gap_analyzer.py`, replacing it with clean continuous geometry.
   - **Generalize survey yaw** in `route_planner.py` to point toward the route centroid, and guard `if rclpy.ok(): rclpy.shutdown()` across all Python ROS 2 nodes (zero `RCLError` on `SIGINT`).
3. **Task 3 — Strict-Visibility Randomized World Generator & Hardened Showcase Scene:** Build `eval_world_gen.py` generating randomized gaps (width, drop, roughness, approach angle, non-grid-aligned near edge, far-side occluder) and mechanically rejecting any world where `check_scene_visibility()` reports `landing_lidar_hits > 0` or `landing_depth_hits > 0`. Build `stage5_showcase_canyon.xml` so the **live showcase scene itself** passes literal `0` Dog L1 & `0` Dog D435i landing hits.
4. **Task 4 — Live `mode:=real` Verification on Hardened Showcase Scene, Full Test Suites & Pre-Merge Gate:** Run live `mode:=real` verification on `stage5_showcase_canyon.xml` (both Go2 EDU and Go2 X LiDAR-only, `gt_quarantine_guard` active, `0` `/ground_truth/*` subs), verify hardware-safety telemetry in `eval_summary.json`, run full ROS 2 + training test suites, complete fresh-eyes review, and update docs before squash-merging into `main`.

### Demo at the end of this plan

In strict **`mode:=real`** (`0` `/ground_truth/*` runtime subscribers, `gt_quarantine_guard` active, zero hardcoded terrain):
- Full autonomous mission (`MISSION_COMPLETE`, 0-N contact, target error `≤ 1.0 m`) on the **strict 0-hit visibility-checked** `stage5_showcase_canyon.xml` (`landing_lidar_hits == 0` AND `landing_depth_hits == 0`) for both **Go2 EDU** and **Go2 X LiDAR-only**, with complete Go2 hardware-safety telemetry (`peak_foot_grf_n`, `peak_foot_grf_bw`, `peak_torque_pct`, `peak_vel_pct`, `peak_power_w`) logged in `eval_summary.json`.
- A locked, reviewed `main` commit ready for [Plan 7b](2026-12-03-plan-7b-eval-suite-showcase.md) to evaluate without touching core stack code.

---

## Decisions in This Plan

**User decisions (locked from specs & prior sessions):**
- **Hardware-safety telemetry required (2026-12-01, `482974a`):** Report peak per-foot landing GRF (`N` and `× BW`, where `BW = 15.0 × 9.81 = 147.15 N`), peak joint torque/velocity utilisation (`%` vs `config/robots/go2_edu.yaml`: `[23.5, 23.5, 45.0] N·m` and `[30.1, 30.1, 15.70] rad/s`), and peak total mechanical power `∑ |τ_i · ω_i|` vs Go2's `3000 W` ceiling (`01-intent-and-scene.md`, `10-constraints-and-go2.md`).
- **Strict visibility rule (`09-world-and-knowledge.md`):** Every generated world and the live showcase scene must pass `check_scene_visibility()` with zero Dog sensor hits on the landing.

> [!IMPORTANT]
> **Agent-proposed defaults (please confirm or overrule before execution):**
> 1. **Strict 0-hit visibility on `stage5_showcase_canyon.xml`:** Use `drop = 0.40 m` (or `0.25 m` with a `+0.10–0.14 m` far-side occluder lip, gate-tested in Task 1) so the **live showcase scene itself** passes `check_scene_visibility()` with `landing_lidar_hits == 0` and `landing_depth_hits == 0`. If `rough_v4` clips the occluder lip (`< 90%` over 20 trials), Task 1 runs a brief warm-start fine-tune (`rough_v5_hardened`, ~20–30 min on RTX 3080, identical 596-float ONNX ABI, `< 2 cm` CPU–Warp parity verified) rather than relaxing the visibility rule.
> 2. **Cliff-aware fusion gate (`cliff_jump_threshold_m = 0.25`):** In `ElevationFusionGrid::update_cell`, when a new measurement differs from an existing cell by `> 0.25 m`, keep the higher surface when `z_new > elev_ref + 0.25` (or ignore pit returns hitting an established plateau cell) so vertical cliff faces never average `0.0 m` and `-1.6 m` into `-0.5 m` regardless of grid alignment.
> 3. **Z-datum alignment at map freeze:** Before publishing `/dog/jump_map`, `dog_commander` measures the median elevation directly under Dog's stance (`[-0.25, +0.20] × [-0.25, +0.25] m` around take-off) and shifts the frozen map's `elevation` layer so the take-off plateau sits at `z = 0.0` (matching Dog's standing datum and cancelling Bird's VIO z-drift).

---

## Global Constraints & Review Focus

### Global Constraints (from `AGENTS.md`)
- **Stop points for the user (never loosen tolerances):**
  - Model joint ranges wider than `config/robots/go2_edu.yaml`.
  - MuJoCo Warp vs CPU MuJoCo disagreeing by **> 2 cm** (checked if Task 1 trains `rough_v5_hardened`).
- **No ground truth at run time:** Live verification runs strictly in `mode:=real` with `gt_quarantine_guard` (`abort_on_violation:=True`, `0` `/ground_truth/*` runtime subscribers).
- **Strict 0-N contact & strict 0-hit visibility rule:** Every generated world and `stage5_showcase_canyon.xml` must pass `check_scene_visibility()` (`landing_lidar_hits == 0`, `landing_depth_hits == 0`, `near_edge_lidar_hits >= 20`, `bird_landing_hits >= 50`).
- **GPU rule:** Never run GPU training and live ROS/MuJoCo EGL rendering simultaneously.
- **Data hygiene:** Any fine-tuned checkpoints/logs live under `$DOGBIRD_DATA` (never in git).

### Review Focus (concrete failure modes pinned by tests)
1. **Hardware-safety telemetry math errors:** Wrong sign/summation on per-foot GRF or mechanical power `∑ |τ_i · ω_i|` would misreport Go2 safety margins. **Pinned by:** `test_sim2sim.py::test_hardware_safety_telemetry_grf_and_power`.
2. **Cliff-edge smearing on non-grid-aligned gaps:** Without a cliff-aware gate, shifting `x_near` by `+2.3 cm` smears `0.0 m` and `-1.6 m` into `-0.5 m`. **Pinned by:** `test_elevation_fusion.cpp::CliffAwareGatePreventsPitSmearingPlateau`.
3. **Bird VIO z-drift biasing the frozen jump map:** A `-4 cm` vertical drift shifts `hgrid` inputs into `rough_v4`. **Pinned by:** `test_planner_unit.py::test_z_datum_alignment_cancels_bird_z_drift`.
4. **Visibility rule leak in randomized worlds or showcase scene:** Any generated world where Dog sees the landing invalidates the blind-jump claim. **Pinned by:** `test_visibility_rule.py::test_stage5_showcase_scene_passes_strict_zero_hit_visibility` and `test_visibility_rule.py::test_eval_world_gen_rejects_unoccluded_worlds`.

---

## Architecture Overview

```mermaid
flowchart LR
  subgraph T1["Task 1: Safety Telemetry & Gate"]
    TEL["PolicyRunner (C++) + sim2sim.py<br/>GRF (N/BW), torque %, vel %, power (W)"]
    GATE["Strict 0-hit Gate<br/>rough_v4 vs PIE (±8 cm jitter)<br/>-> rough_v5_hardened only if <90%"]
    TEL --> GATE
  end

  subgraph T2["Task 2: Robotics Hardening"]
    FUSE["elevation_fusion.cpp<br/>Cliff-aware gate (0.25 m)"]
    ZDAT["dog_commander.py<br/>Z-datum align + clean shutdown"]
    GA["gap_analyzer.py + route_planner.py<br/>Continuous span + centroid survey yaw"]
  end

  subgraph T3["Task 3: Strict-Visibility Worlds"]
    WGEN["eval_world_gen.py<br/>Randomized width/drop/rough/yaw/lip"]
    VIS["check_scene_visibility()<br/>REJECT if Dog L1 or D435i hits > 0"]
    SHOW["stage5_showcase_canyon.xml<br/>Strict 0-hit live showcase scene"]
    WGEN --> VIS
    SHOW --> VIS
  end

  subgraph T4["Task 4: Live Gate & Lock"]
    E2E["Live mode:=real EDU + Go2 X<br/>0 GT subs, 0-N contact, safety telemetry"]
  end

  T1 --> T4
  T2 --> T4
  T3 --> T4
```

---

## Tasks

### Task 1: Hardware-Safety Telemetry & Existing-Policy Gate on Strict-Occluded Gaps

**Goal:** Instrument `PolicyRunner` (C++) and `CpuJumpRunner` (Python) with Go2 hardware-safety telemetry (per-foot GRF, torque %, velocity %, total mechanical power), then gate-test `rough_v4` and `parkour_mjlab` PIE on **strict 0-hit occluded rough gaps** and `±8 cm` takeoff jitter.

- **Files:**
  - Modify: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/policy_runner.hpp`
  - Modify: `ros2_ws/src/dog_bird_sim/src/policy_runner.cpp`
  - Modify: `ros2_ws/src/dog_bird_sim/src/mujoco_sim_node.cpp` (write telemetry fields into `eval_summary.json`)
  - Modify: `training/dogbird_training/sim2sim.py` (add `SafetyTelemetry` dataclass & per-step tracking)
  - Create: `docs/experiments/2026-12-03-plan-7-strict-visibility-gate.md`
  - Test: `training/tests/test_sim2sim.py` (add `test_hardware_safety_telemetry_grf_and_power`)
- **Interfaces:**
  - Consumes: `RobotConfig` limits (`config/robots/go2_edu.yaml`), `mj_contactForce` on Go2 foot geoms, joint actuator torques `data->ctrl` / `data->actuator_force` and joint velocities `data->qvel`
  - Produces: `SafetyTelemetry(peak_foot_grf_n, peak_foot_grf_bw, peak_torque_pct, peak_vel_pct, peak_power_w)` in `sim2sim.py` and matching JSON keys in `mujoco_sim_node`'s `eval_summary.json`
- **Steps:**
  - [ ] Write failing test `test_hardware_safety_telemetry_grf_and_power` in `training/tests/test_sim2sim.py` asserting that a standing Go2 records `~1.0 BW` total foot GRF (`~0.25 BW` per foot) and finite non-negative torque/vel/power telemetry, and a drop landing records `peak_foot_grf_bw > 1.0` and `peak_power_w > 0`.
  - [ ] Implement per-substep GRF (`mj_contactForce` on foot geoms), joint torque/velocity utilisation (`%` of `RobotConfig` limits), and mechanical power (`∑ |τ_i · ω_i|`) in both `PolicyRunner` (C++) and `CpuJumpRunner` (Python).
  - [ ] Run Task 1 gate: test `rough_v4` (20 trials) and PIE (20 trials) on strict 0-hit occluded rough gaps (`drop = 0.25 / 0.40 m`, `gap = 0.45 m`, `rough = 0.02 m`, `occluder_lip_z_top` achieving literal `0` Dog L1 & D435i hits) with `±8 cm` takeoff jitter; record results in `docs/experiments/2026-12-03-plan-7-strict-visibility-gate.md`.
  - [ ] *If `rough_v4` scores `< 90%` on strict-occluded lip or `±8 cm` takeoff jitter:* warm-start a targeted fine-tune (`rough_v5_hardened`, identical 596-float ONNX ABI, adding `+0.08–0.14 m` occluder lips and wider `±8 cm` takeoff jitter) on RTX 3080, export ONNX, and verify `< 2 cm` CPU–Warp parity (`test_rough_landing_live_jump_cpu_matches_warp`).
- **Verification:**
  ```bash
  cd training && uv run python -m pytest tests/test_sim2sim.py -v
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --packages-select dog_bird_sim && colcon test --packages-select dog_bird_sim && colcon test-result --verbose
  ```
- **Commit:** `feat(eval): add Go2 hardware-safety telemetry (GRF, torque, vel, power) and strict-visibility gate`

---

### Task 2: Robotics-Grade Hardening (Cliff-Aware Fusion, Z-Datum Alignment, Zero Magic Overrides & Clean Shutdown)

**Goal:** Eliminate the 4 simulation shortcuts identified in our post-Plan 6 audit so the stack generalizes cleanly to arbitrary non-grid-aligned, rotated, long-duration missions.

- **Files:**
  - Modify: `ros2_ws/src/dog_bird_perception/include/dog_bird_perception/elevation_fusion.hpp`
  - Modify: `ros2_ws/src/dog_bird_perception/src/elevation_fusion.cpp`
  - Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/dog_commander.py`
  - Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/gap_analyzer.py`
  - Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/route_planner.py`
  - Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/bird_flight.py`, `mission_manager.py`, `ros2_ws/src/dog_bird_bringup/dog_bird_bringup/gt_quarantine_guard.py`, `frozen_map_recorder.py` (guard `if rclpy.ok(): rclpy.shutdown()`)
  - Test: `ros2_ws/src/dog_bird_perception/test/test_elevation_fusion.cpp`, `ros2_ws/src/dog_bird_planner/test/test_planner_unit.py`, `test_gap_analyzer.py`
- **Interfaces:**
  - Consumes: `grid_map_msgs/GridMap` on `/fused_map`, `FusionConfig`
  - Produces: `FusionConfig::cliff_jump_threshold_m` (default `0.25 m`) in `elevation_fusion.hpp`; `align_map_z_datum(grid_map: GridMap, takeoff_xy: tuple[float, float]) -> GridMap` in `dog_commander.py`
- **Steps:**
  - [ ] Write failing GTest `CliffAwareGatePreventsPitSmearingPlateau` in `test_elevation_fusion.cpp` (fusing `z = 0.0` plateau and `z = -1.6` pit into the same cell keeps `z ≈ 0.0`, never `-0.8`).
  - [ ] Write failing pytest `test_z_datum_alignment_cancels_bird_z_drift` in `test_planner_unit.py` (grid shifted by `-0.045 m` aligns to `0.000 m` at takeoff while preserving relative `-0.25 m` drop on landing).
  - [ ] Implement cliff-aware gate in `ElevationFusionGrid::update_cell`, `align_map_z_datum` in `dog_commander.py` (called right before publishing `/dog/jump_map`), remove the `0.35..0.48 -> 1.16` override in `gap_analyzer.py`, orient `compute_survey_waypoints` yaw toward the route centroid in `route_planner.py`, and guard `rclpy.shutdown()` with `if rclpy.ok():` across all Python nodes.
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build && colcon test && colcon test-result --verbose
  ```
- **Commit:** `fix(hardening): cliff-aware fusion gate, z-datum alignment, remove span override, clean shutdown`

---

### Task 3: Strict-Visibility Randomized World Generator & Hardened Showcase Scene

**Goal:** Build the randomized Stage 5 world generator with automatic strict-visibility rejection and generate the live showcase scene (`stage5_showcase_canyon.xml`) passing literal `0` Dog L1 and `0` Dog D435i landing hits.

- **Files:**
  - Create: `ros2_ws/src/dog_bird_sim/scripts/eval_world_gen.py`
  - Create: `ros2_ws/src/dog_bird_sim/scenes/stage5_showcase_canyon.xml`
  - Modify: `ros2_ws/src/dog_bird_sim/scripts/build_stage4_mission_scene.py` (enforce visibility assertions when `--require-blind-landing` is passed)
  - Test: `ros2_ws/src/dog_bird_sim/test/test_visibility_rule.py` (add `test_stage5_showcase_scene_passes_strict_zero_hit_visibility` & `test_eval_world_gen_rejects_unoccluded_worlds`)
- **Interfaces:**
  - Consumes: `check_scene_visibility()` from `build_stage2_scene.py`, `config/robots/go2_edu.yaml`
  - Produces: `generate_eval_world(out_path, *, gap_width, drop, roughness, approach_yaw_deg, x_near_jitter, occluder_lip_z_top, seed) -> tuple[Path, VisibilityReport]` (raises `VisibilityViolationError` if `landing_lidar_hits > 0` or `landing_depth_hits > 0`)
- **Steps:**
  - [ ] Write failing tests in `test_visibility_rule.py` pinning strict `0` Dog L1 & `0` Dog D435i landing hits on `stage5_showcase_canyon.xml` and asserting `eval_world_gen.py` rejects unoccluded worlds.
  - [ ] Implement `eval_world_gen.py` and generate `stage5_showcase_canyon.xml` (verified `landing_lidar_hits == 0`, `landing_depth_hits == 0`, `near_edge_lidar_hits >= 20`, `bird_landing_hits >= 50`, and `12/12` Go2 joint ranges inside `config/robots/go2_edu.yaml`).
- **Verification:**
  ```bash
  cd training && uv run python -m pytest ../ros2_ws/src/dog_bird_sim/test/test_visibility_rule.py -v
  ```
- **Commit:** `feat(sim): add strict-visibility randomized eval_world_gen and stage5_showcase_canyon.xml`

---

### Task 4: Live `mode:=real` Verification on Hardened Showcase Scene, Full Test Suites & Pre-Merge Gate

**Goal:** Prove the hardened stack works end-to-end in `mode:=real` on the strict 0-hit `stage5_showcase_canyon.xml` for both Go2 EDU and Go2 X LiDAR-only, verify safety telemetry, run full regression suites, complete fresh-eyes review, and lock Plan 7a onto `main` before Plan 7b begins.

- **Files:**
  - Create: `docs/lessons/2026-12-03-plan-7a-hardening-telemetry-gate.md`
  - Modify: `AGENTS.md`, `training/README.md`, `docs/plans/2026-12-03-plan-7a-hardening-telemetry-gate.md`
- **Interfaces:**
  - Consumes: `stage4_mission.launch.py` launched with `scene:=stage5_showcase_canyon.xml`, `mode:=real`, `enable_dog_depth:=true|false`
  - Produces: Verified `eval_summary.json` (with `SafetyTelemetry` fields) on both Go2 EDU and Go2 X LiDAR-only
- **Steps:**
  - [ ] Run live `mode:=real` mission on `stage5_showcase_canyon.xml` for **Go2 EDU** (`enable_dog_depth:=true`) and **Go2 X LiDAR-only** (`enable_dog_depth:=false`) with `gt_quarantine_guard` active (`0` `/ground_truth/*` subs); confirm `MISSION_COMPLETE`, 0-N contact, target err `≤ 1.0 m`, and finite Go2 GRF / torque / velocity / power telemetry in `eval_summary.json`.
  - [ ] Run full regression suites (`colcon test` across all 5 ROS 2 packages + `uv run python -m pytest -v -m "not gpu"` in `training/`).
  - [ ] Run fresh-eyes subagent review on `git diff main..HEAD` and resolve all critical/important findings.
  - [ ] Complete pre-merge doc gate (`AGENTS.md`, `training/README.md`, `docs/lessons/2026-12-03-plan-7a-hardening-telemetry-gate.md`, status banner) and wait for explicit manual approval before squash-merging into `main`.
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build && colcon test && colcon test-result --verbose
  cd training && uv run python -m pytest -v -m "not gpu"
  ```
- **Commit:** `docs(stage5a): add Plan 7a lessons and pre-merge doc sync`
