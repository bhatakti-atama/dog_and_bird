# Plan 8: Stage 6 — Step-Up Ledge Finale, All-Rough Terrain & Richer Visual Environments

> **Status:** Complete (merged into `main` from `plan-8/step-up-rough-canyon`). Note: Task 2 pivoted from single unified MLP to user-approved **dual-skill ONNX dispatch** (`rough_v4` untouched for drop-downs + dedicated `stepup_v2` for upward ledges, identical 596-float ABI) after both unified-MLP runs failed the zero drop-down regression gate.

**Goal:** Deliver the first post-Milestone 1 stage: train a **unified standing-jump policy** (warm-started from `rough_v4`, exact 596-float ONNX ABI, zero drop-down regression) that adds **blind standing step-up jumps** (`+0.15–0.30 m` upward ledges) alongside rough drop-down gaps; upgrade the entire mission course to **rough terrain everywhere** (no plain flat boxes) with **richer canyon textures, lighting, and non-colliding rock visuals** shared across training and 8-camera HD rendering; and prove the full multi-jump mission (survey → refuse Gap A → detour over rough plateau → blind drop-down jump over Gap B → blind step-up jump onto the elevated GPS target ledge) in live ROS 2 Jazzy `mode:=real` on both Go2 EDU and Go2 X LiDAR-only.

**Architecture:**
- **Training (`training/`, Python 3.11 `uv` / mjlab 1.6.0 / MuJoCo Warp 3.11.0):** Extend `terrains.py` with `StepUpLedgeTerrainCfg` and rough take-off platforms on `GapDropTerrainCfg` (keeping 20 cm box cells + `1e-6 m` seam overlap + `rubble_patch_size = (1.8, 1.8)` so 2048 envs fit comfortably on the local RTX 3080). Register `DogBird-GO2-StandJump-Unified`, warm-start from `rough_v4` with preserved `obs_normalizer`, verify `< 2 cm` CPU–Warp parity on both drop-down and step-up jumps, and measure the extended 3D jump envelope (including negative `drop_m` for step-ups) into `config/jump_envelope.yaml`.
- **Planner & Mission (`ros2_ws/src/dog_bird_planner/`):** Extend `JumpEnvelope`, `route_planner.py`, `gap_analyzer.py`, `mission_manager.py`, and `dog_commander.py` to detect, scout, measure, accept/refuse, and sequence **both** downward gaps (`drop_m > 0`) and upward step-up ledges (`drop_m < 0`) with zero hardcoded terrain and zero C++ `PolicyRunner` ABI changes.
- **Visuals & All-Rough World (`ros2_ws/src/dog_bird_sim/`, `training/scripts/render_showcase_reels.py`):** Generate deterministic rock/sandstone/basalt textures and upgraded canyon lighting/skybox, build `stage6_rough_stepup_canyon.xml` where every walkable plateau, detour, gap landing, and finale ledge is rough, verify automatic 0-hit landing visibility on both Gap B and Finale Ledge C, and render synchronized 8-camera `1280×720 @ 30 fps` showcase reels.

**Tech Stack:** MuJoCo 3.11.0, MuJoCo Warp / mjlab 1.6.0, PyTorch + RSL-RL 5.4.2, ONNX Runtime 1.22.0, ROS 2 Jazzy (`dog_bird_sim`, `dog_bird_perception`, `dog_bird_planner`, `dog_bird_bringup`), PIL / `imageio_ffmpeg`.

**Spec links:**
- [02-goals.md](../specs/2026-11-27-bird-guided-blind-jump/02-goals.md) — Stretch goal: Vertical (step-up) jump finale (`~0.2–0.3 m` from standing)
- [06-dog-control.md](../specs/2026-11-27-bird-guided-blind-jump/06-dog-control.md) — Frozen fused height map, calibrated training-map synthesis, measured jump envelope
- [09-world-and-knowledge.md](../specs/2026-11-27-bird-guided-blind-jump/09-world-and-knowledge.md) — Visibility rule, two map layers, zero hardcoded terrain
- [10-constraints-and-go2.md](../specs/2026-11-27-bird-guided-blind-jump/10-constraints-and-go2.md) — Real Go2 EDU actuator limits (`23.5 / 23.5 / 45 N·m`, `3000 W` ceiling), standing step-up target (`0.2–0.3 m`)
- [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md) — Test existing models first, demoable at every stage
- [Plan 5 lessons](../lessons/2026-12-01-plan-5-rough-landings.md) & [Plan 7a/7b lessons](../lessons/2026-12-03-plan-7b-eval-suite-showcase.md) — `rubble_patch_size`, `_sanitize_kept_normalizer`, anti-dilation cliff gate, Bird-only z-datum alignment, hardware-safety telemetry

**Plan series position:** Stage 6 / Plan 8 (first post-Milestone 1 stage, following Plan 7b's completed Milestone 1 proof). Running locomotion and dynamic run-up jumps (`0.8–1.0 m` gaps) remain deferred to Plan 9+. Bird personality motion is explicitly excluded.

**Demo at the end of this plan:** Live ROS 2 Jazzy `mode:=real` mission (0 `/ground_truth/*` subscribers, `gt_quarantine_guard` alive) in a richly textured, all-rough canyon (`stage6_rough_stepup_canyon.xml`): Bird surveys → ranks `route_A` #1 → scouts & refuses Gap A (`0.80 m`) → detours Dog across rough plateau onto `route_B` → scouts & accepts Gap B (`0.45 m`, `0.25 m` drop, `0.02 m` rough) → Dog executes a blind 0-N drop-down jump → walks across rough lower plateau → Bird scouts & accepts Finale Ledge C (`+0.20–0.25 m` step-up, `0.02 m` rough) → Dog executes a blind 0-N **standing step-up jump** onto the elevated GPS target terrace (`MISSION_COMPLETE`, `< 3000 W`), verified on both Go2 EDU and Go2 X LiDAR-only, plus 8-camera HD showcase reels and a `< 1 MB` preview GIF.

---

## Decisions in this plan

### Locked user decisions
1. **Scope:** Standing step-up ledge finale (`+0.15–0.30 m`) + **all-rough terrain everywhere** (plateaus, take-off approaches, detours, gap landings, finale ledge — no plain flat boxes) + **richer visual environments** shared across training and 8-camera HD reels. **No Bird personality motion.**
2. **Unified jump policy:** Warm-start a single unified policy (`unified_v1` / `rough_v5`) from `rough_v4` using the exact **596-float ONNX ABI** (no second jump policy slot in C++ `PolicyRunner`), gated on **zero drop-down regression** vs `rough_v4`.
3. **Compute target:** Local **RTX 3080 (10 GB)** using the proven `2048–4096` env Warp setup and `train_resumable.py`.

### Agent-proposed defaults (overrule any before execution)
1. **Roughness amplitudes:** Walkable plateaus, detours, and take-off aprons use `±0.015 m` (`3 cm` peak-to-peak) 20 cm box roughness (comfortably inside `walk_rough_v2`'s verified `4–8 cm` rubble traversal capability, so EKF and stance remain crisp while every surface is genuinely rough); gap landings and the finale step-up ledge use `±0.02 m` (`4 cm` peak-to-peak) in the showcase mission and `0.00–0.04 m` in training/sweeps.
2. **Envelope sign convention:** Represent step-ups in `config/jump_envelope.yaml` and `JumpEnvelope` as **negative `drop_m`** (`drop_m = -rise_m`, e.g., `-0.15, -0.20, -0.25, -0.30` at `gap_width ∈ {0.00, 0.10}`), with `JumpEnvelope` keeping drop-down (`drop_m >= 0.02`) and step-up (`drop_m <= -0.10`) lookups separate so interpolation never bleeds across `drop_m = 0`. Backward-compatible with all existing positive-drop YAML files and tests.
3. **Richer visuals without hurting physics/RTF:** Deterministic seamless procedural rock/sandstone/basalt textures (`256×256` / `512×512` PNGs in `ros2_ws/src/dog_bird_sim/assets/textures/`), warm directional + fill lighting, atmospheric canyon skybox, and **non-colliding** decorative canyon rim cliffs/boulders (`contype="0" conaffinity="0" group="2"`). Zero impact on contact count (`nconmax`), Warp parity, or visibility ray-casts, while keeping live 15 Hz EGL cameras at `≥ 0.95×` RTF.
4. **Step-up visibility check:** Extend `check_scene_visibility()` to assert `0` Dog L1 LiDAR and `0` D435i hits on the **upper ledge top surface** (`x >= x_ledge + 0.06`, `z >= z_ledge - 0.03`) from the step-up take-off pose — the vertical riser face naturally occludes the top of a `+0.20–0.25 m` ledge from Go2's low-mounted sensors.
5. **Drop-down regression gate:** The unified policy must stay within **≤ 5 percentage points** of `rough_v4` across `rough_v4`'s passing `≥ 90%` drop-down cells AND achieve **≥ 90%** strict 0-N on standing step-ups of at least `+0.20 m` (with `0.02 m` rough landing and calibrated map noise). If `+0.25 m` or `+0.30 m` falls below 90%, ship and report the exact measured step-up envelope honestly per `10-constraints-and-go2.md`.

---

## Global Constraints

- **Stop points (escalate to user immediately; never loosen limits):**
  - Model joint ranges or torques exceeding `config/robots/go2_edu.yaml` (`23.5 / 23.5 / 45 N·m`, URDF ranges).
  - Warp vs CPU MuJoCo trajectory discrepancy `> 2.0 cm` on either drop-down or step-up live jumps.
- **Ground-truth quarantine:** Zero `/ground_truth/*` subscriptions in `mode:=real`; `gt_quarantine_guard` must stay alive and pass in every live test and recording.
- **Zero hardcoded terrain:** Gap and step-up ledge coordinates, heights, take-off poses, and landing targets must be measured exclusively from `/bird/coarse_map` and `/fused_map`. Only the GPS target coordinate and candidate route waypoints live in `config/missions/stage6_rough_stepup.yaml`.
- **Go2 X compatibility:** Every live stage verification must pass both with D435i (`enable_dog_depth:=true`) and LiDAR-only (`enable_dog_depth:=false`).
- **Environment separation:** `training/` uses its Python 3.11 `uv` venv; `parkour_mjlab` uses `training/third_party/parkour_mjlab/.venv` (`MUJOCO_GL=egl`); ROS 2 Jazzy uses native `/opt/ros/jazzy` + `colcon`. Never run training and live ROS 2 sim simultaneously on the 10 GB RTX 3080.
- **Data & media:** Checkpoints, logs, raw traces, and full MP4 reels go under `$DOGBIRD_DATA` (`~/dogbird_data`); git-tracked preview GIFs in `docs/media/` must be `< 1,000,000` bytes with a `README.md` verification record.
- **Git workflow:** Work on feature branch `plan-8/step-up-rough-canyon` and **squash-merge** into `main` only after the pre-merge documentation gate passes.

---

## Review Focus

1. **Drop-down envelope regression:** Fine-tuning `rough_v4` on step-ups could forget wide drop-down jumps (`0.40–0.50 m` gaps).
   - *Pinned by:* `training/tests/test_unified_jump_parity.py::test_unified_cpu_obs_and_trajectory_match_warp` and the Task 2 CPU MuJoCo 3D envelope regression comparison against `rough_v4`.
2. **Step-up reward hacking / knee-clipping on the riser face:** Under strict 0-N contact (`is_failure_contact_geom`), front thighs/knees (`thigh`, `calf1`) scraping the vertical riser face must terminate/fail identically in Warp, CPU `sim2sim.py`, and C++ `PolicyRunner`.
   - *Pinned by:* `training/tests/test_physics_parity.py::test_step_up_and_rough_takeoff_parity` and `training/tests/test_jump_rules.py`.
3. **Coarse-map ledge misclassified as an impassable wall or missed entirely:** `rank_routes()` previously penalized any cell `> z_start + 0.35 m` as a wall, and `detect_gap_ahead()` only checked downward drops (`z < z_near - 0.14`).
   - *Pinned by:* `ros2_ws/src/dog_bird_planner/test/test_step_up_planner.py::test_coarse_detects_step_up_ledge_without_wall_penalty` and `test_fine_map_measures_and_decides_step_up`.
4. **Rough takeoff destabilizing `dog_leg_odom`, EKF, or `moved_before_go`:** Putting `±0.015 m` roughness under the take-off apron could cause standing creep or z-offset bias on Go2 X LiDAR-only.
   - *Pinned by:* `training/tests/test_unified_jump_parity.py::test_rough_takeoff_zero_creep_before_go` and Task 5 live `mode:=real` Go2 X E2E test.
5. **Visibility rule violated on the step-up ledge:** If the ledge is too low or the take-off standoff is too far back, Go2's D435i or L1 LiDAR might graze the upper landing surface.
   - *Pinned by:* `training/tests/test_visibility_rule.py::test_stage6_rough_stepup_canyon_visibility`.

---

## Tasks

### Task 1: Baseline Gate — Test Existing Policies (`rough_v4`, `walk_rough_v2`, PIE) on Step-Up Ledges & All-Rough Terrain

Per `14-delivery-stages.md`, test our existing policies and `parkour_mjlab` PIE against written pass criteria **before** training a single iteration.

**Files:**
- Modify: `training/dogbird_training/terrains.py`
- Modify: `training/dogbird_training/scene_export.py`
- Modify: `training/dogbird_training/sim2sim.py`
- Create: `training/eval/plan8_stepup_baseline_gate.py`
- Create: `docs/experiments/2026-12-04-plan-8-step-up-baseline-gate.md`
- Test: `training/tests/test_terrains.py`, `training/tests/test_physics_parity.py`

**Interfaces:**
- `terrains.py`:
  - Add `takeoff_roughness_range: tuple[float, float] = (0.0, 0.0)` and `takeoff_rubble_patch_size: tuple[float, float] | None = None` to `GapDropTerrainCfg` (default `(0.0, 0.0)` preserves all existing tests).
  - Add `StepUpLedgeTerrainCfg(SubTerrainCfg)` with `rise_range: tuple[float, float] = (0.15, 0.30)`, `gap_width_range: tuple[float, float] = (0.0, 0.15)`, `roughness_range: tuple[float, float] = (0.0, 0.04)`, `takeoff_roughness_range: tuple[float, float] = (0.0, 0.02)`, `foothold_cell: float = 0.20`, `rubble_patch_size: tuple[float, float] | None = (1.8, 1.8)`, returning `flat_patches["far_edge"] = (x_land, size_y / 2, +rise)`.
- `sim2sim.py`:
  - Support negative `drop` (`drop < 0` → `rise = -drop`, using `StepUpLedgeTerrainCfg` when `drop < 0`) and `takeoff_roughness: float = 0.0` in `build_eval_scene()` / `run_trial()`.

**Steps:**
- [ ] **1.1 Failing tests first:**
  - In `training/tests/test_terrains.py`, add `test_step_up_ledge_geometry_and_seam_overlap` (verifies `z_land == +rise`, no holes, `1e-6 m` seam overlap, `flat_patches["far_edge"]`) and `test_gap_drop_rough_takeoff_patch`.
  - In `training/tests/test_physics_parity.py`, add `test_step_up_and_rough_takeoff_parity` (`@pytest.mark.gpu`, 1000-step drop onto rough takeoff + step-up ledge, `< 2.0 cm` CPU–Warp agreement).
  - Run `cd training && uv run pytest tests/test_terrains.py -v` and confirm the new tests fail.
- [ ] **1.2 Implement terrain & `sim2sim.py` support:**
  - Implement `StepUpLedgeTerrainCfg` and rough take-off patch support in `terrains.py`, plus `scene_export.py` and `sim2sim.py` negative-`drop` handling.
  - Run `cd training && uv run pytest tests/test_terrains.py tests/test_physics_parity.py -v` and confirm PASS (`< 2 cm` parity).
- [ ] **1.3 Run the baseline gate (`plan8_stepup_baseline_gate.py`):**
  - Evaluate `rough_v4` (CPU MuJoCo ONNX + calibrated map synthesis, strict 0-N, 20 trials/cell) on `rise ∈ {0.15, 0.20, 0.25, 0.30} m` × `rough ∈ {0.00, 0.02} m` × `takeoff_rough = 0.015 m` (at `gap_width = 0.0 m`).
  - Export matching step-up MJCFs and run `parkour_mjlab` PIE (`MUJOCO_GL=egl third_party/parkour_mjlab/.venv/bin/python`) on the same cells with `is_failure_contact_geom`.
  - Spot-check `walk_rough_v2` on a `0.015–0.025 m` all-rough plateau waypoint gate (10 trials, `≤ 0.10 m` pos err, `< 0.05 m/s` 2 s hold).
  - **Pass criteria:** Existing jump policy clears `≥ 90%` strict 0-N at `rise = 0.20–0.25 m, rough = 0.02 m` (if PASS, skip Task 2 training and proceed straight to envelope update + Task 3; if FAIL, proceed to Task 2). Existing walker clears `≥ 9/10` on all-rough plateaus (if FAIL, add walker fine-tune to Task 2).
- [ ] **1.4 Record gate report & commit:**
  - Save measured tables and safety telemetry (GRF `BW`, peak power `W`) to `docs/experiments/2026-12-04-plan-8-step-up-baseline-gate.md`.
  - Commit: `feat(training): add step-up & rough-takeoff terrains and Plan 8 baseline gate`.

---

### Task 2: Unified Jump Policy Training (`DogBird-GO2-StandJump-Unified`), CPU–Warp Parity & Extended 3D Envelope

Train a single unified standing-jump policy warm-started from `rough_v4` that keeps the exact 596-float ONNX ABI, masters standing step-ups (`+0.15–0.30 m`) and rough take-offs (`±0.015–0.02 m`), and maintains `rough_v4`'s drop-down envelope without regression.

**Files:**
- Modify: `training/dogbird_training/tasks/stand_jump.py`
- Modify: `training/dogbird_training/tasks/jump_mdp.py`
- Modify: `training/dogbird_training/map_synthesis.py`
- Create: `training/eval/sweep_unified_envelope.py`
- Modify: `config/jump_envelope.yaml`
- Create: `training/tests/test_unified_jump_parity.py`

**Interfaces:**
- `stand_jump.py`:
  - `UNIFIED_TASK_ID = "DogBird-GO2-StandJump-Unified"` (curriculum-free uniform sub-terrain grid mixing drop-down rough gaps + standing step-up ledges, both with rough take-offs; `num_envs = 2048`, `njmax = 300`, `nconmax = 24`, `ccd_iterations = 50`).
  - `UNIFIED_SOFT_TASK_ID = "DogBird-GO2-StandJump-Unified-Soft"` (optional warm-up stage if strict 0-N cold-start stalls on step-ups, following Plan 2's `gap_v3 → gap_v4` pattern).
- `jump_mdp.py`:
  - Verify `JumpCommand` target placement, `min_flight_rise` (must clear `max(0.05, target_rise + 0.05)` for step-ups so the Dog cannot step/drag onto a low lip without jumping), `air_progress`, `best_progress`, and `in_pit` termination (`z < min(start_z, target_z) - 0.55`) work identically for both `target_z < start_z` and `target_z > start_z`.
- `map_synthesis.py`:
  - Verify calibrated height-grid synthesis (`19 × 15` = 285 heights + 285 variances + 26 proprio/target = **596 floats**) handles `z_land > z_takeoff` (step-up occlusion: Dog sees near edge and vertical riser face, Bird sees upper ledge top) with zero NaN/clipping distortion.

**Steps:**
- [ ] **2.1 Failing tests first:**
  - Create `training/tests/test_unified_jump_parity.py` with:
    - `test_unified_obs_abi_is_596_floats` (non-GPU: checks `DogBird-GO2-StandJump-Unified` obs dim == 596 and matches `PolicyRunner` layout).
    - `test_map_synthesis_step_up_occlusion` (non-GPU: verifies upper ledge cells get Bird-level noise/uncertainty while near apron gets Dog-level noise).
    - `test_rough_takeoff_zero_creep_before_go` (checks pre-go stance stability on `±0.015 m` rough takeoff).
    - `test_unified_cpu_obs_and_trajectory_match_warp` (`@pytest.mark.gpu`: `< 2.0 cm` CPU vs Warp agreement on both a `0.45 m / 0.25 m drop / 0.02 m rough` jump and a `+0.20 m step-up / 0.02 m rough` jump).
- [ ] **2.2 Implement unified task, MDP generalization & GPU VRAM benchmark:**
  - Update `jump_mdp.py`, `map_synthesis.py`, and `stand_jump.py`.
  - Run a 50-iteration VRAM smoke check on the RTX 3080 (`num_envs = 2048`), recording peak VRAM (`< 8.5 GB` target) and steps/s in `training/README.md`.
- [ ] **2.3 Train unified policy (`unified_v1` … `unified_vN`) via `train_resumable.py`:**
  - Warm-start from `rough_v4` using `warm_start.py` (`_sanitize_kept_normalizer`, preserving `obs_normalizer`, clamping `std_param >= 0.25`).
  - If strict 0-N stalls on step-up riser clearance, run a short `-Soft` stage (`1500–2000` iters) followed by strict 0-N (`2000–3000` iters), logging every iteration/reward adjustment in `training/README.md`.
  - Export winning checkpoint to ONNX under `$DOGBIRD_DATA/logs/rsl_rl/go2_stand_jump_unified/.../policy.onnx`.
  - (Conditional: if Task 1 `walk_rough_v2` all-rough waypoint gate fell below `9/10`, fine-tune `walk_rough_v3` for 1000 iters and re-verify `10/10`.)
- [ ] **2.4 Verify CPU–Warp parity & run full 3D CPU MuJoCo envelope sweep:**
  - Run `cd training && uv run pytest tests/test_unified_jump_parity.py -v` — **STOP POINT** if CPU–Warp exceeds `2.0 cm`.
  - Run `sweep_unified_envelope.py` (50 trials/cell, CPU MuJoCo ONNX, calibrated map noise, `takeoff_rough = 0.015 m`, strict 0-N):
    - Drop-down grid: `gap ∈ {0.10..0.60}` × `drop ∈ {0.05, 0.15, 0.25, 0.40}` × `rough ∈ {0.00, 0.02, 0.04}`.
    - Step-up grid: `gap ∈ {0.00, 0.10}` × `drop ∈ {-0.15, -0.20, -0.25, -0.30}` × `rough ∈ {0.00, 0.02, 0.04}`.
  - Confirm **zero drop-down regression** (within `≤ 5 pp` of `rough_v4` on passing cells) and `≥ 90%` on step-up cells (`≥ +0.20 m` target), plus peak mechanical power `< 3000 W`.
  - Write updated `config/jump_envelope.yaml` (preserving `max_gap_by_drop_and_roughness` with negative `drop` keys for step-ups, plus `step_up_max_rise_by_roughness` summary metadata).
- [ ] **2.5 Verify & commit:**
  - Run `cd training && uv run pytest -v -m "not gpu"`.
  - Commit: `feat(training): train unified drop-down & step-up policy and measure extended 3D envelope`.

---

### Task 3: Planner & Mission Support for Step-Up Ledges & Multi-Jump Sequences

Extend `dog_bird_planner` so the Bird and mission stack detect, scout, measure, accept/refuse, and execute standing step-up ledges on the same zero-hardcoded-terrain pipeline used for drop-down gaps.

**Files:**
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/envelope.py`
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/route_planner.py`
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/gap_analyzer.py`
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/mission_manager.py`
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/dog_commander.py`
- Create: `ros2_ws/src/dog_bird_planner/test/test_step_up_planner.py`

**Interfaces:**
- `envelope.py`:
  - `JumpEnvelope.max_gap_for(drop_m: float, roughness_m: float) -> float`: handle negative `drop_m <= -0.10` using negative-drop bins in `max_gap_by_drop_and_roughness` (returning `>= 0.0` when step-up rise is inside envelope, `-1.0` / `None` or dedicated `is_jumpable()` branch when out of envelope — keep `max_gap_for()` returning `float >= 0.0` for drop-downs and add `supports_step_up(rise_m: float, gap_width_m: float, roughness_m: float) -> tuple[bool, str]` called automatically by `is_jumpable()` when `drop_m < -0.05`).
- `route_planner.py`:
  - `rank_routes(..., wall_height_threshold_m: float = 0.45)`: raise default wall threshold from `0.35 m` to `0.45 m` so a jumpable `+0.20–0.30 m` finale ledge is not falsely penalized as an impassable canyon wall during coarse ranking.
  - `detect_gap_ahead(..., step_up_threshold_m: float = 0.13) -> tuple[bool, tuple[float, float], float]`: detect **either** a downward drop (`z < z_near - drop_threshold_m`) **or** an upward ledge rise (`z > z_near + step_up_threshold_m`) along the active route segment.
- `gap_analyzer.py`:
  - `assess_gap_from_grid_map(...) -> GapAssessment`:
    - When longitudinal scan finds `z >= z_near + 0.12` ahead (before any downward pit), classify as a **step-up ledge**: locate `u_riser` (first slice rising above `z_near + 0.10`), set `measured_width_m = 0.0` (or pit width if a narrow crevice precedes the riser), set `measured_drop_m = z_near - z_land` (negative!), place `takeoff_pose` at `u_riser - step_up_standoff_m` (`0.38 m` default so front paws sit cleanly before the vertical face), place `landing_target` at `u_riser + step_up_landing_offset_m` (`0.42 m` onto the upper ledge), compute upper-ledge roughness & foothold score, and query `envelope.is_jumpable(...)`.
- `mission_manager.py`:
  - Allow multiple obstacles/jumps along the same route (e.g., Gap B on segment `k`, then Finale Ledge C on segment `k+1` or final approach to target), tracking crossed obstacles by `(route_id, wp_idx, approx_xy_bucket)` so a completed drop-down jump does not block detecting the subsequent step-up ledge on the final segment.
  - Ensure `MISSION_COMPLETE` checks 3D target arrival (`xy_err <= target_tolerance_m` AND `|dog_z - target_z| <= 0.18 m` when `target_z` is elevated, so the Dog cannot claim completion by standing at the base of the finale ledge!).
- `dog_commander.py`:
  - Verify `align_map_z_datum()` works cleanly when the Bird-only landing cells sit *above* `z_near` (step-up) as well as *below* `z_near` (drop-down), and confirm rough-takeoff yaw/position tolerances (`<= 0.08 m`) converge without oscillation.

**Steps:**
- [ ] **3.1 Failing tests first:**
  - Create `ros2_ws/src/dog_bird_planner/test/test_step_up_planner.py` covering:
    - `test_envelope_accepts_measured_step_up_and_refuses_too_high`
    - `test_coarse_detects_step_up_ledge_without_wall_penalty`
    - `test_fine_map_measures_and_decides_step_up` (both jumpable `+0.22 m` and unjumpable `+0.50 m` refusal)
    - `test_mission_fsm_executes_refuse_drop_jump_then_step_up_finale` (full multi-jump FSM unit test)
    - `test_mission_complete_requires_elevated_target_z`
  - Run `colcon test --packages-select dog_bird_planner` and confirm new tests fail.
- [ ] **3.2 Implement planner & mission updates:**
  - Update `envelope.py`, `route_planner.py`, `gap_analyzer.py`, `mission_manager.py`, and `dog_commander.py`.
- [ ] **3.3 Verify & commit:**
  - Run `source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --packages-select dog_bird_planner && colcon test --packages-select dog_bird_planner && colcon test-result --verbose`.
  - Confirm all existing 53 ROS 2 tests + new step-up planner tests PASS.
  - Commit: `feat(planner): support step-up ledges and multi-jump finale in envelope, analyzer & mission FSM`.

---

### Task 4: Shared Rich Visual Assets, All-Rough Canyon Builder & Visibility Verification

Replace plain flat boxes with textured, rough terrain everywhere and richer canyon lighting/scenery, shared cleanly between simulation/training visuals and 8-camera HD rendering while strictly preserving the visibility rule and `1.0×` RTF.

**Files:**
- Create: `training/dogbird_training/visual_assets.py`
- Create: `ros2_ws/src/dog_bird_sim/assets/textures/` (`canyon_sandstone.png`, `canyon_basalt.png`, `canyon_rubble.png`, `canyon_cliff.png` — generated deterministically by `visual_assets.py`, `< 150 KB` total)
- Create: `ros2_ws/src/dog_bird_sim/scripts/build_stage6_canyon.py`
- Create: `ros2_ws/src/dog_bird_sim/scenes/stage6_rough_stepup_canyon.xml`
- Create: `ros2_ws/src/dog_bird_sim/scenes/stage6_stepup_refusal_canyon.xml`
- Create: `config/missions/stage6_rough_stepup.yaml`
- Modify: `training/tests/test_visibility_rule.py`
- Modify: `training/scripts/render_showcase_reels.py` (parameterize `TARGET_XY` / `TARGET_Z` and HUD obstacle labels so it works for both Stage 5 and Stage 6 canyons)

**Interfaces:**
- `visual_assets.py`:
  - `generate_canyon_textures(out_dir: Path, seed: int = 42) -> dict[str, Path]`: deterministic tileable Perlin/fBm rock & sandstone textures with subtle strata and pebble grain.
  - `add_canyon_visual_assets(spec: mujoco.MjSpec, textures_dir: Path) -> None`: attaches warm desert-canyon gradient skybox, textured rock materials (`texrepeat`, matte `specular="0.08"`), directional sun + warm bounce fill light, and optional non-colliding decorative rim cliffs/boulders (`contype="0" conaffinity="0" group="2"`).
- `build_stage6_canyon.py`:
  - Builds `stage6_rough_stepup_canyon.xml` (and `stage6_stepup_refusal_canyon.xml` with `+0.50 m` unjumpable finale ledge):
    - **All walkable surfaces rough (`±0.015 m` 20 cm cells with `1e-6 m` seam overlap):** start plateau, Route A approach, Route B detour corridor, post-Gap B rough terrace.
    - **Gap A (Route A):** `0.80 m` wide, `0.25 m` drop, `0.02 m` rough → outside envelope (**refuse**).
    - **Gap B (Route B):** `0.45 m` wide, `0.25 m` drop, `0.02 m` rough → inside envelope (**blind drop-down jump**).
    - **Finale Ledge C (at GPS target `(8.8, 0.0, +rise)`):** `+0.20 m` (or highest `≥ 90%` measured rise from Task 2, e.g., `+0.22 m` or `+0.25 m`) step-up terrace with `0.02 m` rough top surface and textured rock riser face → inside envelope (**blind step-up jump** onto glowing GPS target pad).
- `test_visibility_rule.py`:
  - Add `test_stage6_rough_stepup_canyon_visibility`: checks **0 Dog L1 LiDAR hits and 0 D435i hits** on BOTH Gap B's drop-down landing AND Finale Ledge C's upper surface from their respective take-off poses, while confirming Bird sees both surfaces (`>= 100` hits) and Dog sees both near edges (`>= 100` L1 hits).

**Steps:**
- [ ] **4.1 Failing test first:**
  - Add `test_stage6_rough_stepup_canyon_visibility` and `test_stage6_all_walkable_surfaces_are_rough` (verifies zero large flat walkable box slabs on the mission corridor) to `training/tests/test_visibility_rule.py`.
  - Run `cd training && uv run pytest tests/test_visibility_rule.py -v` and confirm the new tests fail.
- [ ] **4.2 Implement `visual_assets.py` and `build_stage6_canyon.py`:**
  - Generate textures into `ros2_ws/src/dog_bird_sim/assets/textures/`.
  - Generate `stage6_rough_stepup_canyon.xml`, `stage6_stepup_refusal_canyon.xml`, and `config/missions/stage6_rough_stepup.yaml` (containing **only** GPS target `(x, y, z, yaw)`, survey altitude, and candidate route waypoints — zero terrain/gap coordinates).
  - Update `render_showcase_reels.py` to accept `--target-xyz` / `--mission-yaml` instead of hardcoded `TARGET_XY`.
- [ ] **4.3 Verify visibility & EGL rendering speed:**
  - Run `cd training && uv run pytest tests/test_visibility_rule.py -v` and confirm PASS.
  - Quick 10 s headless `mujoco_sim_node` load check on `stage6_rough_stepup_canyon.xml` confirming `RTF >= 0.95×` and `>= 14 Hz` EGL camera rate with all 4 cameras + textures active.
- [ ] **4.4 Commit:**
  - Commit: `feat(sim): add shared canyon textures, all-rough Stage 6 step-up scenes & visibility checks`.

---

### Task 5: Live `mode:=real` End-to-End Verification (Go2 EDU, Go2 X LiDAR-only & Step-Up Refusal) + Batch Evidence

Wire up the Stage 6 launch file and prove the full multi-jump mission end-to-end in `mode:=real` with zero `/ground_truth/*` subscribers and full hardware-safety telemetry.

**Files:**
- Create: `ros2_ws/src/dog_bird_bringup/launch/stage6_rough_stepup.launch.py`
- Create: `ros2_ws/src/dog_bird_bringup/scripts/eval_stage6_batch.py`
- Create: `docs/experiments/2026-12-04-plan-8-stage6-evidence.md`
- Test: `ros2_ws/src/dog_bird_bringup/test/test_stage6_launch.py`

**Interfaces:**
- `stage6_rough_stepup.launch.py`: wraps `stage4_mission.launch.py` defaults for `world:=stage6_rough_stepup_canyon.xml`, `mission_config:=stage6_rough_stepup.yaml`, `jump_policy:=<unified ONNX path>`, `walk_policy:=<walk_rough_v2 ONNX path>`, `mode:=real`, `enable_dog_depth:=true|false`.

**Steps:**
- [ ] **5.1 Add launch test & build workspace:**
  - Create `test_stage6_launch.py` verifying launch arguments, unified policy path resolution, and `gt_quarantine_guard` inclusion in `mode:=real`.
  - Build and test: `source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build && colcon test --packages-select dog_bird_bringup`.
- [ ] **5.2 Live `mode:=real` E2E verification (3 required runs, `0` GT subscribers):**
  1. **Go2 EDU (`enable_dog_depth:=true`):** Verify `MISSION_COMPLETE`, Gap A refused, Gap B jumped (0-N), Finale Ledge C jumped (0-N), 3D target error `< 0.45 m`, peak power `< 3000 W`, `RTF >= 0.90×`, `0` quarantine violations.
  2. **Go2 X LiDAR-only (`enable_dog_depth:=false`):** Verify `MISSION_COMPLETE` with same criteria.
  3. **Step-up refusal negative control (`stage6_stepup_refusal_canyon.xml`, `+0.50 m` finale ledge):** Verify Bird refuses the unjumpable finale ledge (`MISSION_INFEASIBLE`, `0` step-up jumps attempted, `0` quarantine violations).
- [ ] **5.3 Focused reliability batch & evidence report:**
  - Run `N = 20` randomized split worlds (10 rough drop-down + 10 rough step-up with calibrated map noise) and `N = 10` live `mode:=real` Stage 6 missions (`6` Go2 EDU + `4` Go2 X LiDAR-only) via `eval_stage6_batch.py`.
  - Record success rates, 0-N contact rates, target error, peak foot GRF (`BW`), torque/velocity `%`, peak power (`W`), and RTF in `docs/experiments/2026-12-04-plan-8-stage6-evidence.md`.
- [ ] **5.4 Commit:**
  - Commit: `feat(bringup): add Stage 6 launch & live mode:=real step-up E2E verification`.

---

### Task 6: 8-Camera HD Showcase Reels, Preview GIF, Full Test Suites, Review & Pre-Merge Doc Gate

Record the polished Stage 6 showcase in `mode:=real`, render the 8-camera HD reels in the upgraded all-rough canyon, run full test suites, and complete the mandatory pre-merge documentation gate before squash-merging into `main`.

**Files:**
- Create: `docs/media/2026-12-04_plan-8-stage6-stepup/stage6_stepup_real.gif` (`< 1,000,000` bytes)
- Create: `docs/media/2026-12-04_plan-8-stage6-stepup/README.md`
- Create: `docs/lessons/2026-12-04-plan-8-step-up-rough-canyon.md`
- Modify: `README.md`, `AGENTS.md`, `training/README.md`, `docs/plans/2026-12-04-plan-8-step-up-rough-canyon.md` (status banner)

**Steps:**
- [ ] **6.1 Record exact-physics `mode:=real` trace & render 8-camera HD reels:**
  - Run `record_showcase_reels.py` on `stage6_rough_stepup.launch.py` (`mode:=real`, `0` GT subs, `MISSION_COMPLETE`, 0-N contact on both Gap B and Finale Ledge C) saving trace + full 8-camera `1280×720 @ 30 fps` MP4 reels under `$DOGBIRD_DATA/videos/stage6_reels/`.
  - Generate a `< 1,000,000` byte multi-phase preview GIF (`docs/media/2026-12-04_plan-8-stage6-stepup/stage6_stepup_real.gif`) showing the all-rough textured canyon, Gap A refusal, Gap B drop-down jump, and Finale Ledge C step-up jump.
  - Write `docs/media/2026-12-04_plan-8-stage6-stepup/README.md` with source commit, full test results, what to look for, PASS/FAIL verdict, and exact regeneration commands.
- [ ] **6.2 Full test suites (at branch tip):**
  - Training/visibility (non-GPU + GPU parity): `cd training && uv run pytest -v`
  - ROS 2 Jazzy: `source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build && colcon test && colcon test-result --verbose`
- [ ] **6.3 Fresh-eyes review & pre-merge documentation gate:**
  - Audit all modified files for any hardcoded terrain, loosened limits, or quarantine leaks.
  - Update `README.md` (progress table, Stage 6 bullet, refreshed GIF), `AGENTS.md` (current state, date, next-up Plan 9 running jumps), `training/README.md` (unified policy & VRAM numbers), Plan 8 status banner, and `docs/lessons/2026-12-04-plan-8-step-up-rough-canyon.md`.
  - Verify `stat -c%s docs/media/2026-12-04_plan-8-stage6-stepup/stage6_stepup_real.gif` is `< 1,000,000` bytes.
- [ ] **6.4 Squash-merge into `main`:**
  - Commit doc gate on `plan-8/step-up-rough-canyon`, then squash-merge into `main` (`git merge --squash plan-8/step-up-rough-canyon`).
