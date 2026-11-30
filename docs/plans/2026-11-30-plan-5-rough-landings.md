# Plan 5: Stage 3 — Rough Landings & Full Jump Policy

> **Status:** Executed, reviewed, and squash-merged into `main` (2026-12-01). All 8 tasks complete; `112/112` training/visibility + `36/36` ROS 2 tests PASS; Stage 3 live `mode:=real` E2E PASS on Go2 EDU & Go2 X.
> **Target repo path:** `docs/plans/2026-11-30-plan-5-rough-landings.md`
> **Branch (on execution):** `plan-5/rough-landings` (squash-merged into `main` after pre-merge doc gate)
> **Plan series position:** Plan 5 of 7 — **Stage 3 ("Rough landings")**, following Plan 4b (Stage 2b real map fusion) and feeding Plan 6 (Stage 4 survey, planner, refusals, routes).
> **Spec links:** [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md) · [06-dog-control.md](../specs/2026-11-27-bird-guided-blind-jump/06-dog-control.md) · [09-world-and-knowledge.md](../specs/2026-11-27-bird-guided-blind-jump/09-world-and-knowledge.md) · [10-constraints-and-go2.md](../specs/2026-11-27-bird-guided-blind-jump/10-constraints-and-go2.md) · [13-sensors.md](../specs/2026-11-27-bird-guided-blind-jump/13-sensors.md)
> **Prior lessons:** [Plan 2 lessons](../lessons/2026-11-29-plan-2-jump-experiment.md) · [Plan 3 lessons](../lessons/2026-11-30-plan-3-sim-ros-bird.md) · [Plan 4b lessons](../lessons/2026-11-30-plan-4b-map-fusion-real-mode.md)

## Goal Description

Plan 5 delivers **Stage 3 ("Rough landings")** by closing the gap between Plan 2's flat, noiseless jump policy (`gap_v4`) and the real, noisy, partially occluded fused elevation maps produced in Stage 2:

1. **Test existing policies first (Task 1 gate):** Calibrate map-error statistics from the Stage 2 recorded `$DOGBIRD_DATA/real_maps/*.npz` snapshots, then measure Plan 2's `gap_v4` and `parkour_mjlab` PIE on uneven rubble landings (`0–8 cm` roughness + far-side occluder lip) with real-map noise/holes before training anything new.
2. **Calibrated training-map synthesis:** Replace the zero-noise, zero-uncertainty observation in `DogBird-GO2-StandJump-Rough` with a fast vectorized fused-map synthesizer calibrated to Stage 2's measured errors (Dog near-edge noise, Bird far-side noise, cliff-wall smearing, unknown-cell dropout, and per-episode freeze pose-offset randomization), populating `height_uncertainty` with the exact same `clamp(sigma, 0.0, 1.0)` / `1.0 = unknown` convention used by C++ `PolicyRunner::sample_height_grid`.
3. **Full rough-landing jump policy:** Warm-start from `gap_v4` (keeping the identical **596-float** ONNX interface) on the full `gap × drop × roughness` grid (removing Plan 2's `random_drop_max_by_difficulty` cap so short-gap/deep-drop cells are covered, and adding randomized far-side occluder lips). Verify CPU-vs-Warp physics parity (`< 2 cm`) and replay/fine-tune against real recorded `.npz` maps.
4. **Measured 3D jump envelope (`config/jump_envelope.yaml`):** Run the official 50-trial/cell CPU MuJoCo ONNX sweep across `(gap_width × drop × roughness)` under the strict 0-N `is_failure_contact_geom` rule, updating `config/jump_envelope.yaml` so Plan 6's planner reads real rough-ground refusal boundaries.
5. **Rough-terrain walking policy (`DogBird-GO2-Walk-Rough`):** Warm-start from `walk_v1` (identical **47-float** ONNX interface) on 20 cm rubble so Dog walks smoothly across uneven approach/landing ground without stalling.
6. **Stage 3 visibility-checked rough scene & `mode:=real` E2E demo:** Build `stage3_rough_gap_050.xml` (uneven rubble landing + far-side occluder lip passing `check_scene_visibility()` with **0** Dog LiDAR and **0** Dog D435i landing hits), parameterize `dog_commander`/`bird_flight` for arbitrary jump headings, and pass full `mode:=real` E2E verification for both **Go2 EDU** and **Go2 X (LiDAR-only)**.

### Demo at the end of this plan

In `mode:=real` (`gt_quarantine_guard` active, **0** `/ground_truth/*` subscribers):
- On `stage3_rough_gap_050.xml` (`0.50 m` gap, `0.25 m` drop, `0.06–0.08 m` uneven 20 cm rubble landing behind a far-side occluder lip that passes `check_scene_visibility()` with `landing_lidar_hits == 0` and `landing_depth_hits == 0`):
- Bird escorts Dog to take-off, shuttles ahead (`SCOUT_LANDING`) to map the blind rubble landing while Dog accumulates 11 Hz L1 LiDAR on the near edge, freezes `/fused_map` → `/dog/jump_map`, and returns to buddy vantage.
- Dog executes a standing jump onto the unseen rubble landing with **0-N trunk/knee contact**, settles within `≤ 0.15 m` of the target for a 2 s hold, and passes for both **Go2 EDU** (`enable_dog_depth:=true`) and **Go2 X** (`enable_dog_depth:=false`, LiDAR-only), backed by `< 1 MB` side-by-side review media.

---

## Decisions in This Plan

> [!IMPORTANT]
> **Locked decisions (confirmed by user 2026-11-30):**
> 1. **Keep the exact 596-float jump ONNX interface (zero C++ `PolicyRunner` ABI break):** `PolicyRunner::sample_height_grid` already feeds `hgrid` (275 floats: `(sz - elev) / 5.0`, `1.0` on missing) and `unc` (275 floats: `clamp(sqrt(var), 0.0, 1.0)`, `1.0` on missing). Plan 5 trains `DogBird-GO2-StandJump-Rough` to match that exact convention so `gap_v4` warm-starts cleanly and C++ needs no model-shape changes.
> 2. **Re-test `10 cm` vs `20 cm` landing cell size (User decision):** Plan 1's 20 cm limit was measured before Plan 2's GPU buffer optimizations (`njmax: 1500 → 300`, `nconmax: 48 → 24`, `ccd_iterations: 500 → 50`, fewer terrain columns). Task 3 will re-benchmark `foothold_cell ∈ {0.10, 0.20} m` with the optimized settings **and** run a multi-run Warp BVH stability check (Plan 1 saw ~1-in-4 CUDA error 700 crashes on 10 cm). Adopt `0.10 m` if it fits `≥ 2048` envs cleanly with `0` crashes in `≥ 5` consecutive runs; otherwise keep `0.20 m`. Roughness range stays `0.00–0.08 m` (fallback `0.00–0.05 m` if `0.08 m` stalls).
> 3. **Include far-side occluder lip randomization in training (`far_lip_height`):** Stage 2's visibility check proved that the Go2's wide L1 LiDAR requires a low far-side occluder lip (`~0.04–0.08 m` above nominal landing, always strictly below `z = 0`) to guarantee `0` Dog landing returns on a `0.50 m` gap. Training a fraction of sub-terrain columns with `far_lip_height ∈ [0.0, 0.08]` ensures the policy clears the lip cleanly rather than clipping it.
> 4. **Include `DogBird-GO2-Walk-Rough` in Plan 5 (Task 6):** Warm-start from `walk_v1` (~20–30 min on RTX 3080, identical 47-float ONNX interface).
> 5. **`config/jump_envelope.yaml` schema extension:** Add `roughness` to each passing cell entry (`{gap_width, drop, roughness}`) and `max_gap_by_drop_and_roughness`, while retaining `max_gap_by_drop` (at `roughness: 0.0`) for backward compatibility with existing tests.
> 6. **Local RTX 3080 training (cloud GPU still deferred):** Assume local RTX 3080 (10 GB) with `train_resumable.py` checkpoints every 50 iterations. Never run training and the live ROS/MuJoCo demo simultaneously.

---

## Global Constraints & Review Focus

### Global Constraints (from `AGENTS.md`)
- **Stop points for the user (never loosen tolerances):**
  - Model joint ranges wider than `config/robots/go2_edu.yaml` (all motor limits stay strictly `23.5 / 23.5 / 45 N·m`, `30.1 / 30.1 / 15.70 rad/s`, URDF ranges).
  - MuJoCo Warp vs CPU MuJoCo disagreeing by **> 2 cm** on a live rough-landing jump trajectory.
- **Strict 0-N contact rule:** Evaluation and `jump_success` always use `is_failure_contact_geom` (zero trunk/hip/thigh/`calf1` contact at any force). Never relax the contact rule to improve numbers.
- **No ground truth at run time:** Stage 3 E2E runs strictly in `mode:=real` with `gt_quarantine_guard` (`abort_on_violation:=True`, `0` `/ground_truth/*` subscribers).
- **Visibility rule (strict):** `stage3_rough_gap_050.xml` must pass `check_scene_visibility()` with `near_edge_lidar_hits > 0`, `landing_lidar_hits == 0`, `landing_depth_hits == 0`, and `bird_landing_hits > 0`.
- **Go2 X compatibility:** Stage 3 E2E must pass both Go2 EDU (`enable_dog_depth:=true`) and Go2 X (`enable_dog_depth:=false`, LiDAR-only).
- **Environment isolation & data hygiene:** Training stays in `training/.venv` (Python 3.11, mjlab 1.6.0 / MuJoCo 3.11.0); `parkour_mjlab` stays in `training/third_party/parkour_mjlab/.venv`; checkpoints/CSVs/maps go under `$DOGBIRD_DATA` (never git); `< 1 MB` review media + `README.md` go under `docs/media/2026-11-30_plan-5-stage3-rough-jump/`.

### Review Focus (concrete failure modes pinned by tests)
1. **Training-vs-C++ uncertainty & unknown-cell mismatch:** If training feeds `unc = variance` or `0.0` for missing cells while C++ `PolicyRunner` feeds `clamp(sqrt(var), 0.0, 1.0)` and `1.0` for missing cells, the policy will misread real frozen maps at runtime. **Pinned by:** `test_map_synthesis.py::test_uncertainty_and_missing_match_policy_runner`.
2. **Warp-vs-CPU collision divergence on 20 cm rough landings:** Box-corner foot strikes on rough 20 cm cells could diverge between MuJoCo Warp and CPU MuJoCo. **Pinned by:** `test_physics_parity.py::test_rough_landing_live_jump_cpu_matches_warp` (`< 2 cm` stop point).
3. **Training-map synthesis ignoring real-map cliff smearing / holes:** A policy trained only on clean or i.i.d.-Gaussian maps can clip smeared far edges on real Stage 2/3 frozen maps. **Pinned by:** `test_map_synthesis.py::test_calibrated_synthesis_matches_real_map_stats` and Task 8 real-`.npz` replay (`≥ 90%`).
4. **Visibility rule leak on rough landing:** Raised rubble cells (`+0.08 m`) can poke above the far-side occluder lip into the Dog's L1 LiDAR frustum. **Pinned by:** `test_visibility_rule.py::test_stage3_rough_scene_passes_visibility_rule` (`landing_lidar_hits == 0`, `landing_depth_hits == 0`).
5. **Heading-hardcoded ROI / scout vector breaking non-`+X` jumps:** `dog_commander` and `bird_flight` previously assumed `+X` jump direction. **Pinned by:** `test_planner_unit.py::test_rotated_jump_heading_roi_and_scout`.

---

## Architecture Overview

```mermaid
flowchart LR
  subgraph REAL["Stage 2/3 Real Maps ($DOGBIRD_DATA/real_maps/)"]
    NPZ["frozen_*.npz + .json<br/>(elevation, variance, source, gt_elevation)"]
  end

  subgraph TRAIN["Training Stack (training/.venv, MuJoCo Warp)"]
    CAL["config/map_synthesis_calibration.yaml"]
    SYN["map_synthesis.py<br/>Dog/Bird noise, cliff smear,<br/>dropout holes, freeze pose shift,<br/>unc = clamp(sigma,0,1) / 1.0"]
    ENV["DogBird-GO2-StandJump-Rough<br/>full gap x drop, 0-8 cm rubble,<br/>far-side occluder lips"]
    WALK["DogBird-GO2-Walk-Rough<br/>20 cm rubble walker (47-f obs)"]
    NPZ --> CAL --> SYN --> ENV
  end

  subgraph EVAL["CPU MuJoCo Verification"]
    SIM2SIM["CpuJumpRunner (sim2sim.py)<br/>clean / noisy / real-.npz replay"]
    SWEEP["jump_sweep.py -> config/jump_envelope.yaml<br/>(gap x drop x roughness, >=90%, 0-N)"]
    ENV -- "policy.onnx (596-f)" --> SIM2SIM --> SWEEP
    NPZ -. "real-map replay" .-> SIM2SIM
  end

  subgraph ROS["Stage 3 Live Demo (ros2_ws/, mode:=real)"]
    SCENE["stage3_rough_gap_050.xml<br/>(visibility-checked rubble + lip)"]
    NODE["mujoco_sim_node + PolicyRunner<br/>(no ONNX ABI change)"]
    FUSE["dog_bird_perception<br/>EKF + elevation_fusion_node"]
    PLAN["dog_commander + bird_flight<br/>(arbitrary jump heading)"]
    ENV -- "jump_rough.onnx" --> NODE
    WALK -- "walk_rough.onnx" --> NODE
    SCENE --> NODE --> FUSE --> PLAN --> NODE
  end
```

---

## Tasks

### Task 1: Real-Map Error Calibration & Off-the-Shelf/Prior Baseline Gate (Test Existing Policies First)

- [ ] **Files**
  - Create: `training/eval/calibrate_map_errors.py`
  - Create: `config/map_synthesis_calibration.yaml`
  - Create: `docs/experiments/2026-11-30-plan-5-rough-baseline-gate.md`
  - Modify: `training/dogbird_training/scene_export.py` (add `export_rough_sweep(...)` supporting `roughness` and `far_lip_height`)
  - Modify: `training/dogbird_training/sim2sim.py` (add optional `frozen_map_npz: Path | None` and `map_noise_cfg` to `CpuJumpRunner`)
  - Test: `training/tests/test_map_calibration.py`
- **Interfaces**
  - Consumes: `$DOGBIRD_DATA/real_maps/frozen_*.npz` (keys: `elevation`, `variance`, `source`, `gt_elevation`, `resolution`, `length_x`, `length_y`, `center_x`, `center_y`, `dog_odom_xyz`), Plan 2 `gap_v4` ONNX, `parkour_mjlab` PIE ONNX.
  - Produces: `config/map_synthesis_calibration.yaml` with `{dog_sigma_m, bird_sigma_m, cliff_smear_cells, cliff_smear_bias_m, hole_rate_near, hole_rate_landing, freeze_pose_xy_std_m, freeze_pose_z_std_m, freeze_pose_yaw_std_rad, var_floor, var_ceil}`, `CpuJumpRunner.set_frozen_map_npz(path)`, and `docs/experiments/2026-11-30-plan-5-rough-baseline-gate.md`.
- **Pass criteria (to skip full rough-landing training and only do light real-map fine-tuning):**
  - Plan 2's `gap_v4` achieves **≥ 90%** strict 0-N success across `gap_width ∈ {0.40, 0.50, 0.60} m` × `drop ∈ {0.05, 0.15, 0.25, 0.40} m` at `roughness = 0.08 m` (with calibrated real-map noise + far-side occluder lip), **AND** `≥ 90%` on recorded Stage 2 real `.npz` map replays.
  - If it falls short (expected), record both `gap_v4` and PIE numbers as the Stage 3 baseline and proceed to warm-started rough-landing training (Tasks 2–4).
- **Steps:**
  1. Write failing tests in `training/tests/test_map_calibration.py` covering `.npz` error extraction (Dog-only/Bird-only RMSE, cliff-boundary residual, NaN hole rate) and `CpuJumpRunner` frozen-map `.npz` sampling parity with `PolicyRunner::lookup_frozen_map`.
  2. Implement `training/eval/calibrate_map_errors.py` and run it on `$DOGBIRD_DATA/real_maps/frozen_*.npz` to generate `config/map_synthesis_calibration.yaml` (using Stage 2's measured `40 ms` delay and EKF `~1.7 cm` take-off error for freeze-pose bounds).
  3. Add `export_rough_sweep(...)` in `scene_export.py` (`gap_width ∈ {0.40, 0.50, 0.60}`, `drop ∈ {0.15, 0.25, 0.40}`, `roughness ∈ {0.00, 0.04, 0.08}`, `far_lip_height ∈ {0.0, 0.06}`) and `frozen_map_npz` / calibrated-noise support in `sim2sim.py`.
  4. Run `gap_v4` (CPU MuJoCo ONNX, 20 trials/cell) and `parkour_mjlab` PIE (in `training/third_party/parkour_mjlab/.venv` with `MUJOCO_GL=egl`, 20 trials/cell) on the exported rough scenes, plus `gap_v4` on recorded Stage 2 `.npz` maps.
  5. Write the measured gate report to `docs/experiments/2026-11-30-plan-5-rough-baseline-gate.md` with explicit PASS/FAIL verdict.
- **Verification:** `cd training && uv run pytest tests/test_map_calibration.py -v` + gate report with CSVs under `$DOGBIRD_DATA/eval/plan5_baseline/`.
- **Commit:** `feat(plan-5): calibrate real-map errors and run rough-landing baseline gate`

---

### Task 2: Calibrated Fused-Map Synthesizer & Rough-Landing Task Config (`dogbird_training`)

- [ ] **Files**
  - Create: `training/dogbird_training/map_synthesis.py`
  - Modify: `training/dogbird_training/terrains.py` (allow `far_lip_height_range` or per-column `far_lip_height` safe-clamped strictly `< drop - r`)
  - Modify: `training/dogbird_training/tasks/jump_mdp.py` (add `synthesized_height_grid`, `synthesized_height_uncertainty`, `rough_gap_geometry` critic term, and per-episode freeze pose-offset buffer on `JumpCommand`)
  - Modify: `training/dogbird_training/tasks/stand_jump.py` (update `DogBird-GO2-StandJump-Rough` and add `DogBird-GO2-StandJump-Rough-Soft` using calibrated map synthesis, full `gap × drop` grid, `0–8 cm` rubble, and randomized far-side lips)
  - Test: `training/tests/test_map_synthesis.py`
  - Modify: `training/tests/test_physics_parity.py` (add `test_rough_landing_live_jump_cpu_matches_warp`)
- **Interfaces**
  - Consumes: `config/map_synthesis_calibration.yaml`, `jump_scan` `RayCastSensor`, `JumpCommand.far_edge_w`, `JumpCommand.gap_width`, `JumpCommand.drop`.
  - Produces: `MapSynthesisCfg`, `load_map_synthesis_cfg(path)`, `apply_fused_map_synthesis(distances, ray_world_xy, near_edge_x, far_edge_x, cfg, rng_state) -> tuple[hgrid_norm, unc]` (matching `PolicyRunner`: `hgrid_norm ∈ [0, 1]`, `unc = clamp(sigma, 0, 1)`, unknown → `(1.0, 1.0)`), and registered `DogBird-GO2-StandJump-Rough` / `DogBird-GO2-StandJump-Rough-Soft` tasks with **596-float** actor obs.
- **Steps:**
  1. Write failing tests in `training/tests/test_map_synthesis.py`:
     - `test_uncertainty_and_missing_match_policy_runner`: verifies observed cells have `unc = clamp(sigma, 0.0, 1.0)` and dropped/occluded cells have `(hgrid=1.0, unc=1.0)`.
     - `test_calibrated_synthesis_matches_real_map_stats`: verifies synthesized near/landing RMSE, cliff-edge smear, and hole rate match `config/map_synthesis_calibration.yaml` within tolerance.
     - `test_rough_task_obs_shape_and_symmetry`: verifies `DogBird-GO2-StandJump-Rough` actor obs is still exactly `596` floats and `stand_jump_symmetry` mirrors both `height_grid` and `height_uncertainty` left-right cleanly.
  2. Implement `training/dogbird_training/map_synthesis.py` (pure PyTorch vectorized on GPU for zero training slowdown, with deterministic seed support).
  3. Wire `synthesized_height_grid` + `synthesized_height_uncertainty` into `DogBird-GO2-StandJump-Rough` (actor gets noisy synthesized map + uncertainty; critic keeps privileged clean `height_scan` + `[gap_width, drop, roughness]`).
  4. Remove `random_drop_max_by_difficulty` cap in `DogBird-GO2-StandJump-Rough` and configure `num_cols` with a mix of flat-lip (`far_lip_height=0`) and occluder-lip (`far_lip_height ∈ [0.04, 0.08]`, safely clamped `< drop`) sub-terrains across `roughness_range=(0.0, 0.08)`.
  5. Add `test_rough_landing_live_jump_cpu_matches_warp` (`@pytest.mark.gpu`) in `test_physics_parity.py` running `gap_v4` on a 20 cm rough-landing scene in both Warp and CPU MuJoCo and asserting `< 2 cm` base position agreement (stop point if violated!).
- **Verification:** `cd training && uv run pytest tests/test_map_synthesis.py tests/test_stand_jump_env.py tests/test_symmetry.py tests/test_physics_parity.py -v`
- **Commit:** `feat(plan-5): add calibrated fused-map synthesis and rough-landing task config`

---

### Task 3: Rough-Terrain GPU VRAM, Cell-Size (`10 cm` vs `20 cm`) & Constraint Headroom Benchmark

- [ ] **Files**
  - Create: `training/experiments/gpu_memory_rough_jump/README.md`
  - Modify: `training/dogbird_training/tasks/stand_jump.py` (set measured `foothold_cell`, `num_envs`, `njmax`, `nconmax`, `rough_cols` on `stand_jump_rough_env_cfg`)
  - Modify: `training/README.md` (record measured `10 cm` vs `20 cm` rough-jump VRAM & Warp stability table)
- **Interfaces**
  - Consumes: `DogBird-GO2-StandJump-Rough` task via `training/scripts/train_resumable.py`.
  - Produces: Empirically verified `(foothold_cell, num_envs, njmax, nconmax, rough_cols)` with zero constraint overflow (`nefc < njmax`, `nacon < nconmax * num_envs`) and zero Warp ray-cast crashes on the RTX 3080 (10 GB).
- **Steps:**
  1. Benchmark both **`foothold_cell = 0.10 m`** and **`foothold_cell = 0.20 m`** with Plan 2's optimized GPU buffer settings (`ccd_iterations = 50`, `njmax ∈ {300, 600}`, `nconmax ∈ {24, 32}`, `rough_cols ∈ {2, 4}`) across `num_envs ∈ {1024, 2048, 4096}` (50-iteration probes), logging peak GPU memory (`nvidia-smi`), mean iteration time, throughput, and max `nefc`/`nacon`.
  2. If `foothold_cell = 0.10 m` fits `≥ 2048` envs with `≥ 1.5 GB` VRAM headroom and zero constraint overflow, run a **5-run Warp BVH stability check** (5 consecutive 100-iteration runs with different seeds) to verify Plan 1's intermittent CUDA error 700 (`_ray_bvh`) does not recur under the reduced geom/buffer footprint.
  3. Adopt `0.10 m` if both VRAM/throughput and 5/5 stability pass; otherwise keep `0.20 m` (picking the largest stable `num_envs` with `≥ 1.5 GB` VRAM headroom and zero constraint overflow).
  4. Record the full `10 cm` vs `20 cm` measurement table and decision in `training/experiments/gpu_memory_rough_jump/README.md` and `training/README.md`, and update `stand_jump_rough_env_cfg` (and `terrains.py` / `build_stage3_scene.py` cell-size default if `10 cm` is adopted).
- **Verification:** Selected `(foothold_cell, num_envs, njmax, nconmax)` completes a 100-iteration smoke run of `DogBird-GO2-StandJump-Rough` with 0 crashes and 0 constraint-overflow warnings.
- **Commit:** `perf(plan-5): benchmark 10cm vs 20cm rough-landing VRAM and Warp stability`

---

### Task 4: Train Full Rough-Landing Jump Policy (Warm-Started from `gap_v4`)

- [ ] **Files**
  - Modify: `training/dogbird_training/tasks/stand_jump.py` (only if reward/curriculum tuning is required — log every change in `training/README.md`)
  - Modify: `training/README.md` (record Plan 5 training runs, hyperparameters, checkpoints, and real-map replay results)
  - Artifact (under `$DOGBIRD_DATA`, not git): `$DOGBIRD_DATA/logs/rsl_rl/go2_stand_jump_rough/<run>/policy.onnx`
- **Interfaces**
  - Consumes: Plan 2 `gap_v4` checkpoint (`$DOGBIRD_DATA/logs/rsl_rl/go2_stand_jump/gap_v4/.../model_3999.pt`), `make_init_checkpoint` (`warm_start.py`), `train_resumable.py`, `$DOGBIRD_DATA/real_maps/frozen_*.npz`.
  - Produces: Trained rough-landing ONNX policy (`596 → 12`, identical ABI to `gap_v4`).
- **Steps:**
  1. Create a warm-start checkpoint from `gap_v4` via `make_init_checkpoint(..., min_std=0.25)` so exploration re-opens for rough footholds and noisy maps without losing standing-jump form.
  2. Train `DogBird-GO2-StandJump-Rough` with `train_resumable.py` (strict 0-N `failure_contact` termination; if convergence stalls on `0.08 m` roughness, run a short `DogBird-GO2-StandJump-Rough-Soft` phase first, then finish on strict 0-N — same proven recipe as Plan 2 `gap_v3 → gap_v4`).
  3. Export `policy.onnx` and run `test_rough_landing_live_jump_cpu_matches_warp` with the new policy (**stop point:** `< 2 cm` CPU–Warp agreement).
  4. Evaluate `policy.onnx` via `CpuJumpRunner` on both synthesized rough scenes AND recorded `$DOGBIRD_DATA/real_maps/frozen_*.npz` replays; if real-map replay reveals any systematic edge-smear or hole failure, adjust calibration/curriculum and run a short fine-tuning segment.
  5. Log every training run and weight change in `training/README.md`.
- **Verification:** Strict 0-N eval on rough landings achieves `≥ 90%` on core target cells (`0.40–0.60 m` gaps at `0.04–0.08 m` roughness, or honestly report fallback roughness if `0.08 m` hits physical limits) AND `≥ 90%` on recorded Stage 2 `.npz` maps.
- **Commit:** `docs(plan-5): record rough-landing jump policy training and real-map replay`

---

### Task 5: Official CPU MuJoCo 3D Envelope Sweep & `config/jump_envelope.yaml`

- [ ] **Files**
  - Modify: `training/eval/jump_sweep.py` (support `--roughness-list`, `--map-noise-cfg`, and 3D `(gap_width, drop, roughness)` rows + YAML output)
  - Modify: `config/jump_envelope.yaml` (overwrite with measured Plan 5 CPU MuJoCo ONNX rough-landing envelope)
  - Modify: `training/README.md` (add full Plan 5 vs Plan 2 `gap_v4` vs PIE comparison table)
  - Test: `training/tests/test_jump_sweep.py`
- **Interfaces**
  - Consumes: Plan 5 `policy.onnx`, `config/map_synthesis_calibration.yaml`, exported rough sweep scenes (`gap_width ∈ 0.10..0.80 m` × `drop ∈ {0.05, 0.15, 0.25, 0.40} m` × `roughness ∈ {0.00, 0.04, 0.08} m`).
  - Produces: `$DOGBIRD_DATA/eval/plan5_rough_jump_sweep.csv` and updated `config/jump_envelope.yaml` (`cells` with `{gap_width, drop, roughness}`, `max_gap_by_drop_and_roughness`, and backward-compatible `max_gap_by_drop`).
- **Steps:**
  1. Write failing unit tests in `training/tests/test_jump_sweep.py` for 3D `(gap_width, drop, roughness)` `envelope_from_rows(...)` serialization and backward-compatible `max_gap_by_drop`.
  2. Update `training/eval/jump_sweep.py` to sweep rough scenes with calibrated map noise (50 trials/cell, strict 0-N `is_failure_contact_geom` rule).
  3. Run the full CPU MuJoCo ONNX sweep (parallel CPU workers) and generate `config/jump_envelope.yaml`.
  4. Spot-check Warp-vs-CPU agreement on the passing rough boundary cells (flag any `> 10 pp` discrepancy).
- **Verification:** `cd training && uv run pytest tests/test_jump_sweep.py -v` + `config/jump_envelope.yaml` valid YAML with `trials_per_cell: 50`, `min_success_rate: 0.9`.
- **Commit:** `feat(plan-5): update jump_envelope.yaml with measured rough-landing envelope`

---

### Task 6: Rough-Terrain Walking Policy (`DogBird-GO2-Walk-Rough`)

- [ ] **Files**
  - Modify: `training/dogbird_training/tasks/walk.py` (register `DogBird-GO2-Walk-Rough` on 20 cm uneven rubble `0–8 cm` + `rel_standing_envs=0.15` + real DC-motor limits)
  - Modify: `training/tests/test_walk_task.py` (verify `DogBird-GO2-Walk-Rough` obs shape `47`, real motor limits, and rough terrain config)
  - Modify: `training/README.md` (record `walk_rough_v1` vs `walk_v1` vs PIE results)
- **Interfaces**
  - Consumes: `walk_v1` checkpoint (`$DOGBIRD_DATA/logs/rsl_rl/go2_walk/walk_v1/...`), `go2_entity_cfg()`.
  - Produces: `$DOGBIRD_DATA/logs/rsl_rl/go2_walk_rough/walk_rough_v1/.../policy.onnx` (exact 47-float ABI matching `PolicyRunner::build_walk_obs`).
- **Steps:**
  1. Write failing test in `training/tests/test_walk_task.py` for `DogBird-GO2-Walk-Rough` registration, 47-float actor obs, and real DC-motor limits.
  2. Implement `walk_rough_env_cfg()` in `walk.py` (using `unitree_go2_rough_env_cfg` / 20 cm box rubble up to 8 cm, `rel_standing_envs=0.15`, `go2_entity_cfg()`).
  3. Warm-start from `walk_v1` and train ~1500–2000 iterations (~20–30 min on RTX 3080), export `policy.onnx`.
  4. Verify with `training/eval/walk_eval.py` (Plan 3's 10/10 waypoint gate: `≤ 0.10 m` pos err, `< 0.05 m/s` 2 s hold), `walk_vs_pie_suite.py` (`6/6` omnidirectional), and `walk_vs_pie_rough.py` (8 cm rubble crossing without falling/stalling).
- **Verification:** `cd training && uv run pytest tests/test_walk_task.py -v` + `10/10` waypoint gate + `6/6` nav suite + clean 8 cm rubble traversal.
- **Commit:** `feat(plan-5): train DogBird-GO2-Walk-Rough policy for uneven terrain`

---

### Task 7: Stage 3 Visibility-Checked Rough Scene & Arbitrary-Heading Planner Support

- [ ] **Files**
  - Create: `ros2_ws/src/dog_bird_sim/scripts/build_stage3_scene.py`
  - Create: `ros2_ws/src/dog_bird_sim/scenes/stage3_rough_gap_050.xml`
  - Modify: `ros2_ws/src/dog_bird_sim/test/test_visibility_rule.py` (add `test_stage3_rough_scene_passes_visibility_rule`)
  - Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/dog_commander.py` (orient near-edge/landing ROI along `atan2(landing_y - takeoff_y, landing_x - takeoff_x)` instead of fixed `+X`)
  - Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/bird_flight.py` (orient `compute_scout_landing_cmd` standoff along jump heading)
  - Modify: `ros2_ws/src/dog_bird_planner/test/test_planner_unit.py` (add `test_rotated_jump_heading_roi_and_scout`)
  - Create: `ros2_ws/src/dog_bird_bringup/launch/stage3_real.launch.py`
- **Interfaces**
  - Consumes: `build_stage2_scene.py` (`check_scene_visibility`), `GapDropTerrainCfg(roughness_range=(0.06, 0.06), far_lip_height=...)`, Plan 5 jump & rough-walk ONNX paths (launch args with defaults).
  - Produces: `stage3_rough_gap_050.xml` (visibility-checked), heading-generalized `check_map_readiness(..., jump_yaw=...)` and `compute_scout_landing_cmd(..., jump_yaw=...)`, and `stage3_real.launch.py` (`mode:=real`, `enable_dog_depth:=true|false`).
- **Steps:**
  1. Write failing tests first: `test_stage3_rough_scene_passes_visibility_rule` (asserts `near_edge_lidar_hits > 0`, `landing_lidar_hits == 0`, `landing_depth_hits == 0`, `bird_landing_hits > 0` across rough landing cell tops) and `test_rotated_jump_heading_roi_and_scout` (tests 90° and -45° jump headings).
  2. Implement `build_stage3_scene.py` generating `stage3_rough_gap_050.xml` (`0.50 m` gap, `0.25 m` drop, `0.06–0.08 m` 20 cm rubble landing + far-side occluder lip) and running `check_scene_visibility()` automatically on build (rejecting any seed that fails).
  3. Update `dog_commander.py` and `bird_flight.py` to orient ROI checks and scout standoff along the jump vector (preserving exact default behavior when `jump_yaw == 0`).
  4. Add `stage3_real.launch.py` launching the full `mode:=real` stack on `stage3_rough_gap_050.xml` with the new Plan 5 ONNX policies and `frozen_map_recorder`.
- **Verification:** `cd ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build && colcon test && colcon test-result --verbose`
- **Commit:** `feat(plan-5): add visibility-checked Stage 3 rough scene and arbitrary-heading planner`

---

### Task 8: Stage 3 Full `mode:=real` E2E Verification, Real-Map Replay Audit, Review Media & Pre-Merge Doc Gate

- [ ] **Files**
  - Create: `ros2_ws/src/dog_bird_bringup/scripts/stage3_real_e2e_verify.py`
  - Create: `ros2_ws/src/dog_bird_bringup/scripts/record_stage3_media.py`
  - Create: `docs/media/2026-11-30_plan-5-stage3-rough-jump/README.md` + `< 1 MB` review GIF/MP4
  - Create: `docs/lessons/2026-11-30-plan-5-rough-landings.md`
  - Modify: `README.md`, `AGENTS.md`, `training/README.md`, `docs/plans/2026-11-30-plan-5-rough-landings.md` (status banner)
- **Interfaces**
  - Consumes: `stage3_real.launch.py`, `mujoco_sim_node` `eval_summary_path` JSON, `gt_quarantine_guard` `/quarantine/violations`, `$DOGBIRD_DATA/real_maps/frozen_*_stage3*.npz`.
  - Produces: Live `mode:=real` E2E PASS results for both Go2 EDU and Go2 X (LiDAR-only), real-map replay pass rate, `< 1 MB` 3-panel media (Dog view, Bird view, live source-colored rough elevation map), and complete post-plan documentation.
- **Steps:**
  1. Implement `stage3_real_e2e_verify.py` (quarantine-clean via `eval_summary_path`, zero `/ground_truth/*` subscribers) and run it on `stage3_rough_gap_050.xml` for both **Go2 EDU** (`enable_dog_depth:=true`) and **Go2 X** (`enable_dog_depth:=false`): assert `0-N` trunk/knee contact, landing within `≤ 0.15 m`, 2 s hold, Bird-only/Both `source` attribution on the rough landing, `RTF ≥ 0.90×`, and `gt_quarantine_guard` alive (`0` violations).
  2. Replay the freshly recorded Stage 3 rough-landing `.npz` maps through `CpuJumpRunner` (20 trials/map) to confirm `≥ 90%` success on the actual live fused maps.
  3. Record `< 1 MB` side-by-side 3-panel media via `record_stage3_media.py` and write `docs/media/2026-11-30_plan-5-stage3-rough-jump/README.md` with exact source commit, full test-suite results, what to look for, and regeneration steps.
  4. Run full verification suites at branch tip:
     - `cd training && uv run pytest -v` (all CPU + GPU tests)
     - `cd ros2_ws && source /opt/ros/jazzy/setup.bash && colcon test && colcon test-result --verbose`
  5. Complete the pre-merge documentation gate (`docs/lessons/2026-11-30-plan-5-rough-landings.md`, `README.md`, `AGENTS.md`, `training/README.md`, plan status banner) before squash-merging `plan-5/rough-landings` into `main`.
- **Verification:** All training pytest tests PASS, all ROS 2 colcon tests PASS, Go2 EDU + Go2 X `mode:=real` Stage 3 E2E PASS, media `< 1 MB`.
- **Commit:** `docs(plan-5): verify Stage 3 rough-landing E2E, media, and lessons`
