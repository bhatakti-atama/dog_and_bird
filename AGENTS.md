# AGENTS.md

Workspace instructions and project context for Antigravity when working in **Dog & Bird**.

## Antigravity workflow & layout

- **Source of truth:** [docs/specs/2026-11-27-bird-guided-blind-jump/README.md](docs/specs/2026-11-27-bird-guided-blind-jump/README.md) (approved design, split by topic) and [README.md](README.md) (project summary and progress table — update it as plans complete).
- **Plans & lessons:** implementation plans live in `docs/plans/` and post-plan lessons in `docs/lessons/`.
- **Execution ledgers & logs:** active task ledgers and training/test logs live in `.agents/runs/<plan-slug>/` (git-ignored).
- **Project skills (`.agents/skills/`):**
  - `execute-plan`: executing tasks in `docs/plans/`, tracking progress in `.agents/runs/`, using `update_steps` and `invoke_subagent` (`research` / `self`), and enforcing stop points.
  - `author-plan`: writing Plans 3–7 from the design specs, prior lessons, and measured `training/README.md` parameters (pair with `/plan` for user approval).
  - `training-workflow`: running `training/` commands, resumable GPU runs, `parkour_mjlab` sweeps, `$DOGBIRD_DATA`, and `docs/media/` verification records.
- **Scoped rules (`.agents/rules/`):** `training.md` (auto-loaded when working under `training/` or `config/robots/`).
- **Recommended slash commands:** `/plan` before writing Plans 3–7; `/goal` for long-running training/tuning loops.

## Current state & active work

- **Training (`training/`):** Python 3.11 `uv` project outside ROS (mjlab 1.6.0 / MuJoCo 3.11.0 / MuJoCo Warp). Setup and measured results are in [training/README.md](training/README.md).
- **ROS 2 workspace (`ros2_ws/`):** Native ROS 2 Jazzy workspace (`dog_bird_interfaces`, `dog_bird_sim`, `dog_bird_perception`, `dog_bird_planner`, `dog_bird_bringup`) linking pinned MuJoCo 3.11.0 + ONNX Runtime 1.22.0 under `$DOGBIRD_DATA/deps/`.

```bash
# Training tests (from training/)
uv run pytest -v                           # full suite (needs RTX 3080 for GPU tests)
uv run pytest -v -m "not gpu"              # skip tests that need the GPU

# ROS 2 build & tests (from ros2_ws/)
source /opt/ros/jazzy/setup.bash && colcon build && colcon test && colcon test-result --verbose
```

`parkour_mjlab` (the PIE baseline) uses its own environment, `training/third_party/parkour_mjlab/.venv`. Run its scripts with `MUJOCO_GL=egl`.

### Status and next steps (as of 2026-12-09)

- **Design:** approved and committed on branch `design/bird-guided-blind-jump`. `main` was created from the design branch's tip, and feature branches **squash-merge** into `main` to keep git history clean. The original Gazebo-based project plan was superseded by `README.md` (details in the spec).
- **Delivery sequence (seven plans across six demoable stages, riskiest first):** see [14-delivery-stages.md](docs/specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md):
  - Stage 0, jump first: Plan 1 (training foundations), Plan 2 (jump experiment)
  - Stage 1, both robots wired up in oracle mode: Plan 3 (simulator node, ROS, Bird flight)
  - Stage 2, real eyes: Plan 4 (perception and fusion)
  - Stage 3, rough landings: Plan 5 (full jump policy)
  - Stage 4, real decisions: Plan 6 (survey, planner, mission)
  - Stage 5, proof: Plan 7 (evaluation and video)

  Every stage must end with a working demo before the next one starts.
- **Plan 1 is done** ([plan](docs/plans/2026-11-27-plan-1-training-foundations.md)). Built on `plan-1/training-foundations`, reviewed, and merged into `main`. Key outputs feeding Plan 2:
  - `num_envs = 1024` on the gap terrain with **20 cm landing cells** (7.0 GB peak). 10 cm cells fitted only 512 and triggered intermittent MuJoCo Warp ray-cast crashes; see `training/experiments/`.
  - PIE baseline: at most a 0.30 m gap, at a 0.40 m drop. Plan 2 must score with the same `is_failure_contact_geom` rule.
  - Open items are listed in `training/README.md`.
  - **Read [docs/lessons/2026-11-27-plan-1-training-foundations.md](docs/lessons/2026-11-27-plan-1-training-foundations.md) before authoring Plan 2+.**
- **Plan 2 is done** ([plan](docs/plans/2026-11-28-plan-2-jump-experiment.md), [lessons](docs/lessons/2026-11-29-plan-2-jump-experiment.md)), merged into `main`.
  - **Measured CPU MuJoCo ONNX jump envelope** (`config/jump_envelope.yaml`, strict 0-N zero trunk/knee contact, ≥90%, 50 trials/cell): **0.70 m** at 0.05 m drop (94%), and **0.60 m at 100%** across all four drops (`0.05, 0.15, 0.25, 0.40 m`) — vs PIE baseline's 0.30 m max (run-up).
  - **Physics parity:** CPU ONNX runner (`sim2sim.py`) matches Warp within **< 2 cm** on a live jump (`test_cpu_obs_and_trajectory_match_warp` PASSED), and 35/40 sweep cells agree within ≤10 pp.
  - **Hardware:** `nconmax=24`, `njmax=300`, `ccd_iterations=50` fits **4096 envs** on the RTX 3080 (~90–160k steps/s, 0 crashes).
- **Plan 3 is done** ([plan](docs/plans/2026-11-30-plan-3-sim-ros-bird.md), [lessons](docs/lessons/2026-11-30-plan-3-sim-ros-bird.md)), merged into `main`.
  - **Walking policy:** PIE failed the Plan 3 Task 1 gate (`2/10` waypoint, `0/6` omnidirectional suite). Trained `DogBird-GO2-Walk` (`walk_v1`) with real DC-motor limits: **10/10** waypoint gate (`0.062 m` err, `0.025 m/s` hold) and **6/6** nav suite (`0.15 ms/step`).
  - **ROS 2 workspace (`ros2_ws/`):** `dog_bird_interfaces`, `dog_bird_sim` (C++ MuJoCo 3.11.0 + ONNX Runtime 1.22.0 + dedicated 15 Hz EGL camera renderer + 200 Hz Bird PID), `dog_bird_planner` (`dog_commander`, `bird_flight`), `dog_bird_bringup` (`oracle_dog_pose`, `oracle_map`, `gt_quarantine_guard`, `stage1_sim.launch.py`, `stage1.rviz`).
  - **Stage 1 E2E ORACLE verification:** **PASS** — Dog walked 1.5 m to take-off, froze oracle map, cleared 0.50 m / 0.15 m gap with **0 trunk/knee contact** (`0.073 m` target err, 2 s hold), Bird tracked at `0.210 m` buddy err (`z = 1.49 m`), `1.02×` RTF with all 4 EGL cameras live (`15.5 Hz`), `0` quarantine violations, `13/13` ROS tests passed.
- **Plan 4a (Stage 2a: sensors & real Dog pose) is done** ([plan](docs/plans/2026-11-30-plan-4a-sensors-dog-pose.md), [lessons](docs/lessons/2026-11-30-plan-4a-sensors-dog-pose.md)), merged into `main`.
  - **Swapped `oracle_dog_pose` → real:** `dog_bird_perception` (`dog_leg_odom` Go2 FK+IMU without foot-force sensors, `bird_tag_pose`), `ros-jazzy-apriltag-ros` (`tag36h11` ID 0 dorsal plate), and `ros-jazzy-robot-localization` (`ekf_node`, `smooth_lagged_data: true`).
  - **Simulator sensors & TFs:** Added decoupled 11 Hz Unitree L1 LiDAR (`/dog/lidar/points`, ~1,612 pts/scan), D435i noise + `enable_dog_depth` toggle (Go2 X), 6 static sensor TFs from `mjModel`, `map -> bird/base_link` TF from noisy `/bird/odom`, and automated `check_scene_visibility()` (`test_visibility_rule.py`).
  - **Stage 2a live E2E (`oracle_dog_pose` OFF, `oracle_map` temporary):** **PASS** — `0.017 m` real EKF take-off err (`0.004 rad` yaw), `0.016 m` post-jump err, `12.0–14.9 Hz` AprilTag lock, `10.9 Hz` L1 LiDAR, **0 trunk/knee contact** (`0.072 m` target err), `1.00×` RTF, `gt_quarantine_guard` alive (`0` unauthorized GT subs), `24/24` ROS tests + `75/75` training/scene non-GPU tests passed.
- **Plan 4b (Stage 2b: map fusion & full `mode:=real`) is done** ([plan](docs/plans/2026-11-30-plan-4b-map-fusion-real-mode.md), [lessons](docs/lessons/2026-11-30-plan-4b-map-fusion-real-mode.md), [gate report](docs/experiments/2026-11-30-elevation-mapping-cupy-gate.md)).
  - **Gate:** `elevation_mapping_cupy` failed Criterion 1 (no Jazzy apt package, no `nvcc`/CUDA toolkit, no `cupy` in PEP-668 Python 3.12); switched immediately to the approved custom C++ `grid_map` fallback.
  - **Swapped `oracle_map` → real fusion:** Added `depth_to_points_node` and `elevation_fusion_node` (`grid_map` `elevation`/`variance`/`source`, Dog OBB self-filter, `/fusion/bird_delay_ms`, `/dog/elevation_map`, `/bird/elevation_map`) in `dog_bird_perception`, Bird `SCOUT_LANDING` + `dog_commander` LiDAR accumulation/readiness gate, quarantine-clean `frozen_map_recorder` (`$DOGBIRD_DATA/real_maps/`), `stage2_real.launch.py`, and `stage2.rviz`.
  - **Full Stage 2 E2E (`mode:=real`, `0` `/ground_truth/*` subs, `gt_quarantine_guard` alive):** **PASS** on both **Go2 EDU** (`0.102 m` err, `1.65 cm` near / `1.16 cm` landing RMSE, `40.0 ms` Bird delay, `1.26×` RTF, 0-N contact) and **Go2 X LiDAR-only** (`0.060 m` err, `1.39 cm` near / `0.46 cm` landing RMSE, `40.0 ms` Bird delay, `1.00×` RTF, 0-N contact). Full ROS 2 suite: `35/35` PASS.
- **Plan 5 (Stage 3: rough landings & full jump policy) is done** ([plan](docs/plans/2026-11-30-plan-5-rough-landings.md), [lessons](docs/lessons/2026-12-01-plan-5-rough-landings.md), [gate report](docs/experiments/2026-11-30-plan-5-rough-baseline-gate.md)).
  - **Baseline gate:** `gap_v4` (`17.2%` / `2.2%` at `0.04` / `0.08 m` rough, `83.9%` on real `.npz` maps) and PIE (`0–5%` at `0.40–0.60 m` rough) both failed → trained `rough_v4` with calibrated `map_synthesis.py` (`config/map_synthesis_calibration.yaml`, exact `PolicyRunner` 596-float ABI).
  - **GPU & parity:** `rubble_patch_size=(1.8, 1.8)` (~5.5× fewer geoms) + `1e-6 m` cell-seam overlap unlocked `2048` envs at `20 cm` (`5.48 GB`, `45.8k steps/s`, 0 crashes; `10 cm` benchmarked 2× slower) and **`0.055 cm`** live CPU–Warp rough-landing parity.
  - **Measured 3D envelope (`config/jump_envelope.yaml`, 105 cells × 50 trials, calibrated map noise, strict 0-N):** `≥ 90%` up to `0.50 m` (`0.15/0.25 m` drops) on both `0.00 m` and `0.02 m` rough; closed Plan 2's short-gap/deep-drop OOD cells (`0.10–0.30 m` now `90–100%`).
  - **Rough walker (`walk_rough_v2`):** `10/10` waypoint gate (`0.051 m` err, `0.0047 m/s` hold) and `3/3` rough rubble/step traversal (`4 cm` `4.68 s`, `8 cm` `6.58 s`, `8 cm` step `8.06 s`).
  - **Stage 3 live `mode:=real` E2E (`stage3_real.launch.py`, `0` `/ground_truth/*` subs):** **PASS** on both **Go2 EDU** (`0.085 m` err, `1.19 cm` landing RMSE, `40 ms` delay, `1.04×` RTF, 0-N) and **Go2 X LiDAR-only** (`0.129 m` err, `0.94 cm` landing RMSE, `40 ms` delay, `1.00×` RTF, 0-N). Full suites: `112/112` training/visibility + `36/36` ROS 2 PASS.
- **Plan 6 (Stage 4: survey, planner, refusals, routes, mission) is done** ([plan](docs/plans/2026-12-03-plan-6-survey-planner-mission.md), [lessons](docs/lessons/2026-12-03-plan-6-survey-planner-mission.md), [gate report](docs/experiments/2026-12-03-plan-6-stage4-gate.md)).
  - **Two-layer fusion:** Reused `elevation_fusion_node` as both persistent `0.25 m` coarse survey map (`/bird/coarse_map`, Bird-only) and gap-anchored `0.05 m` fine map (`/fused_map`, re-anchored via `/fusion/anchor_center` snapped to `0.05 m`).
  - **Decision & mission stack (`dog_bird_planner`):** Added `SURVEY`/`JUMP_VANTAGE` in `bird_flight`, `JumpEnvelope` (`config/jump_envelope.yaml`), cliff-smear-immune `GapAnalyzer`, coarse `route_planner` (never decides jumpability from coarse map), `mission_manager` (`RouteDecision`, `active_route`, `decision_marker`), AprilTag re-lock gate in `dog_commander`, `stage4_mission.launch.py`, and `stage4.rviz`.
  - **Stage 4 live `mode:=real` E2E (`0` `/ground_truth/*` subs, `gt_quarantine_guard` alive):** **PASS** on **Go2 EDU** (`MISSION_COMPLETE`, `0.362 m` GT target err, 0-N contact, `0.99×` RTF, `1,623` coarse cells), **Go2 X LiDAR-only** (`MISSION_COMPLETE`, `0.335 m` GT target err, 0-N contact, `0.99×` RTF, `1,656` coarse cells), and **Infeasible** negative control (`MISSION_INFEASIBLE`, `0` jumps attempted, `0.98×` RTF). Full suites: `50/50` ROS 2 + `84/84` training/visibility PASS.
- **Plan 7a (Stage 5a: hardening, hardware-safety telemetry & strict-visibility gate) is done** ([plan](docs/plans/2026-12-03-plan-7a-hardening-telemetry-gate.md), [lessons](docs/lessons/2026-12-03-plan-7a-hardening-telemetry-gate.md), [gate report](docs/experiments/2026-12-03-plan-7-strict-visibility-gate.md)).
  - **Hardware-safety telemetry:** Instrumented C++ `PolicyRunner` (`eval_summary.json`) and Python `sim2sim.py` (`SafetyTelemetry`) with per-foot landing GRF (`N` & `BW`), joint torque/velocity `%`, and total mechanical power (`∑ |τ_i · ω_i|` vs Go2's `3000 W` ceiling).
  - **Hardening:** Added anti-dilation cliff-aware gate (`0.45 m`) in `elevation_fusion.cpp`, Bird-only z-datum alignment (`>= 4 cm` deadband) in `dog_commander.py`, removed the `0.35..0.48 -> 1.16` span override in `gap_analyzer.py` (continuous `takeoff_standoff_m=0.24, landing_offset_m=0.40`), generalized survey heading toward the target in `route_planner.py`, and guarded `rclpy.shutdown()`.
  - **Strict-visibility world generator:** Added `eval_world_gen.py` (rejecting any world with `landing_lidar_hits > 0` or `landing_depth_hits > 0`) and `stage5_showcase_canyon.xml` (`near_l1=520, land_l1=0, land_d435=0, bird=292`). Kept `rough_v4` after Task 1 gate proved a `+0.14 m` hurdle wall exceeds standing Go2 0-N clearance (`rough_v4`, PIE, and `rough_v5_soft` all `0%` on `+0.14 m`; `rough_v4` scores `90%` / `100%` 0-N on `drop=0.40 m, rough=0.02 m` without a hurdle wall).
  - **Live `mode:=real` verification:** **PASS** on **Go2 EDU** (`MISSION_COMPLETE`, `0.342 m` err, 0-N, `7.17 BW` GRF, `2159 W`) and **Go2 X LiDAR-only** (`MISSION_COMPLETE`, `0.298 m` err, 0-N, `3.81 BW` GRF, `2125 W`). Full suites: `52/52` ROS 2 + `87/87` training/visibility PASS.
- **Plan 7b (Stage 5b: statistical evidence suite, 3-way ablation, PIE baseline & showcase video) is done** ([plan](docs/plans/2026-12-03-plan-7b-eval-suite-showcase.md), [lessons](docs/lessons/2026-12-03-plan-7b-eval-suite-showcase.md), [evidence report](docs/experiments/2026-12-03-stage5-evidence-report.md), [media](docs/media/2026-12-03_plan-7-stage5-showcase/README.md)) — **Milestone 1 complete (all 6 stages verified in `mode:=real`)**.
  - **Split batch (`N = 100` randomized rough drop-down gaps, calibrated real-map noise):** **Fused (`rough_v4`) `81.0%`** (`81/100`, 95% CI `[72.2%, 87.5%]`, med err `4.7 cm`, med GRF `3.67 BW`, max power `2769 W < 3000 W`) vs **Bird-only `0.0%`**, **Dog-only `0.0%`**, and **`parkour_mjlab` PIE `0.0%`**. Separate `N = 10` strict 0-hit `+0.14 m` occluder-wall stress slice (`eval_world_gen.py`) confirmed `0.0%` hurdle clearance per `10-constraints-and-go2.md`.
  - **Live `mode:=real` E2E (`N = 30`, `0/30` quarantine violations, `0.988×` RTF):** **Go2 EDU (`N = 20`) `80.0%`** (`16/20`, `90.0%` 0-N, `0.294 m` err, `20/20` refused Gap A, max `2494 W`), **Go2 X LiDAR-only (`N = 10`) `60.0%`** (`6/10`, `80.0%` 0-N, `0.272 m` err, `10/10` refused Gap A, max `2518 W`), plus **`6 × 4` (24-cell) live refusal sweep** at `drop = 0.25 m` (`10` accepted, `14` refused).
  - **Showcase video, 8-cam HD reels & full suites:** Recorded `MISSION_COMPLETE` (`0.295 m` err, `0-N`, `3.13 BW`, `2319 W`, `0` GT subs) as `1.60 MB` MP4 (`$DOGBIRD_DATA/videos/dog_and_bird_milestone1_showcase.mp4`) and `831.2 KiB` (`< 1 MB`) preview GIF (`docs/media/2026-12-03_plan-7-stage5-showcase/showcase_real.gif`), plus an 8-camera synchronized `1280×720 @ 30 fps` reel pipeline (`record_showcase_reels.py`, `render_showcase_reels.py`, optional offline `render_trace_path` in `mujoco_sim_node`). Full suites: **53/53 ROS 2** + **90/90 training/telemetry/visibility** PASS.
- **Plan 8 (Stage 6: standing step-up finale, all-rough terrain & shared canyon visuals) is done** ([plan](docs/plans/2026-12-04-plan-8-step-up-rough-canyon.md), [lessons](docs/lessons/2026-12-04-plan-8-step-up-rough-canyon.md), [evidence report](docs/experiments/2026-12-04-plan-8-stage6-evidence.md), [media](docs/media/2026-12-04_plan-8-stage6-stepup/README.md)).
  - **Baseline gate & dual-skill ONNX dispatch:** `rough_v4` scored `0/160` on step-ups, `walk_rough_v2` passed `10/10` on rough plateaus. Both unified-MLP runs (`unified_z0_v2`, `unified_v3`) regressed drop-down success (`34–75%` vs `rough_v4`'s `90–100%`). Pivoted (user-approved) to dual-skill ONNX dispatch in C++ `PolicyRunner` (`rough_v4` untouched for drop-downs + `stepup_v2` for upward ledges, identical 596-float ABI, `< 2 cm` CPU–Warp parity on both; `stepup_v2` `92–100%` 0-N upright landings on `+0.15–0.20 m` rough ledges, `< 2700 W`).
  - **Planner, canyon visuals & live `mode:=real` E2E (`0` `/ground_truth/*` subs, `0.99×` RTF):** Extended `JumpEnvelope`, `route_planner`, `gap_analyzer` (pit-aware flush-riser width, `0.42 m` step-up standoff), `mission_manager` (3D target arrival), and `dog_commander` (multi-terrace z-datum). Built procedural desert canyon textures/lighting (`visual_assets.py`) and all-rough Stage 6 scenes (`stage6_rough_stepup_canyon.xml`, `stage6_stepup_refusal_canyon.xml`). Live `mode:=real` **PASS** on **Go2 EDU** (`MISSION_COMPLETE`, `2` frozen maps, `0.437 m` err, `0-N`, `4.83 BW`, `2059 W`), **Go2 X LiDAR-only** (`MISSION_COMPLETE`, `2` frozen maps, `0.425 m` err, `0-N`, `6.58 BW`, `1876 W`), and **Step-Up Refusal control** (`+0.50 m` ledge refused, `MISSION_INFEASIBLE`, `0` step-up jumps, `0-N`), plus 8-camera `1280×720 @ 30 fps` showcase reels (`$DOGBIRD_DATA/videos/stage6_reels/`) and `< 1 MB` preview GIF (`docs/media/2026-12-04_plan-8-stage6-stepup/stage6_stepup_real.gif`).
- **RunPod RTX 5090 cloud-training pipeline is ready (2026-12-05):** Added [scripts/runpod_launch.py](scripts/runpod_launch.py), [scripts/runpod_worker.sh](scripts/runpod_worker.sh), [scripts/runpod_queue.py](scripts/runpod_queue.py), [config/runpod_jobs.example.yaml](config/runpod_jobs.example.yaml), [docs/runpod-training.md](docs/runpod-training.md), `training/tests/test_runpod_scripts.py` (`13/13` PASS), and the 18 official RunPod agent skills in `.agents/skills/runpod*`. Live RTX 5090 (32 GB) smoke run on `DogBird-GO2-StandJump-Rough` (`4,096` envs) measured **`154.8k steps/s` (`0.64 s/iter`, 100 iters in 65 s)** — **3.38× faster** than local RTX 3080 (`45.8k steps/s` at `2,048` envs).
- **Plan 9 (Stage 7: RunPod burst training, run-up parkour, dynamic running & autonomous fall recovery) is done** ([plan](docs/plans/2026-12-05-plan-9-runup-parkour-and-recovery.md), [lessons](docs/lessons/2026-12-07-plan-9-runup-parkour-recovery.md), [evidence report](docs/experiments/2026-12-07-plan-9-stage7-evidence.md), [media](docs/media/2026-12-07_plan-9-stage7-runup/README.md)).
  - **Cloud infra & baseline gate:** Added `.env.runpod` auto-defaults, `cloud_gate.py` (`post_cmd` + multi-seed IQM), `$0` local 3080 pre-flight (`preflight_check.py`), and Warp/Inductor cache persistence; recorded `0/80` baseline failure gate across all 5 Stage 7 regimes. All RunPod pods and the 50 GB network volume were torn down and verified **\$0.00/mo**.
  - **Trained skills (`$DOGBIRD_DATA/logs/rsl_rl/`):** **`recover_v2`** (`100%` `30/30` self-righting, `1.30 s` mean, `2,298.5 W < 3,000 W`), **`runup_v2`** (`100%` `30/30` strict 0-N clearance across `0.90 m + 0.14 m` hurdle, `1.00 m` drop, `+0.35 m` step-up; `runup_v1_s42` `90%` at `2,709.7 W`), and **`run_v4`** (`1.44 m/s` rough running, `899.5 W`; narrow-beam traversal deferred to Plan 10 CNN+GRU).
  - **5-policy ROS 2 / C++ dispatch & live `mode:=real` E2E (`0` `/ground_truth/*` subs):** Added runway + hurdle analysis (`gap_analyzer.py`, `envelope.py`), `8.0 × 8.0 m` fine fusion map + coarse-map runway backfill, and 5-policy C++ `PolicyRunner` with proprioceptive foot-height `FALL_RECOVERY` hysteresis. Live `mode:=real` **PASS** on **Go2 EDU** (`MISSION_COMPLETE`, `0.155 m` err, `0-N`, `5.31 BW`, `1,738 W`, 8-cam `plan9_runup_reels/`) and **Go2 X LiDAR-only** (`MISSION_COMPLETE`, `0.374 m` err, `0-N`, `4.59 BW`, `2,089.6 W`, `0.99×` RTF), plus strict 0-hit `stage7_runup_canyon.xml` visibility gate and `< 1 MB` preview GIF (`850.1 KiB`). Documented real-mode Bird VIO drift on `2.2 m` run-up near-edges (`52.2 cm` near RMSE vs `0.53 cm` landing RMSE) motivating Plans 10 & 12. Full suites: **`145/145` training/visibility** + **`67/67` ROS 2** PASS.
- **Plan 10a (Stage 8a: upright run-up hurdle & rough step-up live `mode:=real` showcase) is done** ([plan](docs/plans/2026-12-07-plan-10a-live-runup-showcase.md), [lessons](docs/lessons/2026-12-07-plan-10a-live-runup-showcase.md), [evidence report](docs/experiments/2026-12-07-plan-10a-stage8a-evidence.md), [media](docs/media/2026-12-07_plan-10a-live-runup-showcase/README.md)).
  - **Upright specialists & 6-policy C++ dispatch:** Added `±10 cm` longitudinal height-map edge-shift DR (`map_synthesis.py`), `crouch_in_approach` hard termination (`base_z < 0.24 m`), `approach_base_height` (`-120.0`), `approach_flat_orientation` (`-45.0`), `hip_neutral` (`2.0`), and `mirror_loss_coeff = 0.25`. Trained **`run_v5`** (`z = 0.31–0.34 m`, upright rough runner on local RTX 3080), **`runup_clean_hurdle_v2`** (`10/10` strict 0-N on `0.90 m + 0.14 m` hurdle, `z = 0.334 m`, pitch `-9.1°`), and **`runup_clean_stepup_v1`** (`10/10` strict 0-N on `+0.38 m` rough ledge, `18/20 = 90%` at `+0.40 m`, `z = 0.362 m`, pitch `+3.4°`, `2,250 W`). Added 6th ONNX slot `runup_stepup_onnx` + calibrated uncertainty clamping (`[0.01, 0.025]`) in C++ `PolicyRunner`.
  - **Live `mode:=real` E2E (`0` `/ground_truth/*` subs, `gt_quarantine_guard` alive):** **PASS** on **Go2 EDU** (`MISSION_COMPLETE` in `71.3 s`, `0.083 m` err, `0-N` contact, `2,263.7 W < 3,000 W`) and **Go2 X LiDAR-only** (`MISSION_COMPLETE` in `71.7 s`, `0.168 m` err, `0-N` contact, `2,578.9 W < 3,000 W`), plus all 8 synchronized `1280×720 @ 30 fps` showcase reels (`$DOGBIRD_DATA/videos/stage8a_runup_reels/`) and `< 1 MB` preview GIF (`docs/media/2026-12-07_plan-10a-live-runup-showcase/stage8a_live_runup_real.gif`). Full suites: **`71/71` ROS 2** + **`113/113` non-GPU training/visibility** PASS.
- **Next up (Milestone 2 — Plans 10b–12 drafted in `docs/plans/`):**
  - **[Plan 10b (Stage 8b)](docs/plans/2026-12-05-plan-10-unified-rma-and-go2x.md):** Unified 2D CNN+GRU parkour policy via Asymmetric Teacher→Student (RMA) + multi-teacher DAgger (`0%` drop-down regression, `≥ 95%` 4-foot hold, `±10 cm` edge-shift DR, narrow beams), `0–4 kg` payload & energy-aware route planning, and Go2 X LiDAR-only E2E (`60%` → `≥ 85%`).
  - **[Plan 11 (Stage 9)](docs/plans/2026-12-05-plan-11-continuous-biomes-and-blender.md):** `4 cm` continuous eroded `<hfield>` terrain (`< 2 cm` CPU–Warp parity gate), 3 sculpted biomes (Desert Canyon, Alpine Scree, Urban Rubble + shifting debris), and offline **Blender Cycles/EEVEE** replay of `render_trace.bin`.
  - **[Plan 12 (Stage 10)](docs/plans/2026-12-05-plan-12-active-bird-chained-parkour-sim2real.md):** Active variance-minimizing/learned Bird viewpoint planning + AprilTag occlusion recovery, `±15°` banked diagonal & chained stepping-stone parkour, full sim-to-real DR (`10–30 ms` latency, `±10%` torque, `0.3–1.2` friction, `0–4 kg` payload), Milestone 2 IQM proof, and **mandatory RunPod Network Volume teardown (`$0/mo`)**.
- **Higher-tier / cloud GPUs:** Automated `1× RTX 5090 (32 GB)` workflow via `scripts/runpod_launch.py` (`runpodctl 3.1.1+`, CUDA `>= 12.8`, `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`); exports `~2–4 MB` `.onnx` policies back to the local RTX 3080 / Ryzen 5 7600 for live ROS 2 simulation and CPU sweeps.
- **Installed but unused:** Gazebo Harmonic (`gz-harmonic`). `ros-jazzy-ros-gz` is not installed and not needed.

## What the project is

A simulated Unitree Go2 EDU ("Dog") and a low-flying Skydio X2 drone ("Bird") travel to a GPS-style target coordinate:
- **The jump:** the Dog makes standing jumps across gaps onto uneven, drop-down landings its own sensors cannot see, using a height map fused from both robots (Dog: near edge via LiDAR/depth; Bird: far side and landing via cameras).
- **Refusal:** the Bird refuses gaps outside the Dog's measured jump envelope and switches between authored candidate routes.

## Stack

| Area | Choice |
| --- | --- |
| Simulation | MuJoCo, for both robots and the world (Gazebo is installed but unused) |
| Training | mjlab (MuJoCo Warp + PyTorch, RSL-RL), starting from `unitree_rl_mjlab`, in its **own Python 3.11 uv env outside ROS**. Only link to ROS is the exported ONNX policy. `parkour_mjlab` (mjlab 1.2.0 / MuJoCo 3.5.0) stays in its own `.venv` |
| Middleware | ROS 2 Jazzy, native, no Docker |
| C++ | Simulator node (physics, rendering, and ONNX policy runner *inside* the node), perception, and fusion |
| Python | Planner, mission logic, `dog_commander`, Bird flight behaviour, launch, and evaluation |
| Fusion | `elevation_mapping_cupy` first, custom `grid_map` node as fallback; `robot_localization` for Dog pose; `apriltag_ros` on Bird camera |
| Messages | Standard types (`grid_map_msgs/GridMap`, `nav_msgs/Odometry`, `nav_msgs/Path`, `sensor_msgs/*`); custom types only for `Jump` action and `RouteDecision` message in `dog_bird_interfaces` |

## Non-negotiable rules & stop points

Violating these anti-goals invalidates project results:
- **Stop points for the user:** model joint ranges wider than `config/robots/go2_edu.yaml`, or Warp and CPU MuJoCo disagreeing by more than 2 cm. **Never** loosen limits or tolerances to get past them.
- **No ground truth at run time.** True poses and terrain go only under `/ground_truth/...` for evaluation; no runtime node subscribes to it. Exceptions:
  - **Bird's own pose** is ground truth with drift noise already added, published on `/bird/odom`.
  - **Oracle mode** (`mode:=oracle`, development only): only `oracle_*` stand-in nodes may read ground truth; outputs are labelled `ORACLE` everywhere; evaluation and the showcase video must run in real mode.
- **No hardcoded terrain.** Gap geometry, take-off points, and landing targets must be measured by the robots, never authored. Only the target coordinate and candidate route waypoints are authored.
- **Actuator realism.** Go2 limits must match the real robot: hip/thigh 23.5 N·m, knee 45 N·m, velocity 30.1 / 30.1 / 15.70 rad/s, and joint ranges from Unitree's `go2_description` URDF (`thigh_front` and `thigh_rear` differ). All live in `config/robots/go2_edu.yaml`. Use Unitree's model, not MuJoCo Menagerie's.
- **Visibility rule.** From take-off, the Dog's sensors may see the near edge but must not measure the landing. Worlds failing the automatic check are rejected.
- **Test existing models first, then train.** At each stage, test the off-the-shelf candidate against written pass criteria before training/building our own ([14-delivery-stages.md](docs/specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md)). Failed baselines stay recorded.
- **Go2 X compatibility.** Design must not depend on EDU-only extras; it must work LiDAR-only.

## Conventions & hardware

- **Git merge policy:** always **squash-merge** feature/plan branches into `main` (`git merge --squash <branch>`) to keep `main` history clean and linear.
- **Pre-merge documentation gate:** before committing any squash-merge into `main`, audit and update all affected docs in the same merge: [README.md](README.md) (progress summary, stage table, run instructions, and refreshed showcase media/GIF), [AGENTS.md](AGENTS.md) (current state, date, build/test commands, and next-up plan — remove stale "not built yet" notes), [training/README.md](training/README.md) (new baselines & closed open items), the plan file's status banner, the post-plan lessons file, and the `docs/media/.../README.md` verification record (confirming `< 1 MB` media sizes).
- **Namespaces and frames:** namespace topics under `/dog/...` and `/bird/...`, and prefix TF frames (`dog/base_link`, `bird/base_link`).
- **Sim time:** `use_sim_time: true` everywhere, with `/clock` from the simulator node.
- **C++ nodes:** written as `rclcpp_components` but run as separate processes; compose only if measurements justify it.
- **Hardware:** Ryzen 5 7600, 30 GB RAM, RTX 3080 (10 GB), Pop!_OS 24.04.
- **GPU rule:** never run training and the live demo (or two trainings) at the same time; they compete for 10 GB VRAM.
- **Large data:** bags, datasets, checkpoints, and raw videos go under `$DOGBIRD_DATA` (default `~/dogbird_data`) so they can move to `sda2`, never in git.
- **Review media (git exception):** feature photos/short videos (< 1 MB) go in `docs/media/<date>_<feature>_<commit>/` as CI-artifact stand-ins, paired with a `README.md` verification record (source commit, actually run full test-suite result at branch tip, what to look for, PASS/FAIL verdict, regeneration steps). `.gitignore` allows `*.mp4` only under `docs/media/`.
