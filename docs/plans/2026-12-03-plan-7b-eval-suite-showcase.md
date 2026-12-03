# Plan 7b: Stage 5b — Statistical Evidence Suite, Ablations & Polished Showcase Video

> **Status:** Executed, reviewed, and squash-merged into `main` (2026-12-03).
> **Target repo path:** `docs/plans/2026-12-03-plan-7b-eval-suite-showcase.md`
> **Branch (on execution):** `plan-7b/eval-suite-showcase` (squash-merged into `main` after Milestone 1 final doc gate)
> **Plan series position:** Plan 7b of 7 — **Stage 5b ("Proof")**, completing Milestone 1 on top of the frozen, hardened stack from [Plan 7a](2026-12-03-plan-7a-hardening-telemetry-gate.md).
> **Tech Stack:** Python 3.11 `uv` (`training/` CPU MuJoCo ONNX batch eval & Matplotlib plots, `parkour_mjlab` `.venv` PIE baseline with `MUJOCO_GL=egl`), Python 3.12 (ROS 2 Jazzy `dog_bird_bringup` live `mode:=real` E2E batch runner & showcase video recorder, `ffmpeg`).
> **Spec links:** [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md) · [01-intent-and-scene.md](../specs/2026-11-27-bird-guided-blind-jump/01-intent-and-scene.md) · [02-goals.md](../specs/2026-11-27-bird-guided-blind-jump/02-goals.md) · [09-world-and-knowledge.md](../specs/2026-11-27-bird-guided-blind-jump/09-world-and-knowledge.md) · [10-constraints-and-go2.md](../specs/2026-11-27-bird-guided-blind-jump/10-constraints-and-go2.md) · [13-sensors.md](../specs/2026-11-27-bird-guided-blind-jump/13-sensors.md)
> **Prior lessons & gates:** [Plan 5 lessons](../lessons/2026-12-01-plan-5-rough-landings.md) · [Plan 6 lessons](../lessons/2026-12-03-plan-6-survey-planner-mission.md) · [Plan 7a lessons](../lessons/2026-12-03-plan-7a-hardening-telemetry-gate.md) · [Plan 7a Strict-Visibility Gate](../experiments/2026-12-03-plan-7-strict-visibility-gate.md)

## Goal Description

Plan 7b runs the complete Milestone 1 statistical proof and records the polished showcase video against the **frozen, hardened `main` commit from Plan 7a (`43c4deb`)** — zero core runtime changes mixed into evaluation:

1. **Task 1 — Split Large-Batch Evaluation (`N = 100`), 3-Way Map Ablation, PIE Baseline & Strict-Occluder Stress Slice:** Measure real fused-map perception/fusion RMSE against ground truth, then run `N = 100` randomized rough drop-down gaps (`gap_width ∈ [0.30, 0.50] m`, `drop ∈ [0.15, 0.25] m`, `roughness ∈ [0.00, 0.02] m`, `approach_yaw_deg ∈ [-20°, +20°]`, `x_near_jitter ∈ [-0.04, +0.04] m`, `occluder_lip_z_top = None`) comparing **Fused**, **Bird-only** (Dog near-edge cells blanked), **Dog-only** (Bird far-side/landing cells blanked — testing the blind-landing claim directly), and **`parkour_mjlab` PIE** (existing baseline per `14-delivery-stages.md`), with full Go2 hardware-safety telemetry (`GRF`, torque `%`, velocity `%`, mechanical power `W`). Separately run a compact `N = 10` strict 0-hit `+0.14 m` occluder-wall stress slice (via Plan 7a's `eval_world_gen.py`) so the physical Go2 D435i-mount vs. hurdle-clearance trade-off is documented cleanly alongside the jumpable results.
2. **Task 2 — Full-Pipeline `mode:=real` E2E Batch (`N = 30`), Go2 X LiDAR-Only & Refusal Curve:** Run 30 full live ROS 2 + MuJoCo `mode:=real` episodes (`20` Go2 EDU + `10` Go2 X LiDAR-only, `gt_quarantine_guard` active, `0` `/ground_truth/*` runtime subs, harness refuses `mode:=oracle`) across randomized jumpable canyon worlds (`build_stage4_mission_scene.py`, `gap_a = 0.80 m` refused, `gap_b ∈ [0.35, 0.50] m`, `drop ∈ [0.15, 0.25] m`, `roughness ∈ [0.00, 0.02] m`, `occluder_lip_z_top = None`) plus a `6 × 4` envelope-edge refusal sweep at `drop = 0.25 m` (exiting each cell on first `RouteDecision`).
3. **Task 3 — Evidence Report & Publication-Ready Figures:** Aggregate all split + E2E CSVs into `docs/experiments/2026-12-03-stage5-evidence-report.md` with publication-ready plots (`ablation_bar.png`, `refusal_curve.png`, `hardware_safety.png` showing median/p95/max GRF & power) and an explicit section on the Plan 7a strict-occluder physical trade-off (`10-constraints-and-go2.md`).
4. **Task 4 — Polished `mode:=real` Showcase Video & Milestone 1 Final Doc Gate:** Record the high-resolution `mode:=real` showcase video (`$DOGBIRD_DATA/videos/dog_and_bird_milestone1_showcase.mp4`) and `< 1 MB` web-ready preview GIF (`docs/media/2026-12-03_plan-7-stage5-showcase/showcase_real.gif`) on the verified jumpable `stage4_mission_canyon.xml` (keeping `stage5_showcase_canyon.xml` as the strict 0-hit visibility verification scene), run full regression suites, complete fresh-eyes review, and finalize all Milestone 1 docs (`README.md` all 6 stages ✅, `AGENTS.md`, `training/README.md`, `docs/lessons/`).

### Demo at the end of this plan

In strict **`mode:=real`** (`0` `/ground_truth/*` runtime subscribers, `gt_quarantine_guard` active, zero hardcoded terrain):
- **Polished showcase video** on the Plan 7a-verified `stage4_mission_canyon.xml`: opening survey → refuse Gap A (`0.80 m`) → safe detour → rough drop-down jump over Gap B (`0.45 m / 0.25 m / 0.02 m` rubble, 0-N contact) → reach GPS target (`≤ 1.0 m`), with side-by-side Bird RGB, Dog RGB, source-colored fused map, live `RouteDecision` captions, and hardware-safety HUD (`GRF`, `W`).
- **Complete Milestone 1 evidence package** (`docs/experiments/2026-12-03-stage5-evidence-report.md`): `N = 100` split batch + `N = 30` full-pipeline E2E batch + 3-way ablation (`Fused` >> `Bird-only` >> `Dog-only`) + Go2 X LiDAR-only + PIE baseline + envelope-edge refusal curve + Go2 limb GRF / torque / velocity / power safety margins + honest strict-occluder trade-off reporting.

---

## Decisions in This Plan

**User decisions (locked from specs & prior sessions):**
- **Real-mode-only evidence & showcase (`14-delivery-stages.md`):** Both `eval_stage5_split.py` and `eval_stage5_e2e_batch.py` refuse to run if `mode != "real"`; every reported number and the showcase video come strictly from `mode:=real` with `0` `/ground_truth/*` runtime subscribers.
- **Required evidence components (`01-intent-and-scene.md`):** Large split batch + ~30 full-pipeline E2E runs + 3-way map ablation (`Fused` / `Bird-only` / `Dog-only`) + Go2 X LiDAR-only run + `parkour_mjlab` PIE comparison baseline + envelope-edge refusal behaviour + Go2 hardware-safety telemetry (GRF, torque/velocity %, power vs `3000 W`).

> [!IMPORTANT]
> **Key adjustment from Plan 7a execution (please confirm or overrule before execution):**
> Plan 7a Task 1 ([gate report](../experiments/2026-12-03-plan-7-strict-visibility-gate.md)) proved that achieving literal `0` D435i hits at the `0.30 m` standing take-off pose requires a `+0.14 m` far-side vertical wall (`0.54 m` above the landing), on which **`rough_v4`, `PIE`, and `rough_v5_soft` all score `0.0%` (`100% failure_contact`)**; furthermore, `stage5_showcase_canyon.xml` (`gap_b = 0.45 m, drop = 0.40 m, roughness = 0.02 m, lip = +0.14 m`) is also outside `config/jump_envelope.yaml` (`max_gap = 0.20 m` at `drop = 0.40 m, rough = 0.02 m` → planner refuses Gap B).
>
> **Agent-proposed defaults:**
> 1. **Two-regime evaluation (honest reporting, zero loosened checks):** Run the primary `N = 100` split batch (3-way ablation + PIE) and `N = 30` live `mode:=real` E2E batch (`20` Go2 EDU + `10` Go2 X LiDAR-only) on randomized jumpable rough drop-down worlds (`occluder_lip_z_top = None`, `gap ∈ [0.30, 0.50] m`, `drop ∈ [0.15, 0.25] m`, `roughness ∈ [0.00, 0.02] m`, randomized yaw & `x_near_jitter`), where `dog_only` explicitly blanks Bird's landing cells to test the blind-landing claim; **separately** run an `N = 10` strict 0-hit `+0.14 m` occluder-wall stress slice via `eval_world_gen.py` and document the Go2 head-D435i vs. hurdle-clearance trade-off honestly per `10-constraints-and-go2.md`.
> 2. **Showcase scene:** Record the polished `mode:=real` showcase video on **`stage4_mission_canyon.xml`** (verified PASS in Plan 7a Task 4 on both Go2 EDU and Go2 X: `0.298–0.342 m` err, 0-N contact, `3.81–7.17 BW`, `2125–2159 W`), while keeping `stage5_showcase_canyon.xml` unchanged as the strict 0-hit visibility verification scene pinned by `test_stage5_showcase_scene_passes_strict_zero_hit_visibility`.
> 3. **Refusal sweep:** Run the `6 × 4` envelope-edge refusal sweep at `drop = 0.25 m` across `gap_width ∈ {0.20, 0.35, 0.45, 0.50, 0.55, 0.80} m` × `roughness ∈ {0.00, 0.02, 0.04, 0.06} m` (capturing both the `rough = 0.00/0.02` transition at `0.50 m` and the `rough = 0.04` transition at `0.20 m`), exiting each cell as soon as `/mission/decision` (`RouteDecision`) is published (~10–15 min total).
> 4. **Video output storage:** Full-resolution `.mp4` (`1080p` / `720p`) goes to `$DOGBIRD_DATA/videos/dog_and_bird_milestone1_showcase.mp4` (never in git); a `< 1 MB` web-ready preview GIF + verification record goes into `docs/media/2026-12-03_plan-7-stage5-showcase/` and is embedded in `README.md`.
> 5. **No runtime code edits in Plan 7b:** Keep `eval_world_gen.py` and the entire frozen Plan 7a runtime stack untouched. If Plan 7b uncovers a genuine runtime bug in the frozen Plan 7a stack, stop and log it cleanly rather than silently patching physics/perception mid-evaluation.

---

## Global Constraints & Review Focus

### Global Constraints (from `AGENTS.md`)
- **No ground truth at run time & no oracle evidence:** Every evaluation run and showcase recording runs strictly in `mode:=real` with `gt_quarantine_guard` (`abort_on_violation:=True`, `0` `/ground_truth/*` runtime subscribers). Evaluation harnesses exit non-zero if passed `mode:=oracle`.
- **PIE environment isolation:** `parkour_mjlab` runs strictly inside `training/third_party/parkour_mjlab/.venv` with `MUJOCO_GL=egl`, exchanging only plain MJCF scenes and CSVs.
- **GPU rule:** Never run two EGL/Warp workloads simultaneously on the RTX 3080 (10 GB).
- **Data hygiene:** Raw `.mp4` videos and eval CSVs/JSONs live under `$DOGBIRD_DATA` (never in git); only plots (`< 200 KB` each) and the `< 1 MB` preview GIF + `README.md` verification record go into `docs/media/`.

### Review Focus (concrete failure modes pinned by tests)
1. **Oracle mode sneaking into split or E2E evaluation:** Both harnesses must reject `mode:=oracle` mechanically before running any sim/ROS process. **Pinned by:** `test_stage5_eval.py::test_eval_harness_refuses_oracle_mode` and `test_gt_quarantine.py::test_e2e_batch_harness_refuses_oracle_mode`.
2. **Broken 3-way ablation masking:** Failing to blank Dog near-edge cells (`bird_only`) or Bird far-side/landing cells (`dog_only`) to unknown `(1.0, 1.0)` would invalidate the core ablation claim. **Pinned by:** `test_stage5_eval.py::test_ablation_masking_blanks_dog_or_bird_cells`.
3. **Jumpable vs. strict-occluder world mix-up:** Passing `+0.14 m` hurdle-wall worlds into the primary jumpable batch would collapse all policies to `0%` (`failure_contact`), whereas skipping the strict-occluder stress slice would hide the Plan 7a D435i trade-off. **Pinned by:** `test_stage5_eval.py::test_world_sampling_bounds_within_jumpable_envelope` + untouched `test_visibility_rule.py::test_eval_world_gen_rejects_unoccluded_worlds`.
4. **Unreproducible or hand-edited report numbers:** Every number in the evidence report must come directly from the saved `$DOGBIRD_DATA/eval/stage5_{split,e2e}/` CSVs/JSONs. **Pinned by:** `plot_stage5_evidence.py` summary generation + verification check.

---

## Architecture Overview

```mermaid
flowchart LR
  subgraph FROZEN["Frozen Plan 7a Stack (main @ 43c4deb)"]
    WGEN["build_stage2_scene / build_stage4_mission_scene<br/>+ eval_world_gen.py (strict 0-hit stress slice)"]
    SHOW["stage4_mission_canyon.xml<br/>Verified jumpable live showcase scene"]
    TEL["SafetyTelemetry (C++ & Python)<br/>peak_foot_grf_{n,bw}, torque/vel %, power_w"]
  end

  subgraph EVAL["Tasks 1-3: Evidence Suite (mode:=real ONLY)"]
    SPLIT["eval_stage5_split.py (N=100 + N=10 occ)<br/>Fused | Bird-only | Dog-only | PIE"]
    E2E["eval_stage5_e2e_batch.py (N=30)<br/>20 Go2 EDU + 10 Go2 X + 6x4 Refusal"]
    PLOT["plot_stage5_evidence.py<br/>ablation_bar / refusal_curve / hardware_safety"]
    REP["docs/experiments/2026-12-03-stage5-evidence-report.md"]
    WGEN --> SPLIT --> PLOT --> REP
    WGEN --> E2E --> PLOT
    TEL --> SPLIT
    TEL --> E2E
  end

  subgraph MEDIA["Task 4: Showcase Video & Milestone 1 Closure"]
    REC["record_stage5_showcase.py<br/>1080p MP4 ($DOGBIRD_DATA/videos/)<br/>+ <1 MB preview GIF (docs/media/)"]
    DOCS["README.md (6/6 stages ✅) + AGENTS.md + lessons"]
    SHOW --> REC --> DOCS
    REP --> DOCS
  end
```

---

## Tasks

### Task 1: Split Large-Batch Evaluation (`N = 100`), 3-Way Map Ablation, PIE Baseline & Strict-Occluder Stress Slice

**Goal:** Run the large split evaluation (`01-intent-and-scene.md`) over `N = 100` randomized rough drop-down gaps (plus an `N = 10` strict 0-hit `+0.14 m` occluder-wall stress slice): summarize measured real-map fusion RMSE against ground truth, then compare **Fused**, **Bird-only**, **Dog-only**, and **`parkour_mjlab` PIE** (the existing baseline from `14-delivery-stages.md`) with full Go2 `SafetyTelemetry`.

- **Files:**
  - Create: `training/scripts/eval_stage5_split.py`
  - Create: `training/tests/test_stage5_eval.py`
- **Interfaces:**
  - Consumes: `build_stage2_scene.py` (randomized jumpable worlds: `gap_width ∈ [0.30, 0.50] m`, `drop ∈ [0.15, 0.25] m`, `roughness ∈ [0.00, 0.02] m`, `approach_yaw_deg ∈ [-20°, +20°]`, `x_near_jitter ∈ [-0.04, +0.04] m`, `occluder_lip_z_top = None`), `eval_world_gen.py` (`N = 10` strict 0-hit `occluder_lip_z_top = +0.14 m` stress slice), `CpuJumpRunner` + `SafetyTelemetry` (`sim2sim.py`: `peak_foot_grf_n`, `peak_foot_grf_bw`, `peak_torque_pct`, `peak_vel_pct`, `peak_power_w`), calibrated map noise (`config/map_synthesis_calibration.yaml` + `$DOGBIRD_DATA/real_maps/` RMSE summary), `parkour_mjlab` PIE (`training/third_party/parkour_mjlab/.venv`, `MUJOCO_GL=egl`)
  - CLI: `uv run python scripts/eval_stage5_split.py --mode real --num-worlds 100 --num-occluded-stress 10 --out-dir $DOGBIRD_DATA/eval/stage5_split`
  - Refuses `--mode oracle` (exits non-zero immediately).
  - Produces: `$DOGBIRD_DATA/eval/stage5_split/{ablation_results.csv, pie_results.csv, occluded_stress_results.csv, summary.json}` with per-trial success, 0-N contact, landing error, and `SafetyTelemetry` (`peak_foot_grf_n`, `peak_foot_grf_bw`, `peak_torque_pct`, `peak_vel_pct`, `peak_power_w`).
- **Steps:**
  - [x] Write failing unit tests `test_eval_harness_refuses_oracle_mode`, `test_ablation_masking_blanks_dog_or_bird_cells`, and `test_world_sampling_bounds_within_jumpable_envelope` in `training/tests/test_stage5_eval.py`.
  - [x] Implement `eval_stage5_split.py` supporting the 3 map modes (`fused`, `bird_only` where Dog's near-edge cells are blanked to unknown `(1.0, 1.0)`, `dog_only` where Bird's far-side/landing cells are blanked to unknown `(1.0, 1.0)`), plus real-map fusion RMSE aggregation and the `N = 10` strict-occluder stress slice.
  - [x] Run `N = 100` randomized jumpable worlds for `fused`, `bird_only`, `dog_only`, and `parkour_mjlab` PIE (in `training/third_party/parkour_mjlab/.venv` with `MUJOCO_GL=egl`), plus the `N = 10` strict 0-hit occluded stress slice.
- **Verification:**
  ```bash
  cd training && uv run python -m pytest tests/test_stage5_eval.py -v
  ```
- **Commit:** `feat(eval): add Stage 5 split batch harness, 3-way map ablation, and PIE comparison`

---

### Task 2: Full-Pipeline `mode:=real` E2E Batch (`N = 30`), Go2 X LiDAR-Only & Refusal Curve

**Goal:** Confirm the split numbers hold across the entire live ROS 2 + MuJoCo + EKF + fusion + planner stack (`N = 30` full `mode:=real` episodes), including Go2 X LiDAR-only runs and an envelope-edge refusal sweep at `drop = 0.25 m`.

- **Files:**
  - Create: `ros2_ws/src/dog_bird_bringup/scripts/eval_stage5_e2e_batch.py`
  - Test: `ros2_ws/src/dog_bird_bringup/test/test_gt_quarantine.py` (add `test_e2e_batch_harness_refuses_oracle_mode`)
- **Interfaces:**
  - Consumes: `build_stage4_mission_scene.py` (`gap_a = 0.80 m` refused, `gap_b ∈ [0.35, 0.50] m`, `drop ∈ [0.15, 0.25] m`, `roughness ∈ [0.00, 0.02] m`, `occluder_lip_z_top = None`, randomized rubble seed), `stage4_mission.launch.py` (`mode:=real`, `scene_xml:=...`, `enable_dog_depth:=true|false`, `eval_summary_path:=...`, `record_maps:=true`), `gt_quarantine_guard`, `eval_summary.json` (`sim_time`, `final_dog_xyz`, `had_failure_contact`, `peak_foot_grf_n`, `peak_foot_grf_bw`, `peak_torque_pct`, `peak_vel_pct`, `peak_power_w`), `/mission/decision` (`RouteDecision`)
  - CLI: `python3 ros2_ws/src/dog_bird_bringup/scripts/eval_stage5_e2e_batch.py --mode real --num-edu 20 --num-go2x 10 --out-dir $DOGBIRD_DATA/eval/stage5_e2e`
  - Produces: `$DOGBIRD_DATA/eval/stage5_e2e/{e2e_results.csv, refusal_curve.csv, summary.json}`
- **Steps:**
  - [x] Write failing test `test_e2e_batch_harness_refuses_oracle_mode` confirming `eval_stage5_e2e_batch.py --mode oracle` exits non-zero without launching ROS.
  - [x] Implement `eval_stage5_e2e_batch.py` (runs randomized jumpable canyon worlds in `mode:=real` with `gt_quarantine_guard` active, `0` `/ground_truth/*` runtime subs, collecting `eval_summary.json` including `SafetyTelemetry`, `RouteDecision`, fusion RMSE, Bird delay, and RTF; refusal-sweep mode exits each cell cleanly once `/mission/decision` is received for the gap).
  - [x] Execute:
    - **20 Go2 EDU** (`enable_dog_depth:=true`) + **10 Go2 X LiDAR-only** (`enable_dog_depth:=false`) full-pipeline `mode:=real` randomized gap runs (`N = 30` total).
    - **Envelope-edge refusal sweep** at `drop = 0.25 m` across `gap_width ∈ {0.20, 0.35, 0.45, 0.50, 0.55, 0.80} m` × `roughness ∈ {0.00, 0.02, 0.04, 0.06} m` (24 cells, early-exit on `RouteDecision`).
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon test --packages-select dog_bird_bringup && colcon test-result --verbose
  ```
- **Commit:** `feat(eval): add Stage 5 30-run mode:=real E2E batch and envelope-edge refusal sweep`

---

### Task 3: Stage 5 Evidence Report & Publication-Ready Plots

**Goal:** Aggregate all Stage 5 split and E2E measurements into `docs/experiments/2026-12-03-stage5-evidence-report.md` with clean figures.

- **Files:**
  - Create: `training/scripts/plot_stage5_evidence.py`
  - Create: `docs/experiments/2026-12-03-stage5-evidence-report.md`
  - Create: `docs/media/2026-12-03_plan-7-stage5-showcase/{ablation_bar.png, refusal_curve.png, hardware_safety.png}`
- **Interfaces:**
  - Consumes: `$DOGBIRD_DATA/eval/stage5_split/*.{csv,json}`, `$DOGBIRD_DATA/eval/stage5_e2e/*.{csv,json}`, `config/jump_envelope.yaml`, `config/robots/go2_edu.yaml`
  - Produces: 3 publication-ready PNGs (`< 200 KB` each) and `docs/experiments/2026-12-03-stage5-evidence-report.md`
- **Steps:**
  - [x] Implement `plot_stage5_evidence.py` reading `$DOGBIRD_DATA/eval/stage5_{split,e2e}/` CSVs and generating:
    1. `ablation_bar.png`: `Fused` vs `Bird-only` vs `Dog-only` vs `PIE` success rates (`N = 100` split + `N = 30` E2E + Go2 X).
    2. `refusal_curve.png`: Planner jump-acceptance vs refusal rate across gap width & roughness at `drop = 0.25 m` overlaid on `config/jump_envelope.yaml`.
    3. `hardware_safety.png`: Go2 per-foot landing GRF (`N` & `BW` — median, p95, and max, noting 5 ms rigid-box single-substep spikes), joint torque/velocity `%`, and peak mechanical power (`W` vs `3000 W` ceiling) across split & live E2E runs.
  - [x] Write `docs/experiments/2026-12-03-stage5-evidence-report.md` with complete tables, Wilson 95% confidence intervals, failure-mode breakdown, Go2 hardware-safety verdict, and an explicit section on the Plan 7a strict-occluder `+0.14 m` wall physical trade-off (`10-constraints-and-go2.md`).
- **Verification:**
  - Confirm all plots render cleanly (`< 200 KB` each) and every number in the report matches the raw CSVs.
- **Commit:** `docs(eval): add Stage 5 Milestone 1 evidence report and plots`

---

### Task 4: Polished `mode:=real` Showcase Video, Full Test Suites, Review & Milestone 1 Final Doc Gate

**Goal:** Record the final polished `mode:=real` showcase video on the Plan 7a-verified `stage4_mission_canyon.xml`, run full regression suites, complete fresh-eyes review, and finalize all Milestone 1 docs.

- **Files:**
  - Create: `ros2_ws/src/dog_bird_bringup/scripts/record_stage5_showcase.py`
  - Create: `docs/media/2026-12-03_plan-7-stage5-showcase/showcase_real.gif` (`< 1 MB`)
  - Create: `docs/media/2026-12-03_plan-7-stage5-showcase/README.md`
  - Create: `docs/lessons/2026-12-03-plan-7b-eval-suite-showcase.md`
  - Modify: `README.md`, `AGENTS.md`, `training/README.md`, `docs/plans/2026-12-03-plan-7b-eval-suite-showcase.md`
- **Interfaces:**
  - Consumes: `stage4_mission_canyon.xml` launched via `stage4_mission.launch.py` (`mode:=real`), `/bird/camera/image_raw`, `/dog/camera/image_raw`, `/fused_map`, `/mission/decision`, `eval_summary.json` (with `SafetyTelemetry`)
  - Produces: `$DOGBIRD_DATA/videos/dog_and_bird_milestone1_showcase.mp4` (`1080p`/`720p`) and `docs/media/2026-12-03_plan-7-stage5-showcase/showcase_real.gif` (`< 1 MB`)
- **Steps:**
  - [x] Implement `record_stage5_showcase.py` capturing high-resolution MP4 (`$DOGBIRD_DATA/videos/dog_and_bird_milestone1_showcase.mp4`) and `< 1 MB` preview GIF (`docs/media/2026-12-03_plan-7-stage5-showcase/showcase_real.gif`) of the full `mode:=real` mission on `stage4_mission_canyon.xml` (`0` GT subs, side-by-side Bird RGB + Dog RGB + source-colored fused map + live `RouteDecision` & hardware-safety HUD showing `GRF` and `W` from `eval_summary.json`).
  - [x] Run full regression suites (`colcon test` across all 5 ROS 2 packages + `uv run python -m pytest -v -m "not gpu"` in `training/`).
  - [x] Run fresh-eyes subagent review on `git diff main..HEAD` and resolve all critical/important findings.
  - [x] Complete Milestone 1 pre-merge doc gate: update `README.md` (all 6 stages ✅, final showcase GIF, evidence summary table), `AGENTS.md`, `training/README.md`, `docs/lessons/2026-12-03-plan-7b-eval-suite-showcase.md`, and wait for explicit manual approval before squash-merging into `main`.
- **Verification:**
  ```bash
  source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon test && colcon test-result --verbose
  cd training && uv run python -m pytest -v -m "not gpu"
  ls -lh docs/media/2026-12-03_plan-7-stage5-showcase/
  ```
- **Commit:** `feat(stage5b): add polished mode:=real showcase video, media, and Milestone 1 final docs`
