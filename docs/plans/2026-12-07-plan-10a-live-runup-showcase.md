# Plan 10a: Stage 8a — Live `mode:=real` Run-Up Parkour Hardening & 8-Camera Showcase Reels

> **Status:** Complete & Verified (2026-12-09) — Pending user squash-merge approval. See [Stage 8a Evidence Report](../experiments/2026-12-07-plan-10a-stage8a-evidence.md) and [Plan 10a Lessons](../lessons/2026-12-07-plan-10a-live-runup-showcase.md).

**Goal:** Close the ~10 cm real-mode perception/stance gap discovered at the end of Plan 9 using a **3-tier zero-waste escalation ladder** (**Tier 0: `$0` zero-training C++/ROS 2 fixes** → **Tier 1: `$0` local RTX 3080 warm-start** → **Tier 2: optional RunPod RTX 5090**) so Go2 **runs** and executes **live ROS 2 `mode:=real` run-up blind jumps** across the `0.90 m + 0.14 m` occluder hurdle and `+0.38 m` finale ledge on `stage7_runup_canyon.xml`, and capture the **8-camera `1280×720 @ 30 fps` live `mode:=real` running + run-up parkour showcase reels**:
1. **Tier 0 — Zero-Training Stand-Up Handoff & Takeoff Lock (`$0`, tried first):**
   - Add a `0.40 s` nominal upright stand-up transition (`default_jnt_pos_`) in C++ `PolicyRunner` before run-up `JUMP_HOLD` so `run_v4` smoothly rises from its `0.25 m` standstill crouch to `0.33 m` before handing off to `runup_v1_s42` / `runup_v2`.
   - Keep Phase 0.5 L1 LiDAR near-edge lock, dynamic `runup_backfill_u`, and tighter `0.05 m` run-up `takeoff_dist_tol` in `dog_commander.py` so Go2 uses the full `2.20 m` runway acceleration.
   - Test existing `runup_v1_s42` and `runup_v2` live `mode:=real` on `stage7_runup_canyon.xml` (Go2 EDU & Go2 X). **If Tier 0 passes, skip training completely and go straight to Task 4 showcase reels!**
2. **Tier 1 — Local RTX 3080 Warm-Start Fine-Tune (`$0`, fallback if Tier 0 fails):**
   - Add `±10 cm` longitudinal height-map edge-shift DR (`map_synthesis.py`), `±0.015 m` rough takeoff stone (`RunUpGapTerrainCfg`), and zero-velocity upright height shaping (`z = 0.33 m` in `DogBird-GO2-RunBeam`).
   - Warm-start fine-tune `runup_v3` (from `runup_v2`) and/or `run_v5` (from `run_v4`) locally on the **RTX 3080 (10 GB)** at `1,024–2,048` envs (`~9–12 min` per 600-iter run, `$0.00`, zero cold-boot overhead).
3. **Tier 2 — Optional RunPod RTX 5090 Burst (`~$1–2`, fallback only if Tier 1 needs `4,096–8,192` envs):**
   - Only if local RTX 3080 batch size (`1,024–2,048`) shows gradient noise on `±10 cm` shifted hurdles, run `config/runpod_plan10a_burst.yaml` on RTX 5090 with `cloud_gate.py` (`post_cmd`) and immediate auto-termination (`$0/mo`).
4. **8-Camera `1280×720 @ 30 fps` Live `mode:=real` Showcase Reels & `< 1 MB` Preview GIF:** Record a clean `MISSION_COMPLETE` live `mode:=real` run on `stage7_runup_canyon.xml` showing running locomotion, the `0.90 m + 0.14 m` run-up hurdle jump, and the `+0.38 m` rough finale ledge, rendered across all 8 synchronized cameras.

**Architecture:**
- **C++ & ROS 2 (`ros2_ws/src/dog_bird_sim/`, `dog_bird_planner/`, `dog_bird_bringup/`):** Add pre-runup upright stand-up transition in `PolicyRunner`, Phase 0.5 near-edge L1 LiDAR lock + dynamic `runup_backfill_u` + tighter `0.05 m` run-up `takeoff_dist_tol` in `dog_commander.py`, repeatable `--launch-arg` in `record_showcase_reels.py`, and update `stage7_real.launch.py` to the winning policy pair (`run_v4` / `run_v5` + `runup_v1_s42` / `runup_v2` / `runup_v3`).
- **Training (`training/`, only if Tier 1/2 triggered):** Extend `map_synthesis.py` (`edge_shift_x_range = (-0.10, 0.10)`), `RunUpGapTerrainCfg` (`takeoff_roughness = 0.015`), and `DogBird-GO2-RunBeam` (standstill upright height reward); train locally on RTX 3080 first (`train_resumable.py`), escalating to RTX 5090 only if needed.

**Tech Stack:** Local RTX 3080 (10 GB) / optional RunPod RTX 5090 (32 GB), MuJoCo 3.11.0, MuJoCo Warp / mjlab 1.6.0, PyTorch + RSL-RL 5.4.2, ONNX Runtime 1.22.0, ROS 2 Jazzy.

**Spec links:**
- [02-goals.md](../specs/2026-11-27-bird-guided-blind-jump/02-goals.md)
- [10-constraints-and-go2.md](../specs/2026-11-27-bird-guided-blind-jump/10-constraints-and-go2.md) — Real Go2 actuator limits (`23.5 / 23.5 / 45 N·m`, `3,000 W` ceiling) & Go2 X LiDAR-only compatibility
- [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md) — Test existing models first
- [Plan 9 evidence](../experiments/2026-12-07-plan-9-stage7-evidence.md) & [Plan 9 lessons](../lessons/2026-12-07-plan-9-runup-parkour-recovery.md) — Measured Bird VIO `+8 cm` far-wall drift & `run_v4` crouch root cause

**Plan series position:** Stage 8a / Plan 10a (follows Plan 9; precedes Plan 10b Unified CNN+GRU RMA & Go2 X, Plan 11 Continuous Biomes & Blender, Plan 12 Active Bird + Sim-to-Real + Cloud Teardown).

**Demo at the end of this plan:** All 8 synchronized `1280×720 @ 30 fps` live `mode:=real` showcase reels (`$DOGBIRD_DATA/videos/stage8a_runup_reels/` + `< 1 MB` `mode:=real` preview GIF) on `stage7_runup_canyon.xml` (`0` `/ground_truth/*` subscribers, `gt_quarantine_guard` active): Go2 **runs** across rough stone, locks the near edge with L1 LiDAR, executes a **live `mode:=real` 0-N run-up blind jump** over the `0.90 m + 0.14 m` occluder hurdle (`< 3,000 W`), runs across the rough lower terrace, vaults the `+0.38 m` finale ledge, and reaches the GPS target (`MISSION_COMPLETE`). Verified on both Go2 EDU and Go2 X LiDAR-only.

---

## Decisions in this plan

### Locked user decisions
1. **Plan 10 split:** Separate live `mode:=real` running + run-up hurdle showcase fixes into **Plan 10a** (this plan) before tackling the unified CNN+GRU RMA overhaul in **Plan 10b**.
2. **Zero-training & local RTX 3080 first:** Try Tier 0 (`$0` zero-training C++/ROS 2 fixes) first; if retraining is required, use the local **RTX 3080** (Tier 1, `$0`) before renting a RunPod RTX 5090 (Tier 2).
3. **Showcase reel as a dedicated task:** Recording and verifying the 8-camera `1280×720 @ 30 fps` live `mode:=real` running + run-up showcase reels is an explicit, gated task (Task 4).

### Agent-proposed defaults
1. **Pre-runup stand-up window:** `0.40 s` PD stand-up (`default_jnt_pos_`) before `JUMP_HOLD` when `use_runup_session_` is selected, so `run_v4` rises from `z = 0.25 m` to `0.33 m` without retraining.
2. **Run-up takeoff tolerance:** Tighten `takeoff_dist_tol` from `0.12 m` → `0.05 m` (relaxing to `0.08 m` after `12 s`) so Go2 gets the full `2.20 m` runway.
3. **Edge-shift DR range (Tier 1/2 only):** Uniform `±0.10 m` longitudinal shift in `map_synthesis.py` during run-up training.

---

## Global Constraints

- **Stop points:** Go2 actuator/joint limits wider than `config/robots/go2_edu.yaml`, or Warp vs CPU MuJoCo trajectory discrepancy `> 2.0 cm` on any retrained policy.
- **Ground-truth quarantine:** Zero `/ground_truth/*` subscriptions in `mode:=real`; `gt_quarantine_guard` alive.
- **Zero hardcoded terrain:** Runway length, gap width, hurdle height, and ledge rise measured solely from `/bird/coarse_map` and `/fused_map`.
- **Visibility rule:** `test_stage7_runup_canyon_visibility` asserts `0` Dog L1 LiDAR and `0` D435i hits on both blind landings.
- **Cloud cost hygiene:** If Tier 2 (5090) is ever invoked, auto-terminate pod immediately and verify `$0/mo` when done.
- **Git workflow:** Feature branch `plan-10a/live-runup-showcase`, squash-merged into `main` after pre-merge documentation gate.

---

## Review Focus

1. **Pre-runup stand-up transition safety:** Ensuring the `0.40 s` stand-up phase in C++ `PolicyRunner` resets `last_action_`, stays within Go2 torque/power limits, and never affects standing drop-down/step-up jumps.
   - *Pinned by:* `ros2_ws/src/dog_bird_sim/test/test_policy_runner_recovery.cpp` (extended with stand-up handoff test).
2. **Dynamic runway backfill safety:** Ensuring `runup_backfill_u` in `dog_commander.py` never smears coarse cells into the chasm pit on short (`1.60 m`) or long (`2.20 m`) runways.
   - *Pinned by:* `ros2_ws/src/dog_bird_planner/test/test_runup_planner.py::test_dynamic_runup_backfill_never_smears_pit`.
3. **Height-map edge-shift DR parity (if Tier 1/2 triggered):** Ensuring `±10 cm` longitudinal shift is applied only during training synthesis and preserves the exact 596-float ABI + `scan_center` `z = 0.0`.
   - *Pinned by:* `training/tests/test_map_synthesis.py::test_edge_shift_dr_preserves_abi_and_bounds`.
4. **Live `mode:=real` showcase integrity:** Confirming `0` quarantine violations, `MISSION_COMPLETE`, `no_fc=True`, `< 3,000 W`, and all 8 `1280×720 @ 30 fps` MP4 reels generated.

---

## Tasks

### Task 1 (Tier 0 — `$0` Zero-Training Gate): C++ Upright Stand-Up Handoff & Tighter Run-Up Takeoff Lock

Per `14-delivery-stages.md`, test existing policies (`run_v4`, `runup_v1_s42`, `runup_v2`) with clean C++/ROS 2 fixes before doing any retraining.

**Files:**
- Modify: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/policy_runner.hpp` & `src/policy_runner.cpp` (`0.40 s` pre-runup upright stand-up hold to `default_jnt_pos_`)
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/dog_commander.py` (Phase 0.5 L1 LiDAR near-edge lock, dynamic `runup_backfill_u`, tighter `0.05 m` run-up `takeoff_dist_tol`)
- Modify: `ros2_ws/src/dog_bird_bringup/scripts/record_showcase_reels.py` (repeatable `--launch-arg`, clean log handle close)
- Test: `ros2_ws/src/dog_bird_planner/test/test_runup_planner.py`, `ros2_ws/src/dog_bird_sim/test/test_policy_runner_recovery.cpp`

**Interfaces:**
- Consumes: existing `run_v4`, `runup_v1_s42`, `runup_v2`, `stepup_v2`, `recover_v2`.
- Produces: Tier 0 live `mode:=real` gate result on `stage7_runup_canyon.xml` (Go2 EDU & Go2 X).

**Steps:**
- [ ] Add unit tests for `test_dynamic_runup_backfill_never_smears_pit` and C++ pre-runup upright stand-up hold.
- [ ] Implement `0.40 s` pre-runup stand-up hold in `PolicyRunner` and tighten run-up `takeoff_dist_tol` (`0.05 m`, relaxing to `0.08 m` after `12 s`) in `dog_commander.py`.
- [ ] Run `colcon build && colcon test && colcon test-result --verbose`.
- [ ] Test live `mode:=real` on `stage7_runup_canyon.xml` (`stage7_real.launch.py`) with `run_v4` + `runup_v1_s42` and `run_v4` + `runup_v2`.
- [ ] **Decision Gate:** If Tier 0 achieves clean `MISSION_COMPLETE` (`0-N`, `< 3,000 W`, `0` GT subs) on Go2 EDU & Go2 X, mark Task 2 & Task 3 as `skipped` and jump directly to **Task 4**!
- [ ] Commit: `feat(ros2): add pre-runup upright stand-up handoff and L1 near-edge lock`.

### Task 2 (Tier 1 — `$0` Local RTX 3080 Fallback, Only If Tier 0 Fails): `runup_v3` (`±10 cm` Edge-Shift DR + Rough Takeoff)

**Files:**
- Modify: `training/dogbird_training/map_synthesis.py` (`edge_shift_x_range = (-0.10, 0.10)`)
- Modify: `training/dogbird_training/terrains.py` (`takeoff_roughness = 0.015` in `RunUpGapTerrainCfg`)
- Modify: `training/dogbird_training/tasks/runup_parkour.py`
- Modify: `training/tests/test_map_synthesis.py` & `training/tests/test_runup_parity.py`

**Interfaces:**
- Produces: `$DOGBIRD_DATA/logs/rsl_rl/go2_runup_parkour/runup_v3/*/policy.onnx` (exact 596-float ABI).

**Steps:**
- [ ] Write failing unit tests for `edge_shift_x_range` DR (`test_map_synthesis.py`) and rough takeoff (`test_terrains.py`).
- [ ] Implement `±10 cm` edge-shift DR and `±0.015 m` rough takeoff in `RunUpGapTerrainCfg`.
- [ ] Warm-start fine-tune `runup_v3` from `runup_v2` locally on **RTX 3080** (`train_resumable.py`, `1,024–2,048` envs, `600` iters, `~10 min`, `$0`). Escalate to Tier 2 (RunPod RTX 5090, `4,096` envs) ONLY if local 3080 batch size fails to converge `≥ 90%` under `±10 cm` shifted hurdles.
- [ ] Verify `< 2.0 cm` CPU–Warp parity and `< 3,000 W` power ceiling (`cd training && uv run python -m pytest tests/test_runup_parity.py tests/test_map_synthesis.py -v`).
- [ ] Commit: `feat(training): add ±10 cm edge-shift DR and rough takeoff for runup_v3`.

### Task 3 (Live `mode:=real` Verification on Go2 EDU + Go2 X)

**Files:**
- Modify: `ros2_ws/src/dog_bird_bringup/launch/stage7_real.launch.py` (wire winning policy pair)

**Steps:**
- [ ] Verify live `mode:=real` `MISSION_COMPLETE` (`0` `/ground_truth/*` subs, `gt_quarantine_guard` active, `0-N` contact, `< 3,000 W`, `≥ 0.95×` RTF) on `stage7_runup_canyon.xml` for **both Go2 EDU (`enable_dog_depth:=true`) and Go2 X LiDAR-only (`enable_dog_depth:=false`)**.
- [ ] Commit: `chore(bringup): lock verified Stage 8a run-up policies in stage7_real.launch.py`.

### Task 4: Record 8-Camera `1280×720 @ 30 fps` Live `mode:=real` Running & Run-Up Showcase Reels + Pre-Merge Gate

**Files:**
- Create: `docs/experiments/2026-12-07-plan-10a-stage8a-evidence.md`
- Create: `docs/media/2026-12-07_plan-10a-live-runup-showcase/README.md` + `< 1 MB` `mode:=real` preview GIF
- Create: `docs/lessons/2026-12-07-plan-10a-live-runup-showcase.md`
- Modify: `README.md`, `AGENTS.md`, `training/README.md`, `docs/plans/2026-12-07-plan-10a-live-runup-showcase.md`

**Interfaces:**
- Produces: 8 synchronized `1280×720 @ 30 fps` MP4 reels in `$DOGBIRD_DATA/videos/stage8a_runup_reels/` (and git-ignored `./plan10a_runup_reels/`) + `< 1 MB` live `mode:=real` preview GIF committed under `docs/media/`.

**Steps:**
- [ ] Run `record_showcase_reels.py` on `stage7_runup_canyon.xml` with `stage7_real.launch.py` (`--target-x 10.20 --target-y 0.0`) and confirm `MISSION_COMPLETE`, `no_fc=True`, `< 3,000 W`, `qviols=0`, and all 8 `1280×720 @ 30 fps` MP4 reels rendered.
- [ ] Extract a `< 1 MB` live `mode:=real` preview GIF (`stage8a_live_runup_real.gif`) showing running locomotion + the `0.90 m + 0.14 m` run-up hurdle jump + `+0.38 m` finale ledge, and verify `< 1 MB` file size.
- [ ] Run full training (`uv run python -m pytest -v`) and ROS 2 (`colcon test`) suites + fresh-eyes `research` subagent review on `git diff main..HEAD`.
- [ ] Write evidence & lessons docs, update `README.md` (with the new live `mode:=real` running/run-up GIF), `AGENTS.md`, `training/README.md`, and Plan 10a status banner.
- [ ] Present final summary and wait for user approval before `git merge --squash plan-10a/live-runup-showcase` into `main`.
