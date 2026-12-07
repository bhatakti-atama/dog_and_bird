# Plan 9: Stage 7 — RunPod Volume Setup, Dynamic Running, Run-Up Parkour, Narrow Beams & Fall Recovery

> **Status:** Complete (2026-12-07) — verified on `plan-9/runup-parkour-recovery` (`145/145` training/visibility + `67/67` ROS 2 tests PASS; Go2 EDU `0.155 m` & Go2 X LiDAR-only `0.374 m` live `mode:=real` PASS; RunPod volume & pod torn down to `$0.00/mo`). See [evidence report](../experiments/2026-12-07-plan-9-stage7-evidence.md) and [lessons](../lessons/2026-12-07-plan-9-runup-parkour-recovery.md).

**Goal:** Provision a temporary 50 GB RunPod Network Volume for the Milestone 2 cloud-training sprint (de-provisioned at the end of Plan 12), add automated **cloud-side Gate CI (`post_cmd`) + multi-seed IQM reporting**, and break the standing-jump physical ceiling by training and deploying three new Go2 skills on RTX 5090 (`4,096–8,192` envs):
1. **Dynamic rough running + narrow-beam traversal (`run_v1`):** `1.5–2.5 m/s` rough locomotion and `25–30 cm` beam crossing.
2. **Run-up parkour (`runup_v1`):** Dynamic approach jumps clearing **`0.80–1.20 m` blind gaps**, **`+0.30–0.45 m` rough step-ups**, and **`+0.14 m` far-side occluder hurdles** (which scored `0%` from standing in Plan 7a) with strict 0-N trunk/knee contact and `< 3,000 W` Go2 power.
3. **Autonomous fall recovery (`recover_v1`):** Self-righting back onto 4 feet from a slip, side-roll, or inverted tumble so missions recover autonomously instead of terminating.

**Architecture:**
- **Cloud Training Infra (`scripts/`, `training/eval/`):** Provision one 50 GB RunPod Network Volume co-located with RTX 5090 stock (`runpodctl datacenter list` → `runpodctl network-volume create`), save `RUNPOD_NETWORK_VOLUME_ID` and `RUNPOD_DATA_CENTER_ID` in git-ignored `.env.runpod`, and add `training/eval/cloud_gate.py` (invoked as `post_cmd` in `runpod_queue.py`) to run fast Warp/CPU envelope checks and multi-seed IQM aggregation on the 5090 before downloading `.onnx`.
- **Training (`training/`, Python 3.11 `uv` / mjlab 1.6.0 / MuJoCo Warp 3.11.0):** Add `NarrowBeamTerrainCfg`, `RunUpGapTerrainCfg` (with optional `+0.14 m` far-side occluder lip), and `FallRecoveryTerrainCfg` in `terrains.py`. Register `DogBird-GO2-RunBeam`, `DogBird-GO2-RunUpParkour`, and `DogBird-GO2-FallRecovery`. Train via `scripts/runpod_launch.py run --queue config/runpod_plan9_burst.yaml`.
- **ROS 2 & C++ (`ros2_ws/src/dog_bird_sim/`, `dog_bird_planner/`):** Extend `gap_analyzer.py` to measure available approach runway behind the take-off edge; extend `dog_commander.py` and C++ `PolicyRunner` to dispatch `walk/run`, `stand_jump`, `step_up`, `runup_jump`, and `fall_recovery` (triggered automatically when base tilt `> 65°` or height `< 0.14 m`).

**Tech Stack:** RunPod RTX 5090 (32 GB) + `runpodctl 3.1.1+`, MuJoCo 3.11.0, MuJoCo Warp / mjlab 1.6.0, PyTorch + RSL-RL 5.4.2, ONNX Runtime 1.22.0, ROS 2 Jazzy.

**Spec links:**
- [02-goals.md](../specs/2026-11-27-bird-guided-blind-jump/02-goals.md)
- [10-constraints-and-go2.md](../specs/2026-11-27-bird-guided-blind-jump/10-constraints-and-go2.md) — Real Go2 actuator limits (`23.5 / 23.5 / 45 N·m`, `3,000 W` ceiling)
- [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md) — Test existing models first
- [Plan 7a lessons](../lessons/2026-12-03-plan-7a-hardening-telemetry-gate.md) — `+0.14 m` occluder hurdle standing limit (`0%`)
- [Plan 8 lessons](../lessons/2026-12-04-plan-8-step-up-rough-canyon.md) — Dual-skill dispatch, `scan_center` `z = 0.0` parity rule

**Plan series position:** Stage 7 / Plan 9 (first plan of Milestone 2; followed by Plan 10 Unified CNN/GRU + RMA, Plan 11 Continuous Biomes & Blender, Plan 12 Active Bird + Sim-to-Real + Cloud Teardown).

**Demo at the end of this plan:** Live ROS 2 Jazzy `mode:=real` run (`0` `/ground_truth/*` subscribers, `gt_quarantine_guard` alive) in `stage7_runup_canyon.xml`: Go2 runs across rough terrain, crosses a `30 cm` narrow beam, executes a dynamic **run-up blind jump** over a `0.90 m` gap with a `+0.14 m` far-side occluder lip (`0-N` contact, `< 3,000 W`), vaults a `+0.35 m` rough ledge, and autonomously **self-rights** from an injected disturbance tumble before reaching the GPS target. Verified on Go2 EDU and Go2 X LiDAR-only, with `< 1 MB` preview GIF.

---

## Decisions in this plan

### Locked user decisions
1. **Temporary RunPod Network Volume:** Create a 50 GB Network Volume in Plan 9 Task 0 to eliminate repeated 3-minute `uv sync` cold starts across Plans 9–12, and **explicitly delete it in Plan 12 Task 5** (`$0/mo` after sprint).
2. **Scope:** Dynamic running + narrow beams + run-up parkour (`0.80–1.20 m` gaps, `+0.30–0.45 m` step-ups, `+0.14 m` hurdles) + autonomous fall recovery + cloud-side Gate CI (`post_cmd`) + multi-seed IQM sweeps.

### Agent-proposed defaults
1. **Approach runway threshold:** Require `≥ 1.6 m` unobstructed runway behind take-off to select `runup_jump`; fall back to standing `rough_v4` / `stepup_v2` when runway `< 1.6 m`.
2. **Fall-recovery trigger:** Enter `fall_recovery` in C++ `PolicyRunner` when projected gravity `g_z > -0.40` (tilt `> 66°`) or base height `< 0.14 m` for `0.25 s`, and exit back to `walk` once upright (`g_z < -0.92`, height `> 0.28 m`) for `0.50 s`.
3. **Cloud burst budget:** Target `≤ $5` total RTX 5090 compute for Plan 9 using `config/runpod_plan9_burst.yaml` (`4,096` envs, `154.8k steps/s`).

---

## Global Constraints

- **Stop points:** Joint limits/torques wider than `config/robots/go2_edu.yaml`, or Warp vs CPU MuJoCo trajectory discrepancy `> 2.0 cm` on any new skill.
- **Ground-truth quarantine:** Zero `/ground_truth/*` subscriptions in `mode:=real`; `gt_quarantine_guard` alive.
- **Zero hardcoded terrain:** Runway length, beam centerline, gap width, hurdle height, and ledge rise measured solely from `/bird/coarse_map` and `/fused_map`.
- **Visibility rule:** `check_scene_visibility()` asserts `0` Dog L1 LiDAR and `0` D435i hits on blind landing zones behind the `+0.14 m` occluder lip and elevated ledge top.
- **Git workflow:** Feature branch `plan-9/runup-parkour-recovery`, squash-merged into `main` after pre-merge documentation gate.

---

## Review Focus

1. **Run-up timing & overshoot:** High approach speed (`2.0 m/s`) can cause late take-off into the pit or high landing GRF (`> 3,000 W`).
   - *Pinned by:* `training/tests/test_runup_parity.py::test_runup_cpu_warp_parity_and_power_ceiling`.
2. **Hurdle clipping (`+0.14 m` lip):** Strict `is_failure_contact_geom` must count any shin/knee/trunk graze on the occluder lip as failure identically in Warp, CPU `sim2sim.py`, and C++ `PolicyRunner`.
   - *Pinned by:* `training/tests/test_runup_parity.py::test_hurdle_lip_zero_contact_rule`.
3. **Fall-recovery hysteresis oscillation:** Switching rapidly between `fall_recovery` and `walk` on uneven rubble.
   - *Pinned by:* `ros2_ws/src/dog_bird_sim/test/test_policy_runner_recovery.cpp`.
4. **Network volume cost leak:** Volume ID must be tracked in `.env.runpod` and verified for cleanup in Plan 12.

---

## Tasks

### Task 0: Provision 50 GB RunPod Network Volume & Cloud Gate CI (`post_cmd` + Multi-Seed IQM)

**Files:**
- Modify: `scripts/runpod_launch.py` (auto-read `RUNPOD_NETWORK_VOLUME_ID` & `RUNPOD_DATA_CENTER_ID` from `.env.runpod` when not passed on CLI)
- Create: `training/eval/cloud_gate.py` (fast post-training Warp/CPU gate + multi-seed IQM & 95% bootstrap CI report generator)
- Create: `config/runpod_plan9_burst.yaml`
- Test: `training/tests/test_cloud_gate.py`

**Steps:**
- [ ] Check live RTX 5090 stock per data center (`runpodctl datacenter list`) and create one 50 GB Network Volume (`runpodctl network-volume create --name dogbird-m2-sprint --size 50 --data-center-id <DC>`); record `RUNPOD_NETWORK_VOLUME_ID` and `RUNPOD_DATA_CENTER_ID` in `.env.runpod` (git-ignored).
- [ ] Verify warm-volume pod boot drops `uv sync` to `< 20 s`.
- [ ] Implement `training/eval/cloud_gate.py` (writes `gate_summary.json` with IQM, 95% CI, max power W, and PASS/FAIL exit code) + unit tests.
- [ ] Commit: `feat(runpod): add network-volume env defaults and cloud-side gate CI`.

### Task 1: Baseline Gate — Test Existing Policies on Run-Up Gaps, `+0.14 m` Hurdles, Narrow Beams & Fall Recovery

Per `14-delivery-stages.md`, measure existing `walk_rough_v2`, `rough_v4`, `stepup_v2`, and PIE against Plan 9 pass criteria before training.

**Files:**
- Modify: `training/dogbird_training/terrains.py` (`NarrowBeamTerrainCfg`, `RunUpGapTerrainCfg`, `FallRecoveryTerrainCfg`)
- Modify: `training/dogbird_training/scene_export.py`
- Create: `training/eval/plan9_baseline_gate.py`
- Create: `docs/experiments/2026-12-05-plan-9-baseline-gate.md`
- Test: `training/tests/test_terrains.py`

**Steps:**
- [ ] Add terrain configs + unit tests confirming valid MJCF generation and `0` physics NaNs.
- [ ] Run `plan9_baseline_gate.py` across existing policies and record failure table in `docs/experiments/2026-12-05-plan-9-baseline-gate.md`.
- [ ] Commit: `test(training): record Plan 9 baseline gate on beams, run-up hurdles, and recovery`.

### Task 2: Cloud Training Burst 1 (RTX 5090 `--queue`) — `run_v1`, `runup_v1`, `recover_v1`

**Files:**
- Create: `training/dogbird_training/tasks/runup_parkour.py`
- Create: `training/dogbird_training/tasks/fall_recovery.py`
- Modify: `training/dogbird_training/tasks/walk.py` (register `DogBird-GO2-RunBeam`)
- Modify: `training/dogbird_training/tasks/__init__.py`
- Create: `training/tests/test_runup_parity.py`

**Interfaces:**
- Produces: `$DOGBIRD_DATA/logs/rsl_rl/.../{run_v1,runup_v1,recover_v1}/policy.onnx` (exact 596-float height-map ABI for `runup_v1`, standard proprioceptive ABI for `run_v1` and `recover_v1`).

**Steps:**
- [ ] Implement tasks with calibrated map noise (`map_synthesis.py`), `scan_center` at `z = 0.0`, real Go2 DC-motor torque/velocity limits, and `3,000 W` mechanical power penalty.
- [ ] Run `python3 scripts/runpod_launch.py run --queue config/runpod_plan9_burst.yaml` on RTX 5090 (3 seeds for `runup_v1` IQM + `post_cmd` `cloud_gate.py`).
- [ ] Verify `< 2 cm` CPU–Warp parity on all three skills (`pytest training/tests/test_runup_parity.py -v`).
- [ ] Update `config/jump_envelope.yaml` with measured run-up envelope (`gap_width` up to `1.20 m`, `drop_m` down to `-0.45 m`, `hurdle_m = 0.14`).
- [ ] Commit: `feat(training): add run-up parkour, narrow-beam running, and fall-recovery tasks`.

### Task 3: ROS 2 Planner & C++ `PolicyRunner` Dispatch (Runway Analysis, Run-Up & Recovery)

**Files:**
- Modify: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/policy_runner.hpp` & `src/policy_runner.cpp`
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/gap_analyzer.py`
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/dog_commander.py`
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/jump_envelope.py`
- Test: `ros2_ws/src/dog_bird_planner/test/test_runup_planner.py`, `ros2_ws/src/dog_bird_sim/test/test_policy_runner_recovery.cpp`

**Steps:**
- [ ] Add `runway_length_m` measurement in `gap_analyzer.py` and `can_runup_jump(...)` lookup in `jump_envelope.py`.
- [ ] Add `runup_policy_path`, `recovery_policy_path`, and automatic tilt/height fall-recovery state machine with hysteresis in C++ `PolicyRunner`.
- [ ] Run `colcon build && colcon test && colcon test-result --verbose`.
- [ ] Commit: `feat(ros2): wire runway analysis, run-up jump dispatch, and fall recovery`.

### Task 4: Stage 7 Live `mode:=real` Verification, Media & Pre-Merge Gate

**Files:**
- Create: `ros2_ws/src/dog_bird_sim/worlds/stage7_runup_canyon.xml`
- Create: `config/missions/stage7_runup_canyon.yaml`
- Create: `ros2_ws/src/dog_bird_bringup/launch/stage7_real.launch.py`
- Create: `docs/experiments/2026-12-05-plan-9-stage7-evidence.md`
- Create: `docs/media/2026-12-05_plan-9-stage7-runup/README.md` + `< 1 MB` preview GIF
- Create: `docs/lessons/2026-12-05-plan-9-runup-parkour-recovery.md`

**Steps:**
- [ ] Verify `test_visibility_rule.py` passes (`0` Dog hits on blind landing behind `+0.14 m` hurdle and `+0.35 m` ledge).
- [ ] Run live `mode:=real` E2E on both Go2 EDU and Go2 X LiDAR-only (`0` `/ground_truth/*` subs, `gt_quarantine_guard` alive, `0-N` contact, `< 3,000 W`, autonomous recovery after forced tumble).
- [ ] Render `< 1 MB` preview GIF + update `README.md`, `AGENTS.md`, `training/README.md`, and squash-merge `plan-9/runup-parkour-recovery` into `main`.
