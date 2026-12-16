# Plan 12: Stage 10 — Active Bird Perception, Banked/Chained Parkour, Sim-to-Real Hardening & Cloud Teardown

> **Status:** Executed on `plan-12/active-bird-sim2real` (2026-12-15; all 5 tasks complete, RunPod verified `$0.00/mo`, awaiting manual approval to squash-merge into `main`).

**Goal:** Complete Milestone 2 with field-grade Dog+Bird co-autonomy, sim-to-real robustness, statistical proof, MuJoCo EGL 3-tier textured showcase reels, and **mandatory RunPod cloud & Network Volume teardown (`$0.00/mo` ongoing cost)**:
1. **Active Bird Perception & Occlusion Recovery:** Upgrade `bird_flight.py` from fixed hover offsets to an **active variance-minimizing viewpoint controller** that maneuvers around canyon overhangs/walls to drive landing-zone elevation variance below threshold and executes a bounded AprilTag occlusion-recovery search arc when tag lock drops `> 0.5 s`.
2. **Banked (`±15°`) & Chained Stepping-Stone Parkour:** Extend jump policies, `gap_analyzer.py`, and `dog_commander.py` for **diagonal jumps onto `±15°` banked/tilted landings** and **chained stepping-stone jumps** with reduced inter-jump settle dwell.
3. **Sim-to-Real Domain Randomization:** Add configurable **actuator latency (`10–30 ms` / 1–2 ticks @ 50 Hz)**, **motor torque gain (`±10%`)**, and **foot friction (`0.35–1.15`)** (no payload randomization, per user decision) in both Warp training (analytic box/hybrid terrains for `< 2.0 cm` CPU–Warp parity per Plan 11 Lesson #2) and C++ `mujoco_sim_node` (`sim2real_perturb:=true`), verified with multi-seed **IQM + 95% CI** reporting.
4. **Milestone 2 Proof & Mandatory Cloud Teardown:** Verify live `mode:=real` E2E (`N = 30`: `20` Go2 EDU + `10` Go2 X LiDAR-only, `sim2real_perturb:=true`, `0` `/ground_truth/*` subs) on a `4 cm` continuous `<hfield>` showcase canyon with `1 cm/px` 3-tier (`4→8→16 cm`) baked MuJoCo textures + 8-cam HD MuJoCo EGL reels, then terminate all pods and **delete the 50 GB RunPod Network Volume (`kxhrf5n251`, `EU-RO-1`)** with read-back verification (`$0.00/mo`).

**Architecture:**
- **Active Bird Viewpoint & Occlusion Recovery (`ros2_ws/src/dog_bird_planner/dog_bird_planner/bird_flight.py`, `active_viewpoint.py`):**
  - Pure-Python `ActiveViewpointPlanner` consuming `/fused_map` (`elevation`, `variance`) and Bird pose to score candidate collision-free hover waypoints around overhangs (maximizing unobserved/high-variance landing coverage while enforcing `≥ 0.6 m` clearance from canyon walls/overhangs).
  - AprilTag occlusion-recovery state machine: when tag lock drops `> 0.5 s` while Dog is moving, EKF coasts on leg-odom + IMU while Bird executes a bounded lateral/altitude re-acquisition arc (`±0.8 m` lateral, `+0.4 m` altitude) before halting Dog at `2.0 s` if still occluded.
- **Sim-to-Real Perturbations & Banked/Chained Parkour (`training/`, `ros2_ws/src/dog_bird_sim/`):**
  - Analytic box/hybrid Warp training terrains (`BankedChainedTerrainCfg`: `±15°` tilted landing slabs + chained stepping-stone sequences; `0.055 cm` CPU–Warp parity) + action-delay ring buffer (`1–2` ticks @ 50 Hz), torque scale `[0.90, 1.10]`, and friction `[0.35, 1.15]` in `jump_mdp.py` / `sim2sim.py`.
  - Matching runtime perturbation parameters in C++ `mujoco_sim_node.cpp` (`sim2real_perturb`, `actuator_delay_steps`, `torque_scale`, `friction_scale`) so training and live ROS 2 evaluation use the exact same hardware perturbations.
- **Stage 10 Showcase World & Reels (`training/scripts/generate_stage10_scene.py`, `ros2_ws/src/dog_bird_sim/scenes/stage10_m2_showcase_canyon.xml`):**
  - $C^1$-smooth `4 cm` continuous binary `<hfield>` canyon with `1 cm/px` 3-tier (`4→8→16 cm`) baked textures (`bake_tiered_hfield_texture`), an overhanging rock arch over Gap B (forcing active Bird viewpoint shift), a banked (`±12–15°`) landing slab, and a chained stepping-stone finale.
  - Synchronized 8-camera `1280×720 @ 30 fps` **MuJoCo EGL** showcase reels + `< 1 MB` preview GIFs (no Blender rendering, per user preference).
- **Mandatory Cloud Teardown:** Verify all final artifacts are in local `$DOGBIRD_DATA`, run `runpod_launch.py status` / `terminate`, delete `kxhrf5n251` via `runpodctl network-volume delete`, confirm empty list by read-back, and clean `.env.runpod`.

**Tech Stack:** MuJoCo 3.11.0 + MuJoCo Warp (Python 3.11 `uv`, analytic box/hybrid terrains for GPU RL; `4 cm` `.bin` `<hfield>` + `1 cm/px` 3-tier textures for CPU/ROS 2), ONNX Runtime 1.22.0, ROS 2 Jazzy (native C++ + Python), optional RunPod RTX 5090/4090 burst capped strictly within the existing **\$6.97** balance, MuJoCo EGL 8-cam HD renderer.

**Spec links:**
- [07-perception-fusion-planning.md](../specs/2026-11-27-bird-guided-blind-jump/07-perception-fusion-planning.md)
- [08-bird-flight.md](../specs/2026-11-27-bird-guided-blind-jump/08-bird-flight.md)
- [10-constraints-and-go2.md](../specs/2026-11-27-bird-guided-blind-jump/10-constraints-and-go2.md)
- [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md)
- [Plan 10b lessons](../lessons/2026-12-10-plan-10b-unified-rma-go2x.md) — `ROS_DOMAIN_ID=77` isolation, C++ stateful GRU `PolicyRunner`
- [Plan 11 lessons](../lessons/2026-12-10-plan-11-continuous-biomes-blender.md) — `.bin` `<hfield>`, Warp vs CPU `<hfield>` contact rule (train on analytic boxes/hybrid), $C^1$-smooth physics + 3-tier baked textures

**Plan series position:** Stage 10 / Plan 12 (final plan of Milestone 2, following Plan 11 `689452f`).

**Demo at the end of this plan:** Live ROS 2 Jazzy `mode:=real` mission (`sim2real_perturb:=true`, `ROS_DOMAIN_ID=77`, `0` `/ground_truth/*` subs, `≥ 0.95×` RTF, `0-N` failure contact, `< 3,000 W`) across `stage10_m2_showcase_canyon.xml` (`4 cm` `<hfield>` + 3-tier `4→8→16 cm` textures): Bird actively maneuvers around a canyon overhang to resolve landing variance and recovers from an AprilTag occlusion → Go2 executes a banked (`±15°`) blind jump + chained stepping-stone jumps under actuator latency/torque/friction perturbations → `MISSION_COMPLETE`. Verified with `N = 30` live E2E (`20` Go2 EDU + `10` Go2 X LiDAR-only), multi-seed IQM report, 8-cam MuJoCo EGL HD showcase reels, `< 1 MB` preview GIFs, and **verified `$0.00/mo` RunPod teardown**.

---

## Decisions in this plan

### Locked user decisions
1. **No Blender rendering:** Use MuJoCo EGL 8-camera HD reels with our `1 cm/px` 3-tier (`4 cm → 8 cm → 16 cm`) baked textures instead of Blender.
2. **Mandatory cloud storage teardown:** Terminate any pods and delete the 50 GB RunPod Network Volume (`kxhrf5n251`, `EU-RO-1`) as the final task of Plan 12, confirmed by read-back (`runpodctl network-volume list`).
3. **Real-mode discipline:** All live demos and evidence run strictly in `mode:=real` (`0` `/ground_truth/*` subscribers, `gt_quarantine_guard` active) with real Go2 EDU actuator limits (`config/robots/go2_edu.yaml`, `3,000 W` ceiling).
4. **No payload randomization:** Exclude torso payload perturbations; sim-to-real DR covers actuator latency (`15–25 ms`), motor torque scale (`[0.90, 1.10]`), and foot friction (`[0.35, 1.15]`).

### Confirmed defaults
1. **Training budget cap (`≤ $6.97` remaining RunPod balance):** Run Task 1 zero-shot baseline gate locally (`$0.00`) first; only spend from the existing `$6.97` RunPod balance in Task 2 for policies that actually drop `< 80%` under sim-to-real DR or `±15°` banked landings (with `$0` local RTX 3080 preflight via `preflight_check.py` before any cloud pod launch).
2. **Active Bird controller architecture:** Deterministic, unit-tested **variance-minimizing receding-horizon viewpoint planner** (`ActiveViewpointPlanner`) in `dog_bird_planner` rather than a separate RL drone policy — zero training cost, exact overhang collision avoidance, and deterministic unit-test coverage.
3. **Sim-to-real perturbation ranges:** Actuator delay `15–25 ms` (1–2 control ticks at 50 Hz, default `20 ms` = 1 tick in eval), motor torque scale `[0.90, 1.10]`, foot friction `[0.35, 1.15]`.
4. **AprilTag occlusion recovery:** If AprilTag lock drops for `> 0.5 s` while Dog is moving, EKF coasts on leg-odom + IMU while Bird executes a bounded lateral/altitude re-acquisition arc (`±0.8 m`, `+0.4 m`) before halting Dog at `2.0 s` if still occluded.

---

## Global Constraints

- **Stop point #1 (Go2 limits):** Never exceed `config/robots/go2_edu.yaml` joint ranges, torque, velocity, or `3,000 W` working power ceiling.
- **Stop point #2 (CPU–Warp parity):** Under `20 ms` actuator delay + `±15°` banked landings on analytic box/hybrid terrains, CPU MuJoCo ONNX and MuJoCo Warp must agree within **`< 2.0 cm`**; stop and escalate if exceeded.
- **Ground-truth quarantine:** Zero `/ground_truth/*` subscriptions in `mode:=real`.
- **Live RTF budget:** Live ROS 2 sim with `4 cm` `<hfield>` + `sim2real_perturb:=true` + 4 EGL cameras must stay **`≥ 0.95×` RTF**.
- **Cloud cost guard:** Plan 12 is NOT complete until Task 5 confirms **0 pods** and **0 temporary network volumes** (`kxhrf5n251` deleted) on RunPod (`$0.00/mo`).
- **Git workflow:** Feature branch `plan-12/active-bird-sim2real`, squash-merged into `main` only after pre-merge review, doc sync, and explicit user approval.

---

## Review Focus

1. **Bird overhang collision avoidance & variance reduction:** Active viewpoint selection must never fly Bird into canyon overhangs while driving landing-zone variance below readiness threshold.
   - *Pinned by:* `ros2_ws/src/dog_bird_planner/test/test_active_bird_viewpoint.py::test_bird_avoids_overhang_and_reduces_variance`.
2. **AprilTag occlusion recovery & safe Dog halt:** Dropping tag detections for `> 0.5 s` must trigger Bird's re-acquisition arc, and persistent loss `> 2.0 s` must safely halt Dog.
   - *Pinned by:* `ros2_ws/src/dog_bird_planner/test/test_active_bird_viewpoint.py::test_apriltag_occlusion_recovery_and_timeout_halt`.
3. **Chained stepping-stone timing without stance-settle stalls:** Consecutive jumps across stepping stones must transition cleanly without false gap re-triggers or premature aborts.
   - *Pinned by:* `ros2_ws/src/dog_bird_planner/test/test_chained_parkour.py::test_chained_stepping_stone_sequence`.
4. **Actuator-latency & banked-slope parity between Warp and C++ `mujoco_sim_node`:** 1-tick (`20 ms`) action ring-buffer and `±15°` tilted landing slabs must match within `< 2.0 cm`.
   - *Pinned by:* `training/tests/test_sim2real_parity.py::test_latency_buffer_and_banked_landing_parity`.
5. **Verified `$0.00/mo` RunPod teardown:** Zero pods and zero temporary network volumes confirmed by CLI read-back.
   - *Pinned by:* Task 5 read-back logs (`runpodctl pod list --all` and `runpodctl network-volume list`).

---

## Tasks

### Task 1: Zero-Shot Baseline Gate — Sim-to-Real DR, Banked (`±15°`) Landings & Fixed-Hover Overhang Occlusion

**Files:**
- Create: `training/eval/plan12_baseline_gate.py`
- Modify: `training/dogbird_training/sim2sim.py` (add optional `actuator_delay_steps`, `torque_scale`, `friction_scale` perturbation hooks to `CpuJumpRunner`)
- Create: `docs/experiments/2026-12-14-plan-12-baseline-gate.md`

**Interfaces:**
- *Consumes:* Existing Stage 8a/8b ONNX policies (`rough_v4`, `stepup_v2`, `runup_clean_hurdle_v2`, `runup_clean_stepup_v1`, `unified_parkour_v3`), `CpuJumpRunner`, `config/map_synthesis_calibration.yaml`.
- *Produces:* Quantitative pass/fail baseline matrix (`N = 20`/regime) across nominal vs perturbed (`20 ms` delay, `±10%` torque, `0.4` friction, `±15°` banked landing) deciding exactly which policies need Task 2 fine-tuning.

**Steps:**
- [ ] Add `Sim2RealPerturbCfg` (`actuator_delay_steps`, `torque_scale`, `friction_scale`) to `CpuJumpRunner` (`sim2sim.py`) with unit test confirming zero effect when defaults are off and exact 1-tick delay when `actuator_delay_steps=1`.
- [ ] Implement and run `training/eval/plan12_baseline_gate.py` locally (`$0.00`) across existing Stage 8a/8b policies under nominal, sim-to-real DR, and `±15°` banked landings.
- [ ] Record results and Task 2 training trigger decision in `docs/experiments/2026-12-14-plan-12-baseline-gate.md`.
- [ ] Commit: `test(training): record Plan 12 sim2real and banked-landing baseline gate`.

---

### Task 2: Sim-to-Real DR & Banked/Chained Parkour Training (Local / Budget-Capped RunPod Burst, 3-Seed IQM)

**Files:**
- Modify: `training/dogbird_training/terrains.py` (add analytic `BankedChainedTerrainCfg` supporting `±15°` tilted landing slabs & chained stepping-stone sequences)
- Modify: `training/dogbird_training/tasks/jump_mdp.py` & `stand_jump.py` (add 1–2 tick action-delay ring buffer + torque/friction DR terms)
- Create: `training/dogbird_training/tasks/sim2real_parkour.py` (register `DogBird-GO2-Sim2Real-Parkour` on analytic box/hybrid terrain, 596-float ABI)
- Modify: `training/dogbird_training/tasks/__init__.py`
- Create: `config/runpod_plan12_burst.yaml` (budget-capped `≤ $6.97` 3-seed queue with `cloud_gate.py` IQM)
- Create: `training/tests/test_sim2real_parity.py`

**Interfaces:**
- *Consumes:* `Sim2RealPerturbCfg`, `BankedChainedTerrainCfg`, `preflight_check.py`, `scripts/runpod_launch.py`, `cloud_gate.py`.
- *Produces:* Sim-to-real hardened ONNX policy(ies) verified `≥ 85%` IQM (3 seeds) under DR + `±15°` banked landings, `< 2.0 cm` CPU–Warp parity, `< 3,000 W` peak power.

**Steps:**
- [ ] Write failing tests in `training/tests/test_sim2real_parity.py` (`test_latency_buffer_and_banked_landing_parity`, `test_banked_chained_terrain_geometry`, `test_sim2real_task_registration_and_abi`).
- [ ] Implement `BankedChainedTerrainCfg`, action-delay ring buffer, DR terms, and `DogBird-GO2-Sim2Real-Parkour`.
- [ ] Run `$0` local preflight (`uv run python scripts/preflight_check.py --task DogBird-GO2-Sim2Real-Parkour`) and verify `< 2.0 cm` CPU–Warp parity (`uv run python -m pytest -v tests/test_sim2real_parity.py`) — **STOP AND ESCALATE** if `> 2.0 cm`.
- [ ] Fine-tune triggered policies (local RTX 3080 or RunPod burst strictly within `$6.97` balance) across 3 seeds, export `.onnx`, and record IQM + 95% CI via `cloud_gate.py`.
- [ ] Commit: `feat(training): add sim2real DR, banked/chained parkour task, and hardened policies`.

---

### Task 3: ROS 2 Integration — Active Bird Viewpoint Planner, AprilTag Occlusion Recovery, Chained Sequencing & C++ Sim-to-Real Toggles

**Files:**
- Create: `ros2_ws/src/dog_bird_planner/dog_bird_planner/active_viewpoint.py` (`ActiveViewpointPlanner` + occlusion-recovery arc)
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/bird_flight.py` (wire active variance-minimizing scouting + AprilTag occlusion recovery)
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/gap_analyzer.py` & `dog_commander.py` (banked landing slope tolerance + chained stepping-stone reduced settle dwell + safe halt on `> 2.0 s` tag loss)
- Modify: `ros2_ws/src/dog_bird_sim/src/mujoco_sim_node.cpp` & `include/dog_bird_sim/mujoco_sim_node.hpp` (add `sim2real_perturb`, `actuator_delay_steps`, `torque_scale`, `friction_scale` ROS parameters)
- Test: `ros2_ws/src/dog_bird_planner/test/test_active_bird_viewpoint.py`, `ros2_ws/src/dog_bird_planner/test/test_chained_parkour.py`, `ros2_ws/src/dog_bird_sim/test/test_sim2real_perturb.cpp`

**Interfaces:**
- *Consumes:* `/fused_map` (`grid_map_msgs/GridMap` with `elevation`, `variance`), `/bird/odom`, `/bird/apriltag/detections`, `/dog/odom`.
- *Produces:* Active collision-free Bird viewpoint commands, AprilTag occlusion-recovery behavior, chained stepping-stone execution, and runtime `sim2real_perturb:=true` C++ toggle.

**Steps:**
- [ ] Write failing unit tests in `test_active_bird_viewpoint.py`, `test_chained_parkour.py`, and `test_sim2real_perturb.cpp`.
- [ ] Implement `ActiveViewpointPlanner`, wire into `bird_flight.py`, add chained/banked handling in `gap_analyzer.py` / `dog_commander.py`, and add C++ perturbation toggles in `mujoco_sim_node.cpp`.
- [ ] Run full `source /opt/ros/jazzy/setup.bash && colcon build && colcon test && colcon test-result --all` (verify `0` failures).
- [ ] Commit: `feat(ros2): wire active Bird perception, occlusion recovery, chained parkour, and sim2real toggles`.

---

### Task 4: Stage 10 Showcase World, `N = 30` Live `mode:=real` Proof, 8-Cam MuJoCo EGL Reels & Pre-Merge Gate

**Files:**
- Create: `training/scripts/generate_stage10_scene.py`
- Create: `ros2_ws/src/dog_bird_sim/scenes/stage10_m2_showcase_canyon.xml` (+ `.bin` `<hfield>` + `1 cm/px` 3-tier baked texture)
- Create: `config/missions/stage10_m2_showcase.yaml`
- Create: `ros2_ws/src/dog_bird_bringup/launch/stage10_m2_showcase.launch.py`
- Create: `docs/experiments/2026-12-14-milestone2-evidence-report.md`
- Create: `docs/media/2026-12-14_plan-12-milestone2-showcase/README.md` + `< 1 MB` preview GIFs
- Create: `docs/lessons/2026-12-14-plan-12-active-bird-sim2real.md`
- Modify: `README.md`, `AGENTS.md`, `training/README.md`

**Interfaces:**
- *Consumes:* `bake_tiered_hfield_texture`, `write_hfield_bin`, `stage10_m2_showcase.launch.py`, `record_showcase_reels.py`, `check_scene_visibility()`.
- *Produces:* Verified Milestone 2 statistical proof (`N = 30` live `mode:=real`, `sim2real_perturb:=true`, `ROS_DOMAIN_ID=77`), 8-camera `1280×720 @ 30 fps` MuJoCo EGL reels, `< 1 MB` preview GIFs, and synced project docs.

**Steps:**
- [ ] Generate `stage10_m2_showcase_canyon.xml` (`4 cm` `<hfield>` + 3-tier baked texture + overhang arch + banked landing + chained stepping-stones) and add visibility & C++ load tests.
- [ ] Run `N = 30` live `mode:=real` evaluation (`20` Go2 EDU + `10` Go2 X LiDAR-only, `sim2real_perturb:=true`, `ROS_DOMAIN_ID=77`, `0` GT subs, `≥ 0.95×` RTF, `< 3,000 W`) and compile `docs/experiments/2026-12-14-milestone2-evidence-report.md` with multi-seed IQM + 95% CI.
- [ ] Record synchronized 8-camera `1280×720 @ 30 fps` MuJoCo EGL reels (`media/stage10_m2_reels/`) and encode `< 1 MB` preview GIFs in `docs/media/2026-12-14_plan-12-milestone2-showcase/`.
- [ ] Write `docs/lessons/2026-12-14-plan-12-active-bird-sim2real.md`, sync `README.md`, `AGENTS.md`, `training/README.md`, run full ROS 2 + training test suites, and run fresh-eyes pre-merge code review.
- [ ] Commit: `feat(stage10): add Milestone 2 showcase canyon, N=30 sim2real evidence, reels and doc sync`.

---

### Task 5: Mandatory RunPod Cloud & Network Volume Teardown (`$0.00/mo` Verification)

**Files:**
- Modify: `docs/experiments/2026-12-14-milestone2-evidence-report.md` (append verified `$0.00/mo` teardown read-back & total Milestone 2 spend)

**Steps:**
- [ ] Confirm all final `policy.onnx`, checkpoints, `manifest.json`, and `gate_summary.json` files from Plans 9–12 are present under local `$DOGBIRD_DATA`.
- [ ] Verify no RunPod pods remain running or stopped:
  ```bash
  python3 scripts/runpod_launch.py status
  runpodctl pod list --all
  ```
- [ ] Delete the 50 GB RunPod Network Volume (`kxhrf5n251`, `EU-RO-1`) and confirm removal by read-back:
  ```bash
  runpodctl network-volume delete kxhrf5n251
  runpodctl network-volume list   # must show 0 volumes
  ```
- [ ] Remove `RUNPOD_NETWORK_VOLUME_ID` and `RUNPOD_DATA_CENTER_ID` from `.env.runpod` and record final total Milestone 2 RunPod spend in `docs/experiments/2026-12-14-milestone2-evidence-report.md`.
- [ ] Present final summary & await explicit user approval before squash-merging `plan-12/active-bird-sim2real` into `main`.
