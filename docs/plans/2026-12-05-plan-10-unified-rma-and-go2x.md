# Plan 10b: Stage 8b — Unified CNN+GRU Parkour Policy (DAgger + Asymmetric RMA), Energy-Aware Routing & Go2 X Reliability

> **Status:** Executed & Reviewed on branch `plan-10/unified-rma-go2x` (2026-12-10; awaiting manual merge approval into `main`). See [Stage 8b Evidence Report](../experiments/2026-12-10-plan-10b-stage8b-evidence.md) and [Plan 10b Lessons](../lessons/2026-12-10-plan-10b-unified-rma-go2x.md).

**Goal:** Eliminate multi-policy fragmentation and close the Go2 X LiDAR-only reliability gap (`60%` → **`≥ 85%`**):
1. **Asymmetric Teacher → Student (RMA) + Multi-Teacher DAgger:** Distill the specialist policies (`walk_rough_v2`, `run_v5`, `rough_v4`, `stepup_v2`, `runup_v3`) into a **single unified 2D Height-Map CNN + GRU ONNX policy** (`unified_parkour_v1`, `< 4 MB`) trained at `4,096–8,192` envs on RTX 5090 with **0% drop-down regression** vs `rough_v4`, **`≥ 95%` continuous 4-foot settle/hold**, **`±10 cm` edge-shift DR**, and **`30 cm` narrow-beam traversal**.
2. **Payload & Energy-Aware Mission Planning:** Condition the unified policy on `0–4 kg` payload mass and expose predicted mechanical energy (`J`) per jump/segment to `route_planner.py` so Bird chooses the **lowest-energy feasible route** rather than shortest distance alone.
3. **Go2 X LiDAR-Only Hardening:** Bake Go2 X LiDAR-only calibrated noise profiles into student training and tune L1 LiDAR scan accumulation + EKF covariance during high-pitch jumps to push Go2 X live `mode:=real` E2E from `60%` → **`≥ 85%`**.

**Architecture:**
- **Training (`training/`):** Add `training/dogbird_training/models/parkour_cnn_gru.py` (2D height-map CNN encoder + GRU temporal memory + MLP head, exported to ONNX with explicit `(obs, h_in) -> (action, h_out)` tensors) and `training/scripts/distill_dagger.py` (multi-teacher DAgger + privileged-teacher RMA distillation). Run on RTX 5090 via `config/runpod_plan10_burst.yaml` (reusing the Plan 9 50 GB Network Volume).
- **C++ Recurrent ONNX Runner (`ros2_ws/src/dog_bird_sim/`):** Upgrade `PolicyRunner` to detect stateful ONNX models (`h_in`/`h_out` inputs/outputs), maintain recurrent hidden state across 50 Hz control ticks, and reset `h` cleanly on episode reset / fall-recovery exit (backward-compatible with stateless MLP policies).
- **Perception & Energy-Aware Planner (`dog_bird_perception/`, `dog_bird_planner/`):** Tune `elevation_fusion_node` L1 LiDAR accumulation window and EKF pitch-rate process noise for Go2 X; add energy-cost estimation (`energy_j`) to `JumpEnvelope` and `route_planner.py`.

**Tech Stack:** RunPod RTX 5090 (32 GB) + Plan 9 Network Volume, PyTorch + RSL-RL / custom DAgger loop, ONNX Runtime 1.22.0 (stateful GRU inference in C++), ROS 2 Jazzy.

**Spec links:**
- [06-dog-control.md](../specs/2026-11-27-bird-guided-blind-jump/06-dog-control.md)
- [10-constraints-and-go2.md](../specs/2026-11-27-bird-guided-blind-jump/10-constraints-and-go2.md) — Go2 X LiDAR-only compatibility
- [Plan 7b evidence](../experiments/2026-12-03-stage5-evidence-report.md) — Go2 X baseline (`60%` E2E)
- [Plan 8 lessons](../lessons/2026-12-04-plan-8-step-up-rough-canyon.md) — Why small MLP unification failed

**Plan series position:** Stage 8b / Plan 10b (follows Plan 10a Live Run-Up Showcase; followed by Plan 11 Continuous Biomes & Blender, Plan 12 Active Bird + Sim-to-Real + Cloud Teardown).

**Demo at the end of this plan:** Live ROS 2 Jazzy `mode:=real` evaluation (`N = 20` Go2 EDU + `N = 20` Go2 X LiDAR-only, `0` `/ground_truth/*` subs): a **single unified CNN+GRU ONNX policy** (plus `recover_v1` safety net) completes the full multi-gap + hurdle + step-up canyon at **`≥ 85%` pass rate on both Go2 EDU and Go2 X**, with `0%` drop-down regression, `≥ 95%` 4-foot hold, and a live energy-aware route-selection demo under a `3 kg` payload.

---

## Decisions in this plan

### Locked user decisions
1. **All-in-one sprint:** Reuse the Plan 9 50 GB RunPod Network Volume (no new storage created).
2. **Scope:** Unified CNN+GRU policy via DAgger/RMA, payload (`0–4 kg`) & energy-aware route planning, and Go2 X LiDAR-only `≥ 85%` reliability.

### Agent-proposed defaults
1. **Recurrent ONNX ABI:** Standardize on inputs `obs: [1, D]` + `h_in: [1, 1, 256]` and outputs `actions: [1, 12]` + `h_out: [1, 1, 256]`; C++ `PolicyRunner` auto-detects `h_in` via ONNX metadata so stateless MLPs keep working unchanged.
2. **Zero-regression gate:** `unified_parkour_v1` must match or beat `rough_v4`, `stepup_v2`, and `runup_v1` within `≤ 3 pp` on every passing cell AND hit `≥ 95%` continuous 4-foot hold.

---

## Global Constraints

- **Stop points:** Go2 actuator/joint limits (`config/robots/go2_edu.yaml`), or `> 2.0 cm` CPU–Warp parity violation on recurrent ONNX inference (must match PyTorch GRU step-for-step).
- **Ground-truth quarantine:** Zero `/ground_truth/*` subscriptions in `mode:=real`.
- **Latency budget:** C++ ONNX Runtime inference of the CNN+GRU must stay `< 1.5 ms/step` on Ryzen 5 7600 CPU so live ROS 2 sim stays `≥ 0.95×` RTF.
- **Git workflow:** Feature branch `plan-10/unified-rma-go2x`, squash-merged into `main` after pre-merge doc gate.

---

## Review Focus

1. **GRU hidden-state drift / CPU–Warp parity:** Off-by-one hidden-state resets between Warp, Python `sim2sim.py`, and C++ `PolicyRunner`.
   - *Pinned by:* `training/tests/test_cnn_gru_parity.py::test_recurrent_onnx_matches_warp_within_2cm`.
2. **C++ inference latency:** 2D CNN over `25×21` height grid + GRU running at 50 Hz inside `mujoco_sim_node`.
   - *Pinned by:* `ros2_ws/src/dog_bird_sim/test/test_policy_runner_gru.cpp::test_gru_step_latency_under_1_5ms`.
3. **Energy-aware routing bias:** Ensuring `route_planner.py` never picks an infeasible low-energy route over a feasible higher-energy one.
   - *Pinned by:* `ros2_ws/src/dog_bird_planner/test/test_energy_routing.py`.

---

## Tasks

### Task 1: Baseline Gate — Multi-Policy Go2 X (`60%`) & Payload Degradation Audit

**Files:**
- Create: `training/eval/plan10_baseline_gate.py`
- Create: `docs/experiments/2026-12-05-plan-10-baseline-gate.md`

**Steps:**
- [ ] Measure Go2 X LiDAR-only failure breakdown (EKF drift vs map-z offset vs stance creep) and `0 / 2 / 4 kg` payload drop-off on Plan 9 policies.
- [ ] Record written pass criteria (`≥ 85%` Go2 X live E2E, `≥ 95%` 4-foot hold, `≤ 3 pp` regression, `< 1.5 ms` C++ step time).
- [ ] Commit: `test(training): record Plan 10 Go2 X and payload baseline gate`.

### Task 2: Cloud Training Burst 2 (RTX 5090 `--queue`) — Asymmetric Teacher + CNN+GRU DAgger Student

**Files:**
- Create: `training/dogbird_training/models/parkour_cnn_gru.py`
- Create: `training/scripts/distill_dagger.py`
- Create: `config/runpod_plan10_burst.yaml`
- Create: `training/tests/test_cnn_gru_parity.py`

**Steps:**
- [ ] Implement 2D Height-Map CNN + GRU actor (`~2–4 MB` ONNX) with explicit `(obs, h_in) -> (actions, h_out)` export.
- [ ] Run `python3 scripts/runpod_launch.py run --queue config/runpod_plan10_burst.yaml`: train privileged RMA teacher (`0–4 kg` payload + energy-efficiency reward + exact friction/contacts), then distill multi-teacher DAgger student with calibrated Go2 EDU + Go2 X LiDAR-only map noise and `post_cmd` `cloud_gate.py`.
- [ ] Verify `< 2 cm` CPU–Warp parity and `0%` drop-down regression (`pytest training/tests/test_cnn_gru_parity.py -v`).
- [ ] Commit: `feat(training): add unified CNN+GRU parkour policy with asymmetric RMA distillation`.

### Task 3: C++ Stateful GRU Runner, Energy-Aware Route Planner & Go2 X EKF/LiDAR Tuning

**Files:**
- Modify: `ros2_ws/src/dog_bird_sim/include/dog_bird_sim/policy_runner.hpp` & `src/policy_runner.cpp`
- Modify: `ros2_ws/src/dog_bird_perception/src/elevation_fusion_node.cpp` & `config/ekf_dog.yaml`
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/jump_envelope.py` & `route_planner.py`
- Test: `ros2_ws/src/dog_bird_sim/test/test_policy_runner_gru.cpp`, `ros2_ws/src/dog_bird_planner/test/test_energy_routing.py`

**Steps:**
- [ ] Add stateful `h_in`/`h_out` support and latency benchmark (`< 1.5 ms/step`) in C++ `PolicyRunner`.
- [ ] Add `energy_j` cost model to `JumpEnvelope` and energy-weighted ranking to `route_planner.py`.
- [ ] Tune Go2 X L1 LiDAR accumulation + EKF pitch-rate noise and run full `colcon test`.
- [ ] Commit: `feat(ros2): add stateful GRU PolicyRunner, energy-aware routing, and Go2 X tuning`.

### Task 4: Stage 8 Live `mode:=real` Proof (`N = 20` EDU + `N = 20` Go2 X) & Pre-Merge Gate

**Files:**
- Create: `docs/experiments/2026-12-05-plan-10-stage8-evidence.md`
- Create: `docs/media/2026-12-05_plan-10-stage8-unified/README.md` + `< 1 MB` preview GIF
- Create: `docs/lessons/2026-12-05-plan-10-unified-rma-go2x.md`

**Steps:**
- [ ] Run `N = 20` Go2 EDU + `N = 20` Go2 X LiDAR-only live `mode:=real` E2E (`≥ 85%` pass rate, `0` GT subs, `≥ 0.95×` RTF) + `3 kg` payload energy-routing control test.
- [ ] Update docs and squash-merge `plan-10/unified-rma-go2x` into `main`.
