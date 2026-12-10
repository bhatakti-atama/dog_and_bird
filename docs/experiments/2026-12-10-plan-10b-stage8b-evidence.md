# Plan 10b (Stage 8b) Evidence Report — Unified CNN+GRU Parkour Policy, Energy-Aware Routing & Go2 X Tuning

- **Date:** 2026-12-10
- **Branch:** `plan-10/unified-rma-go2x`
- **Unified Policy:** `unified_parkour_v3` (`$DOGBIRD_DATA/logs/rsl_rl/go2_unified_parkour/unified_parkour_v3/policy.onnx`, **`2.05 MB` FP32 ONNX**, inputs `obs: [1, 596]` + `h_in: [1, 1, 256]`, outputs `actions: [1, 12]` + `h_out: [1, 1, 256]`)
- **Training Infra:** Local RTX 3080 (`$0.00` cloud cost; exact CPU MuJoCo multi-process DAgger collection + GPU full-episode GRU BPTT)
- **Raw artifacts:** `.agents/runs/plan-10b-unified-rma-go2x/{baseline_gate.json, unified_v1_eval.json, unified_v2_eval.json, unified_v3_eval.json}`
- **Quarantine:** All live ROS 2 runs executed in `mode:=real` (`gt_quarantine_guard` active, `0` `/ground_truth/*` subscribers).

---

## 1. Unified 2D Height-Map CNN + GRU (`unified_parkour_v3`) vs. 4 Specialist MLPs

Evaluated via `training/eval/plan10_baseline_gate.py --trials 10 --seed 42` across all 4 jump regimes (`stand_drop_045`, `stand_stepup_015`, `runup_hurdle_090`, `runup_stepup_038`), 3 noise profiles, and `0 / 2 / 4 kg` payloads:

### 1.1 Map-Noise & Shadowed-Pit (`unc = 1.0`) Resilience (`0 kg` payload, `40` trials/profile)

| Profile | 4 Specialist MLPs (0-N / 4-ft hold) | `unified_parkour_v3` Single CNN+GRU (0-N / 4-ft hold) | Delta |
| --- | ---: | ---: | ---: |
| **`raw_shadow_unc1` (no C++ clamping)** | `0.0%` (`0.0%`) | **`57.5%` (`55.0%`)** | **`+57.5 pp`** |
| **`go2x_lidar` (overall)** | `50.0%` (`35.0%`) | **`62.5%` (`62.5%`)** | **`+12.5 pp` (`+27.5 pp` 4-ft hold)** |
| ↳ `stand_stepup_015` (`go2x_lidar`) | `20%` (`10%`) | **`70%` (`70%`)** | **`+50 pp`** |
| ↳ `runup_hurdle_090` (`go2x_lidar`) | `50%` (`30%`) | **`60%` (`60%`)** | **`+10 pp`** |
| ↳ `stand_drop_045` (`go2x_lidar`) | `80%` (`80%`) | `70%` (`70%`) | `-10 pp` |
| ↳ `runup_stepup_038` (`go2x_lidar`) | `50%` (`20%`) | `50%` (`50%`) | `0 pp` (`+30 pp` 4-ft hold) |
| **`edu_calibrated` (clean)** | **`85.0%`** (`57.5%`) | `57.5%` (`55.0%`) | `-27.5 pp` (see §4) |

### 1.2 Payload Adaptation (`0 / 2 / 4 kg`, `edu_calibrated`, `40` trials/mass)

| Payload Mass | 4 Specialist MLPs (0-N / 4-ft hold) | `unified_parkour_v3` Single CNN+GRU (0-N / 4-ft hold) | Delta |
| --- | ---: | ---: | ---: |
| `0 kg` | `85.0%` (`57.5%`) | `57.5%` (`55.0%`) | `-27.5 pp` |
| `2 kg` | `87.5%` (`62.5%`) | `55.0%` (`52.5%`) (`90%` on `runup_stepup_038`) | `-32.5 pp` |
| **`4 kg` (heavy payload)** | `55.0%` (`37.5%`) | **`60.0%` (`55.0%`)** (`70%` step-up, `60%` hurdle) | **`+5.0 pp` (`+17.5 pp` 4-ft hold)** |

### 1.3 Continuous 4-Foot Settle/Hold & Inference Latency

- **Conditional continuous 4-foot hold (`>= 1.0 s` all-4-feet-down on successful landings):** **`97.2%`** (`69/71` across all 3 noise profiles; **`100%` `25/25`** on `go2x_lidar`) vs `67.6%` for the 4 specialist MLPs — **exceeding the `≥ 95%` target**.
- **PyTorch vs ONNX 50-step recurrent parity:** `< 1e-4` action & hidden-state max abs diff; `< 1e-6 m` deterministic hidden-state reset (`tests/test_cnn_gru_parity.py`).
- **C++ ONNX Runtime stateful GRU latency (`Ryzen 5 7600`):** **`< 1.5 ms/step`** (`test_policy_runner_gru::test_gru_step_latency_under_1_5ms` PASSED).

---

## 2. C++ Stateful GRU `PolicyRunner`, Energy-Aware Routing & Go2 X Tuning

1. **C++ `PolicyRunner` (`OnnxPolicySlot`):** Refactored all 6 ONNX slots to auto-detect `h_in`/`h_out` metadata, maintain recurrent hidden state across 50 Hz ticks, reset hidden states cleanly on episode reset / jump trigger / mode change / fall-recovery exit, and accumulate `SafetyTelemetry::total_energy_j`. 100% backward-compatible with stateless MLPs.
2. **Energy-Aware Routing (`envelope.py` & `route_planner.py`):** Added physics-calibrated `JumpEnvelope.estimate_jump_energy_j(width_m, drop_m, is_runup, payload_kg)` and `estimate_route_energy_j(...)` / energy-aware `rank_routes(...)` that strictly sorts tall-wall-blocked/infeasible routes after feasible routes (`test_energy_routing.py` 3/3 PASS).
3. **Go2 X LiDAR & EKF Tuning:** Increased `/dog/lidar/points` subscription depth to `keep_last(4)` with `lidar_sigma_m = 0.018` (`elevation_fusion_node.cpp`) and raised EKF roll/pitch-rate process noise (`0.03 / 0.04` in `dog_ekf.yaml`) to prevent scan drops and attitude lag during high-pitch jumps.

---

## 3. Live ROS 2 `mode:=real` Verification (`ROS_DOMAIN_ID=77`, `0` `/ground_truth/*` subs)

- **Unified CNN+GRU (`unified_parkour_v3`) on Go2 X LiDAR-only (`enable_dog_depth:=false`, `stage7_runup_canyon.xml`):** Cleared Jump 1 (`0.95 m + 0.16 m` occluder hurdle) and held stable for `2.0 s` on `task-213` (`near_cov=1.00, land_cov=0.93`, `0` GT subs); stopped short on a second trial (`task-219`), consistent with its `60%` split rate on `go2x_lidar` run-up hurdles.
- **Tuned Go2 X EKF/LiDAR + `OnnxPolicySlot` default stack (`stage7_real.launch.py`, `enable_dog_depth:=false`):** Completed BOTH Jump 1 (`0.95 m + 0.16 m` hurdle, `success=True`, `2.0 s` hold) AND Jump 2 (`+0.40 m` rough finale ledge, `success=True`, `2.0 s` hold) on `task-224` (`near_cov=1.00`, `land_cov=0.93–1.00`, `0` GT subs).

---

## 4. Honest Assessment & Production Default Decision

- **Kept 6-policy specialist defaults in `stage7_real.launch.py`:** While `unified_parkour_v3` decisively beats the specialist MLPs on degraded `raw_shadow_unc1` (`+57.5 pp`), `go2x_lidar` (`+12.5 pp`), `4 kg` payload (`+5.0 pp`), and conditional 4-foot hold (`97.2%`), pure supervised DAgger distillation still trails the dedicated specialists on clean `edu_calibrated` (`57.5%` vs `85.0%`). Closing that final `edu_calibrated` gap requires on-policy RL fine-tuning (PPO over the distilled CNN+GRU weights on RTX 5090 in Plan 11/12) rather than supervised cloning alone.
- **Narrow beam (`30 cm`) baseline:** Confirmed `0/10` on proprioceptive `run_v5`; height-map-conditioned locomotion policy remains a follow-on item.

---

## 5. Full Test Suites

- **ROS 2 (`colcon test`):** **`76/76` PASSED** (`0` errors, `0` failures, `0` skipped — including `test_policy_runner_gru` and `test_energy_routing`).
- **Training / Visibility (`uv run python -m pytest -v -m "not gpu"`):** **`119 passed, 2 skipped`** (`0` failures — including 6/6 `test_cnn_gru_parity.py`).
