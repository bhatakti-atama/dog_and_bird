# Plan 10a (Stage 8a) Evidence Report — Upright Run-Up Hurdle & Rough Step-Up Showcase

**Date:** 2026-12-09
**Branch:** `plan-10a/live-runup-showcase`
**Scene:** `ros2_ws/src/dog_bird_sim/scenes/stage7_runup_canyon.xml` (strict 0-hit visibility verified)
**Quarantine:** `mode:=real`, `gt_quarantine_guard` active, `0` `/ground_truth/*` subscribers

---

## 1. Problem & Tier Escalation

- **Tier 0 (`runup_v2` + pre-runup stand-up handoff + L1 near-edge lock):** Failed live `mode:=real` gate (`runup_v2` fell into pit under `~52 cm` Bird VIO near-edge drift on the `2.2 m` runway).
- **Root causes identified & fixed:**
  1. `RunUpGapTerrainCfg` / `JumpCommandCfg` lacked explicit `spawn_before_edge = 2.2` alignment and `±10 cm` longitudinal height-map edge-shift domain randomization (`map_synthesis.py`).
  2. Initial mixed-column run-up policies (`runup_4090_v1/v2`) crouched low during the approach (`approach_base_height` weight `-20` was dwarfed 200× by progress rewards) and frog-hopped (`mirror_loss_coeff = 1.0`).
  3. Splitting into two dedicated upright specialists (**`DogBird-GO2-RunUpHurdle`** and **`DogBird-GO2-RunUpStepUp`**) with hard anti-crouch termination (`crouch_in_approach`, `base_z < 0.24 m`), `approach_base_height = -120.0`, `approach_flat_orientation = -45.0`, `hip_neutral = 2.0`, `mirror_loss_coeff = 0.25`, and Stage-2 low-entropy polish (`entropy_coef = 0.0002`) eliminated both the crouch and the nose-up wheelie.
  4. On `+0.40 m` step-ups in `mode:=real`, shadowed `NaN` pit cells with `unc = 1.0` injected a `+250 σ` OOD spike into `EmpiricalNormalization` (trained on `config/map_synthesis_calibration.yaml`, `unc ∈ [0.01, 0.022]`). Clamping `unc_out` to `[0.01, 0.025]` and setting missing pit depth to `0.45f` for `runup_stepup` in C++ `PolicyRunner` restored full `mode:=real` clearance.

---

## 2. Trained Policies (Real Go2 DC-Motor Limits Preserved)

| Role | Policy | Task | Training Infra | CPU MuJoCo Verification (10 trials, strict 0-N) |
| --- | --- | --- | --- | --- |
| **Walk / Run** | `run_v5` | `DogBird-GO2-RunBeam` | Local RTX 3080 (`1,024` envs) | Upright `z = 0.31–0.34 m`, `base_height_l2 = -0.033`, `fell_over = 0.000` |
| **Jump 1 (Hurdle / Drop)** | `runup_clean_hurdle_v2` | `DogBird-GO2-RunUpHurdle` | RunPod RTX 4090 (`4,096` envs, Stage 1 + Stage 2 polish) | **`10/10 (100%)`** strict 0-N on `0.90 m + 0.14 m` hurdle, `z = 0.334 m` (min `0.282 m`), pitch `-9.1°` |
| **Jump 2 (High Step-Up)** | `runup_clean_stepup_v1` | `DogBird-GO2-RunUpStepUp` | RunPod RTX 4090 (`4,096` envs, `2,200` iters) | **`10/10 (100%)`** strict 0-N on `+0.38 m` rough ledge (`18/20 = 90%` at `+0.40 m`), `z = 0.362 m`, pitch `+3.4°`, `2,250 W` |

---

## 3. Live ROS 2 `mode:=real` End-to-End Verification

Both robot variants completed the full two-jump run-up canyon mission (`0.90 m + 0.14 m` occluder hurdle + `+0.40 m` rough finale ledge) strictly in `mode:=real` (`0` `/ground_truth/*` subscribers, `gt_quarantine_guard` active):

| Variant | Outcome | Sim Time | Jump 1 (`runup_clean_hurdle_v2`) | Jump 2 (`runup_clean_stepup_v1`) | Strict 0-N (`had_failure_contact`) | Final Target Err | Peak GRF | Peak Power |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| **Go2 EDU** (`enable_dog_depth:=true`) | **`MISSION_COMPLETE`** | `71.3 s` | `PASS` (`2.0 s` hold) | `PASS` (`2.0 s` hold) | **`false` (0-N)** | **`0.083 m`** | `9.63 BW` | **`2,263.7 W`** (`< 3,000 W`) |
| **Go2 X LiDAR-only** (`enable_dog_depth:=false`) | **`MISSION_COMPLETE`** | `71.7 s` | `PASS` (`2.0 s` hold) | `PASS` (`2.0 s` hold) | **`false` (0-N)** | **`0.168 m`** | `6.56 BW` | **`2,578.9 W`** (`< 3,000 W`) |

---

## 4. Test Suites & Review

- **ROS 2 full suite (`colcon test`):** **`71/71` PASSED** (`0` errors, `0` failures, `0` skipped) across all 5 packages (`dog_bird_interfaces`, `dog_bird_perception`, `dog_bird_planner`, `dog_bird_sim`, `dog_bird_bringup`).
- **Training non-GPU suite (`uv run python -m pytest -v -m "not gpu"`):** **`113/113` PASSED** (`0` failures).
- **Fresh-eyes code review:** `0` blockers; all Medium & Minor items resolved (independent `runup_stepup_session_` dispatch, session flag reset, `compute_runup_backfill_u` `-1.75 m` pit-safety margin, `.reshape()` in `map_synthesis.py`, new task registration checks in `test_runup_parity.py`).
