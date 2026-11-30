# Plan 5 Task 1 Gate: Rough-Landing & Real-Map Baseline (`gap_v4` and PIE)

- **Date:** 2026-11-30
- **Branch:** `plan-5/rough-landings`
- **Calibration output:** [config/map_synthesis_calibration.yaml](../../config/map_synthesis_calibration.yaml) (extracted from all 9 Stage 2 `mode:=real` `.npz` frozen maps in `$DOGBIRD_DATA/real_maps/`)
- **Raw CSVs:** `$DOGBIRD_DATA/eval/plan5_baseline/{gap_v4_rough_baseline,gap_v4_stage2_real_maps,pie_rough_baseline}.csv`

## 1. Real-Map Error Calibration (9 Stage 2 Frozen Maps)

Extracted via `training/eval/calibrate_map_errors.py` across 5 Go2 EDU and 4 Go2 X (LiDAR-only) frozen maps:

| Metric | Measured Value | Notes |
| --- | --- | --- |
| `dog_sigma_m` | `0.0625 m` | Interior Dog-visible RMSE (near-edge / leg-shadow noise) |
| `bird_sigma_m` | `0.0080 m` | Interior Bird-visible landing RMSE |
| `cliff_smear_bias_m` | `-0.1217 m` | Mean downward height bias on 5 cm cliff-boundary cells |
| `cliff_smear_std_m` | `0.2098 m` | Std of vertical-wall smearing at near/far cliff edges |
| `var_floor` / `var_ceil` | `0.00010` / `0.00048` | 5th–95th percentile fused cell variance (`σ ≈ 1.0–2.2 cm`) |
| `hole_rate_near` / `landing` | `0.00` / `0.00` | Readiness gate ensures full coverage on flat Stage 2; synthetic floor (`~2–3%`) retained for rough rubble |
| `freeze_pose_xy_std_m` / `z` / `yaw` | `0.03 m` / `0.015 m` / `0.03 rad` | Conservative bound from Stage 2 EKF (`1.7 cm`) + `40 ms` Bird delay + Bird VIO drift |

## 2. Existing Policy Gate Results (Strict 0-N Contact Rule, 20 Trials/Cell)

### Candidate A: Plan 2 `gap_v4` (CPU MuJoCo ONNX, standing jump)

| Landing Condition (`w ∈ {0.40, 0.50, 0.60}`, `d ∈ {0.15, 0.25, 0.40}`) | Mean Success | Cells ≥ 90% | Verdict |
| --- | --- | --- | --- |
| Flat (`rough = 0.00 m`, `lip = 0.00 m`) | **95.0%** | 8/9 | Reference |
| Rough `0.04 m` (`lip = 0.00 m`) | **17.2%** | **0/9** | **FAIL** |
| Rough `0.08 m` (`lip = 0.00 m`) | **2.2%** | **0/9** | **FAIL** |
| Flat + `0.06 m` far-side occluder lip (`rough = 0.00 m`) | **66.1%** | **1/9** | **FAIL** |
| Rough `0.04 m` + `0.06 m` lip | **22.8%** | **0/9** | **FAIL** |
| Rough `0.08 m` + `0.06 m` lip | **6.1%** | **0/9** | **FAIL** |
| **Stage 2 real `.npz` frozen-map replay** (9 maps, flat `0.50 m / 0.15 m`) | **83.9%** | 4/9 maps | **FAIL** (`< 90%`) |

Failures on real `.npz` maps were `body_contact` (far-edge clips from cliff smearing) and `missed_target`.

### Candidate B: `parkour_mjlab` PIE (`0.08 m` rough landing, `drop = 0.40 m` best case, `1.0 m/s` run-up)

| Gap Width (m) | Flat (`drop = 0.40 m`, Plan 1) | Rough `0.08 m` (`drop = 0.40 m`) | Failure Mode |
| --- | --- | --- | --- |
| 0.20 | 100% | **55%** (`11/20`) | `body_contact` (9) |
| 0.30 | 95% | **50%** (`10/20`) | `body_contact` (10) |
| 0.40 | 0% | **5%** (`1/20`) | `body_contact` (19) |
| 0.50 | 0% | **0%** (`0/20`) | `body_contact` (20) |
| 0.60 | 0% | **0%** (`0/20`) | `body_contact` (20) |

## 3. Gate Verdict

**FAIL for both existing candidates.** Neither `gap_v4` (`2.2%–6.1%` at `0.08 m` roughness, `83.9%` on Stage 2 real `.npz` maps) nor `parkour_mjlab` PIE (`0%–5%` at `0.40–0.60 m` rough) meets the Stage 3 pass criteria (`≥ 90%`).

**Action:** Proceed to Tasks 2–4 — build calibrated fused-map synthesis, benchmark `10 cm` vs `20 cm` rough-landing GPU budgets, and train the full rough-landing jump policy warm-started from `gap_v4`.
