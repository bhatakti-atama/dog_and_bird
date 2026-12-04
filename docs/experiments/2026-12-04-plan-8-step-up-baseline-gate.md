# Plan 8 Task 1 Gate: Existing Policies on Standing Step-Up Ledges & All-Rough Plateaus

- **Date:** 2026-12-04
- **Branch:** `plan-8/step-up-rough-canyon`
- **Plan:** [Plan 8](../plans/2026-12-04-plan-8-step-up-rough-canyon.md)
- **Raw CSVs:** `$DOGBIRD_DATA/offshelf/plan8_rough_v4_stepup_gate.csv`, `$DOGBIRD_DATA/offshelf/plan8_pie_stepup_gate.csv`

## 1. Pass Criteria (`14-delivery-stages.md` gate)
- **Jump policy gate:** `>= 90%` strict 0-N (`is_failure_contact_geom`) on standing step-ups at `rise = 0.20–0.25 m`, `rough = 0.02 m`, `takeoff_rough = 0.015 m` with calibrated fused-map noise (and zero drop-down regression).
- **Walker gate:** `>= 9/10` waypoint-and-hold (`<= 0.10 m` final error, `< 0.05 m/s` 2 s hold) on an all-rough `+/-0.02 m` (`4 cm` peak-to-peak) 20 cm box plateau.

## 2. Results

### 2.1 Standing Jump (`rough_v4`, 20 trials/cell, calibrated map noise) vs `parkour_mjlab` PIE (10 trials/cell, 1.0 m/s run-up)

| Rise (m) | Landing Roughness (m) | `rough_v4` (standing, calibrated map) | `parkour_mjlab` PIE (1.0 m/s run-up) |
| --- | --- | --- | --- |
| 0.15 | 0.00 | **0.0%** (`0/20`, `body_contact:18; timeout:2`) | **100.0%** (`10/10`) |
| 0.15 | 0.02 | **0.0%** (`0/20`, `body_contact:12; timeout:8`) | **90.0%** (`9/10`, `body_contact:1`) |
| 0.20 | 0.00 | **0.0%** (`0/20`, `body_contact:16; moved_before_go:4`) | **30.0%** (`3/10`, `body_contact:7`) |
| 0.20 | 0.02 | **0.0%** (`0/20`, `body_contact:11; moved_before_go:9`) | **50.0%** (`5/10`, `body_contact:5`) |
| 0.25 | 0.00 | **0.0%** (`0/20`, `body_contact:13; moved_before_go:7`) | **40.0%** (`4/10`, `body_contact:6`) |
| 0.25 | 0.02 | **0.0%** (`0/20`, `body_contact:13; moved_before_go:6; timeout:1`) | **0.0%** (`0/10`, `body_contact:10`) |
| 0.30 | 0.00 | **0.0%** (`0/20`, `body_contact:15; moved_before_go:5`) | **0.0%** (`0/10`, `body_contact:10`) |
| 0.30 | 0.02 | **0.0%** (`0/20`, `body_contact:7; moved_before_go:13`) | **0.0%** (`0/10`, `body_contact:10`) |

### 2.2 Rough-Plateau Walking (`walk_rough_v2`, 10 trials, `+/-0.02 m` 20 cm box plateau)

| Policy | Pass Rate | Mean Final Pos Error | Mean 2 s Hold Speed | Verdict |
| --- | --- | --- | --- | --- |
| **`walk_rough_v2`** | **10/10 (100%)** | **0.082 m** (`<= 0.10 m`) | **0.012 m/s** (`< 0.05 m/s`) | **PASS** (no walker retraining needed) |

### 2.3 CPU–Warp Physics Parity (`test_step_up_and_rough_takeoff_parity`)
- Both `rise = 0.20 m` and `rise = 0.25 m` (`rough = 0.02 m, takeoff_rough = 0.015 m`) passed within `< 2.0 cm` (`21/21` terrain + parity tests PASS).

## 3. Gate Decision
- **Jump policy gate: FAIL** (`rough_v4` `0.0%` on all step-ups; PIE drops to `0–50%` at `0.20–0.25 m` rough and `0%` on `>= 0.40 m` drop-down gaps). **Proceed to Task 2:** train `DogBird-GO2-StandJump-Unified` warm-started from `rough_v4` (596-float ABI, zero drop-down regression).
- **Walker gate: PASS** (`walk_rough_v2` `10/10`). Reuse `walk_rough_v2` unchanged for all-rough plateaus.
