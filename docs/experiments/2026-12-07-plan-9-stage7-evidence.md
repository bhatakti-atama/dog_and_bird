# Plan 9 (Stage 7) — Evidence Report: Run-Up Parkour, Dynamic Running & Autonomous Fall Recovery

- **Date:** 2026-12-07
- **Branch:** `plan-9/runup-parkour-recovery`
- **Plan:** [docs/plans/2026-12-05-plan-9-runup-parkour-and-recovery.md](../plans/2026-12-05-plan-9-runup-parkour-and-recovery.md)
- **Baseline Gate:** [docs/experiments/2026-12-05-plan-9-baseline-gate.md](2026-12-05-plan-9-baseline-gate.md)
- **Media:** [docs/media/2026-12-07_plan-9-stage7-runup/README.md](../media/2026-12-07_plan-9-stage7-runup/README.md) (`stage7_runup_recovery.gif`, `850.1 KiB < 1 MB`)
- **Cloud Spend & Teardown:** RunPod pod and 50 GB Network Volume (`dogbird-m2-sprint`) deleted and verified **\$0.00/mo**.

---

## 1. Baseline Gate vs Trained Plan 9 Policies

Per `14-delivery-stages.md`, existing policies (`walk_rough_v2`, `rough_v4`, `stepup_v2`) were tested first on all five Stage 7 regimes and scored **`0/80` (0%)** across `0.90 m + 0.14 m` occluder hurdles, `1.00 m` drop-down gaps, `+0.35 m` rough step-ups, `30 cm` narrow beams, and inverted fall recovery.

Training on RunPod RTX 5090 / RTX PRO 4500 Blackwell (`4,096–8,192` envs) with real Go2 DC-motor limits (`23.5 / 23.5 / 45 N·m`, `30.1 / 30.1 / 15.70 rad/s`), calibrated real-map noise (`map_synthesis.py`), `scan_center` `z = 0.0`, and `3,000 W` power penalty produced:

| Skill / Policy | Task | Evaluation Regime | Result | Peak Power / Notes |
| --- | --- | --- | --- | --- |
| **`recover_v2`** | `DogBird-GO2-FallRecovery` (`8,192` envs, 1,000 iters) | 30 randomized side/inverted tumbles | **100.0% (30/30)** upright (`1.30 s` mean; `0.50 s` on `stage7_runup_canyon.xml`) | **`2,298.5 W`** (`< 3,000 W`), `0` NaNs; verified live auto-recovery in ROS 2 `mode:=real` |
| **`runup_v2`** | `DogBird-GO2-RunUpParkour` (600-iter warm-start from `runup_v1_s42`) | `0.90 m + 0.14 m` hurdle, `1.00 m` drop, `+0.35 m` step-up (10 trials each) | **100.0% (30/30)** strict 0-N clearance (`0` body/knee contact, `0` falls) | Live ROS 2: `1,750–2,281 W`; extreme standalone vaults up to `3,458 W` |
| **`runup_v1_s42`** | `DogBird-GO2-RunUpParkour` (`8,192` envs, 1,800 iters) | Same 30-trial 3-regime suite | **90.0% (27/30)** strict 0-N clearance (`10/10` hurdle, `9/10` drop, `8/10` step-up) | **`2,709.7 W`** (`< 3,000 W`) on `stage7_runup_canyon.xml` Clip 1 (`0-N=True`) |
| **`run_v4`** | `DogBird-GO2-RunBeam` (rough-only warm-start from `walk_rough_v2`) | Rough stone locomotion (`±0.02 m`) | **`1.44 m/s`** rough running (`Mean reward: 103.2`) | **`899.5 W`** (`< 3,000 W`), `0` NaNs; narrow-beam traversal deferred to Plan 10 CNN+GRU |

---

## 2. Live ROS 2 Jazzy `mode:=real` Verification (`0` `/ground_truth/*` Subscribers)

All live runs executed with `gt_quarantine_guard` active (`mode=real`, `0` violations) and the full 5-policy C++ `PolicyRunner` (`walk/run`, `stand_jump`, `step_up`, `runup_jump`, `fall_recovery` with proprioceptive foot-relative height hysteresis).

| Run | Mode / Sensors | Mission State | Target Error | Contact | Peak GRF / Power | Quarantine / RTF |
| --- | --- | --- | --- | --- | --- | --- |
| **Stage 6 Canyon + `recover_v2` (Go2 EDU, 8-cam reels `plan9_runup_reels/`)** | `mode:=real`, L1 LiDAR + D435i | **`MISSION_COMPLETE`** (refused Gap A, jumped Gap B, stepped up Ledge C) | **`0.155 m`** | **0-N** (`no_fc=True`) | **`5.31 BW` / `1,738 W`** | **`0` viols** (`102.14 s` sim) |
| **Stage 6 Canyon + `recover_v2` (Go2 X LiDAR-only)** | `mode:=real`, `enable_dog_depth:=false` | **`MISSION_COMPLETE`** (refused Gap A, jumped Gap B, stepped up Ledge C) | **`0.374 m`** | **0-N** (`no_fc=True`) | **`4.59 BW` / `2,089.6 W`** | **`0` viols** / **`0.99×` RTF** |
| **Stage 7 `stage7_runup_canyon.xml` visibility gate** | Automated `check_scene_visibility()` | **PASS** | — | — | — | `0` Dog L1 & `0` D435i hits on both blind landings |

### Empirical Finding: Real-Mode Bird VIO Drift on `2.2 m` Run-Up Near Edges (Motivating Plans 10 & 12)

On `stage7_runup_canyon.xml` (`0.90 m` gap + `+0.14 m` occluder lip), `runup_v2` cleared the `0.80 m + 0.10 m` variant in live `mode:=real` (`1,820 W`, `0` quarantine violations), proving the full perception → planner → C++ `PolicyRunner` run-up pipeline end-to-end. However, diagnostic frozen maps (`$DOGBIRD_DATA/real_maps/frozen_1796621177380_34619999999_diag_stage7.{npz,json}`) on the full `0.90 m + 0.14 m` hurdle revealed a key perception–control coupling:
- **Landing RMSE:** **`0.53 cm`** (`100%` coverage).
- **Near-edge RMSE:** **`52.2 cm`** (`dog_only_cells = 0`, `bird_only_cells = 23`). Because Go2 stopped `1.6 m` before the cliff and backed up `2.2 m` for the run-up, Dog's L1 LiDAR never locked the near cliff edge; instead, Bird's drifted `/bird/odom` VIO (`+8 cm` in `+X` after `35 s` of flight) shifted both the near cliff (`4.00 → 4.05 m`) and the `+0.14 m` occluder wall (`4.90 → 5.00 m`).
- **Action for Milestone 2:** This real-mode finding directly motivates **Plan 10** (`±10 cm` edge-shift domain randomization + 2D CNN+GRU RMA policy) and **Plan 12** (active Bird viewpoint planning & VIO drift reduction).

---

## 3. Automated Test Suites

- **Training & Visibility (`cd training && uv run python -m pytest -v`):** **`145/145` PASS** (`0` skipped, `0` failed), including `test_cloud_gate.py`, `test_runup_parity.py`, `test_terrains.py`, `test_visibility_rule.py`, `test_physics_parity.py`, and `test_unified_jump_parity.py`.
- **ROS 2 Jazzy (`colcon test && colcon test-result --verbose`):** **`67/67` PASS** (`0` errors, `0` failures, `0` skipped) across all 5 packages (`dog_bird_interfaces`, `dog_bird_perception`, `dog_bird_planner`, `dog_bird_sim`, `dog_bird_bringup`).
