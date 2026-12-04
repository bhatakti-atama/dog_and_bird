# Plan 8 (Stage 6) Evidence Report — All-Rough Textured Canyon & Step-Up Finale

**Date:** 2026-12-04  
**Branch:** `plan-8/step-up-rough-canyon`  
**Policies:**
- Drop-down jump: `rough_v4` (`$DOGBIRD_DATA/logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx`, 596-float ABI)
- Step-up ledge jump: `stepup_v2` (`$DOGBIRD_DATA/logs/rsl_rl/go2_step_up/stepup_v2/2026-12-04_18-19-40_seg0/policy.onnx`, identical 596-float ABI, dispatched inside `PolicyRunner` when `target.z > takeoff_ground_z + 0.05`)
- Rough walker: `walk_rough_v2` (`$DOGBIRD_DATA/logs/rsl_rl/go2_walk_rough/walk_rough_v2/2026-12-01_01-41-49_seg0/policy.onnx`)

---

## 1. Baseline Gate Summary (Task 1)

Full report: [2026-12-04-plan-8-step-up-baseline-gate.md](2026-12-04-plan-8-step-up-baseline-gate.md).

- **`rough_v4` on standing step-ups (`0.15–0.30 m`):** `0/160` (`0.0%`) → **FAIL**, justifying Task 2 step-up training.
- **`parkour_mjlab` PIE (1.0 m/s run-up) on step-ups (`is_failure_contact_geom`):** `100%/90%` at `0.15 m`, `30%/50%` at `0.20 m`, `40%/0%` at `0.25 m`, `0%` at `0.30 m`.
- **`walk_rough_v2` on `±0.02 m` all-rough plateau:** **10/10 PASS** (`0.082 m` mean err, `0.012 m/s` hold) → no walker retraining needed.

---

## 2. Policy Architecture Decision: Unified MLP vs Dual-Skill ONNX Dispatch (Task 2)

Two unified-MLP attempts (596-float `[512, 256, 128]` MLP trained jointly on drop-down gaps + upward step-ups at `num_envs = 1024`) both failed the zero drop-down regression gate due to opposing motor synergies (pitch-forward drop-down vs pitch-back vertical step-up):

| Policy | Warm-Start | Drop-Down (`0.25 m` drop, `0.02 m` rough) | Step-Up (`+0.20 m`, `0.02 m` rough) | CPU–Warp Parity | Outcome |
| --- | --- | --- | --- | --- | --- |
| `unified_z0_v2` | Scratch (6,500 iters) | `40–75%` (regressed from `rough_v4`'s `90–100%`) | `65%` strict (`100%` 0-N) | `< 2.0 cm` PASS | Failed zero-regression gate & live Gap B |
| `unified_v3` | `rough_v4` (2,800 iters) | `34–68%` (regressed from `rough_v4`'s `90–100%`) | `46%` strict (`64%` 0-N) | `< 2.0 cm` PASS | Failed zero-regression gate |
| **`rough_v4` + `stepup_v2`** | Dual-skill dispatch (`PolicyRunner`) | **`90–100%`** (`rough_v4` untouched, **0% regression**) | **`92–100%` 0-N upright** (`30–76%` continuous 4-foot hold) | **`< 2.0 cm` PASS** | **Selected (user approved)** |

### `stepup_v2` CPU MuJoCo 50-Trial/Cell Sweep (`takeoff_rough = 0.015 m`, calibrated map noise)

| Rise (m) | Gap (m) | Landing Rough (m) | 0-N Upright Landing (within 0.15 m) | Strict 2.0 s 4-Foot Hold | Med Foot GRF (BW) | Max Power (W) |
| --- | --- | --- | --- | --- | --- | --- |
| `0.15` | `0.00` | `0.00` | `46/50` (`92.0%`) | `19/50` (`38.0%`) | `4.46` | `3828` |
| `0.20` | `0.00` | `0.00` | **`50/50` (`100.0%`)** | `38/50` (`76.0%`) | `4.03` | `3055` |
| `0.15` | `0.00` | `0.02` | **`48/50` (`96.0%`)** | `22/50` (`44.0%`) | `4.69` | **`2575`** |
| `0.20` | `0.00` | `0.02` | **`46/50` (`92.0%`)** | `15/50` (`30.0%`) | `4.35` | **`2696`** |
| `0.25` | `0.00` | `0.02` | `30/50` (`60.0%`) | `10/50` (`20.0%`) | `3.34` | `2558` |
| `0.30` | `0.00` | `0.02` | `5/50` (`10.0%`) | `2/50` (`4.0%`) | `2.30` | `3188` |
| `0.15–0.30` | `0.10` | `0.00–0.04` | `0–4%` | `0–2%` | — | Refused |

*Note:* `config/jump_envelope.yaml` preserves `rough_v4`'s full 3D drop-down envelope untouched and enables flush step-ups (`gap_width = 0.0 m`) up to `rise = 0.20 m` on `rough ∈ {0.00, 0.02} m` (`-0.25`, `-0.30`, `rough = 0.04`, and `gap_width > 0` are marked `-1.0` refused).

---

## 3. Live `mode:=real` Stage 6 E2E Verification (Task 5)

All three live ROS 2 runs executed with `mode:=real`, `gt_quarantine_guard` active (`0` `/ground_truth/*` subscribers), real EKF + AprilTag + L1 LiDAR + Bird stereo depth fusion, and textured all-rough Stage 6 canyon scenes (`stage6_rough_stepup_canyon.xml` / `stage6_stepup_refusal_canyon.xml`):

| Run | Robot Mode | Scene | Final State | Frozen Maps | GT Target XY Err | Final Ground Z | 0-N Contact | Peak GRF (BW) | Peak Power (W) | RTF | GT Subs | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `stage6_edu` | Go2 EDU (LiDAR + D435i) | `stage6_rough_stepup_canyon.xml` | **`MISSION_COMPLETE`** | **2** (Gap B + Ledge C) | **`0.437 m`** | **`-0.071 m`** (on Ledge C) | **YES (0-N)** | `4.83` | **`2058.8`** (`< 3000`) | `0.99×` | **0** | **PASS** |
| `stage6_go2x` | Go2 X (LiDAR-only) | `stage6_rough_stepup_canyon.xml` | **`MISSION_COMPLETE`** | **2** (Gap B + Ledge C) | **`0.425 m`** | **`-0.073 m`** (on Ledge C) | **YES (0-N)** | `6.58` | **`1875.7`** (`< 3000`) | `0.99×` | **0** | **PASS** |
| `stage6_refusal` | Go2 EDU (negative control) | `stage6_stepup_refusal_canyon.xml` (`+0.50 m` ledge) | **`MISSION_INFEASIBLE`** | **1** (Gap B only; **0** step-up jumps) | `1.735 m` (stopped at foot of Ledge C) | `-0.265 m` (lower terrace) | **YES (0-N)** | `2.88` | **`1869.4`** (`< 3000`) | `0.99×` | **0** | **PASS** |

**Autonomous decision sequence verified in live `mode:=real`:**
1. `WAIT_FOR_LOCK -> SURVEY -> RETURN_FROM_SURVEY -> RANK_ROUTES` (Bird maps `1,844–1,870` coarse cells across the textured canyon).
2. `SCOUT_GAP` on Route A (Gap A = `0.80 m`) → **`REFUSE`** (`0.80–0.85 m > 0.50 m`).
3. Detour across `±0.015 m` rough plateau (`walk_rough_v2`) → `SCOUT_GAP` on Route B (Gap B = `0.40 m`, drop `0.25 m`, rough `±0.02 m`) → **`JUMP`** (`rough_v4` clears Gap B with 0-N contact).
4. Walk across `±0.015 m` rough lower terrace → `SCOUT_GAP` on Finale Ledge C:
   - In `stage6_rough_stepup_canyon.xml` (`+0.18 m` nominal, `±0.02 m` rough): Bird re-anchors fine map to `(8.70, -0.05)`, measures flush step-up (`w = 0.00 m, drop = -0.20..-0.21 m`), accepts **`JUMP`**, `PolicyRunner` dispatches **`stepup_v2`**, Dog climbs onto Finale Ledge C with 0-N contact → **`MISSION_COMPLETE`**.
   - In `stage6_stepup_refusal_canyon.xml` (`+0.50 m` ledge, identical `seed = 6` terrain): Bird scouts Finale Ledge C → **`REFUSE`** (`route_B_gap_3`) → **`MISSION_INFEASIBLE`** (`0` step-up jumps attempted).
