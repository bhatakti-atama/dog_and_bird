# Plan 12 Task 1 — Zero-Shot Baseline Gate (Sim-to-Real DR & Banked `±15°` Landings)

- **Date:** 2026-12-15
- **Branch:** `plan-12/active-bird-sim2real`
- **Harness:** `training/eval/plan12_baseline_gate.py --trials 20 --seed 42` (CPU MuJoCo, `$0.00` local)
- **Trigger threshold:** `< 80%` strict 0-N success under sim-to-real DR or `±15°` banked landings triggers Task 2 training.
- **Perturbation spec (no payload randomization per locked user decision):**
  - `nominal`: `actuator_delay_steps=0`, `torque_scale=1.0`, `friction_scale=1.0`
  - `delay_20ms`: `actuator_delay_steps=1` (`20 ms` @ 50 Hz), `torque_scale=1.0`, `friction_scale=1.0`
  - `sim2real_dr`: `actuator_delay_steps=1`, `torque_scale ∈ {0.90, 1.10}`, `friction_scale=0.40`
  - `banked_15deg`: `±15°` rolled landing slab (`+15°` / `-15°` split 10/10, diagonal lateral target `±0.25 m`), nominal actuators
  - `banked_15deg_dr`: `±15°` banked landing + `sim2real_dr`

## Results (`N = 20` trials per cell, calibrated EDU map noise, strict 0-N contact)

| Policy / Regime | `nominal` | `delay_20ms` | `sim2real_dr` | `banked_15deg` | `banked_15deg_dr` | Peak Power (nominal / DR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stand_drop_rough_v4` (`0.45 m`, `-0.25 m`) | **65%** (`13/20`) | **0%** (`0/20`) | **0%** (`0/20`) | **0%** (`0/20`) | **0%** (`0/20`) | `2494.6 W` / `3431.1 W` |
| `stand_stepup_stepup_v2` (`+0.15 m` ledge) | **75%** (`15/20`) | **40%** (`8/20`) | **0%** (`0/20`) | **0%** (`0/20`) | **0%** (`0/20`) | `2898.3 W` / `3641.0 W` |
| `runup_hurdle_v2` (`0.90 m + 0.14 m` hurdle) | **90%** (`18/20`) | **5%** (`1/20`) | **0%** (`0/20`) | **0%** (`0/20`) | **0%** (`0/20`) | `3266.9 W` / `4174.9 W` |
| `runup_stepup_v1` (`0.20 m`, `+0.38 m` ledge) | **95%** (`19/20`) | **15%** (`3/20`) | **0%** (`0/20`) | — | — | `2658.0 W` / `2803.7 W` |
| `unified_drop_v3` (CNN+GRU on `0.45 m`) | **60%** (`12/20`) | **0%** (`0/20`) | **0%** (`0/20`) | **0%** (`0/20`) | **0%** (`0/20`) | `2342.1 W` / `2402.5 W` |

## Failure Analysis

1. **1-tick (`20 ms`) actuator latency alone breaks zero-delay policies:** Without latency in training, high-gain PD phase lag immediately destabilizes stance/push-off (`body_contact: 20/20` on `rough_v4`, `19/20` on `runup_hurdle_v2`, `17/20` on `runup_stepup_v1`, `19/20` on `unified_drop_v3`).
2. **Combined sim-to-real DR (`20 ms` delay + `±10%` torque + `0.40` friction) yields `0/100` across all 5 policies** and pushes peak mechanical power above Go2's `3,000 W` working ceiling on `rough_v4`, `stepup_v2`, and `runup_hurdle_v2`.
3. **`±15°` banked landings yield `0/80` even with nominal actuators:** Policies trained solely on level slabs slide down-slope (`missed_target`, `unstable_after_landing`) or strike the tilted slab with knees/calves (`body_contact`).

## Task 2 Trigger Decision

**TRIGGERED (`FAIL`, 0% < 80% threshold across every perturbed and banked cell).** Proceed to Plan 12 Task 2:
- Add analytic `BankedChainedTerrainCfg` (`±15°` tilted landing slabs + chained stepping-stone sequences, `< 2.0 cm` CPU–Warp parity).
- Add 1–2 tick (`20–40 ms`) action-delay ring buffer + motor torque scale `[0.90, 1.10]` + foot friction `[0.35, 1.15]` DR in Warp training (`jump_mdp.py`, `sim2real_parkour.py`).
- Train sim-to-real hardened policies (`DogBird-GO2-Sim2Real-Parkour`) and verify `< 2.0 cm` CPU–Warp parity + `≥ 85%` IQM (3 seeds) + `< 3,000 W` peak power.
