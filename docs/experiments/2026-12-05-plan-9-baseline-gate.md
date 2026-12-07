# Plan 9 Task 1 — Baseline Gate Report (Stage 7 Regimes)

**Date:** 2026-12-05  
**Branch:** `plan-9/runup-parkour-recovery`  
**Script:** `training/eval/plan9_baseline_gate.py`  
**Spec rule:** [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md) — measure existing production policies against Stage 7 pass criteria before training new skills.

## Pass Criteria (Stage 7)

1. **Dynamic rough running (`2.0 m/s` cmd, `0.03 m` rough):** sustain `>= 1.50 m/s` without falling (`>= 80%`).
2. **Narrow-beam traversal (`0.30 m` width, `2.5 m` length, `0.02 m` rough):** cross end-to-end without falling (`>= 80%`).
3. **Run-up gap + `+0.14 m` occluder hurdle (`0.90 m` gap, `-0.25 m` drop, `0.02 m` rough):** strict 0-N trunk/knee contact + 2 s upright hold (`>= 75%` IQM).
4. **High rough step-up (`+0.35 m` rise, `0.20 m` gap, `0.02 m` rough):** strict 0-N trunk/knee contact + 2 s upright hold (`>= 75%` IQM).
5. **Autonomous fall recovery (side-roll & inverted tumble on `0.04 m` rough):** self-right to `g_z < -0.92`, `z > 0.28 m` for `0.5 s` within `6.0 s` (`>= 85%`).

## Measured Baseline Results (CPU MuJoCo 3.11.0, Real Go2 DC-Motor Limits)

| Regime | Existing Policy | Trials | Successes | Success Rate | Max Power (W) | Failure Mode / Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `dynamic_run_2.0mps_rough` | `walk_rough_v2` | 10 | 0 | **0.0%** | 525.1 | Speed saturates at `1.23 m/s` (`< 1.50 m/s`) |
| `narrow_beam_0.30m` | `walk_rough_v2` | 10 | 0 | **0.0%** | 515.2 | Wide stance slips off 30 cm beam |
| `runup_gap_0.90m_hurdle_0.14m` | `rough_v4` | 20 | 0 | **0.0%** | 1673.4 | `body_contact:20` (exceeds standing reach + hurdle) |
| `high_stepup_0.35m_gap_0.20m` | `stepup_v2` | 20 | 0 | **0.0%** | 2840.0 | `body_contact:20` (exceeds `+0.20 m` standing ceiling) |
| `fall_recovery_rough_0.04m` | `walk_rough_v2` | 20 | 0 | **0.0%** | 1501.2 | Cannot self-right from side-roll or inverted pose |

## Verdict

**FAIL (0/80 across all 5 regimes).** Proceeding to Task 2 to train `run_v1` (`DogBird-GO2-RunBeam`), `runup_v1` (`DogBird-GO2-RunUpParkour`), and `recover_v1` (`DogBird-GO2-FallRecovery`) on RunPod RTX 5090.
