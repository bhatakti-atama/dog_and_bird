# Plan 2 review media: stage 2, flat distance jump (`distance_v5`)

- **Date:** 2026-11-29
- **Branch:** `plan-2/jump-experiment-antigravity`
- **Commit:** `e639001a5312d4dd18e7cd496b03e98a6508e367` (`e639001`, "fix(training): flat-top PMSM curve, mirror symmetry, lean distance rewards, nconmax=24")
- **Policy:** `go2_jump_distance/distance_v5/2026-11-29_13-34-24_seg0/model_999.pt` under `$DOGBIRD_DATA/logs/rsl_rl/`, trained at the `e639001` code state (1000 iterations, 4096 envs, warm-started from `vertical_v12` with `min_std=0.35`, RSL-RL left–right mirror symmetry augmentation + mirror loss, flat-top FOC/PMSM curve, `soft_joint_pos_limit_factor=0.98`, `nconmax=24`, `njmax=300`, `ccd_iterations=50`, 98,304,000 steps in 17m 00s, 0 crashes).
- **Upstream:** `unitree_rl_mjlab` `f954f6e`; mjlab 1.6.0, MuJoCo 3.11.0, MuJoCo Warp 3.11.0

Stage 2 of Plan 2's staged training: on flat ground with a virtual far edge (`0.0–1.5 m` in `0.1 m` curriculum steps), the Go2 holds still, gets "go", launches forward past the virtual far edge, lands within 15 cm of the target, and stands still for 2 s continuously.

## Verification record

This folder stands in for a CI artifact until CI/CD exists.

| Check | Result |
| --- | --- |
| Media rendered at | `e639001` (`render_distance.py` in this folder) |
| Test suite at `e639001` | `cd training && PYTHONPATH=$PWD:$PWD/third_party/unitree_rl_mjlab .venv/bin/python -m pytest -v`: **88 passed**, 9 warnings in 85.08s (2026-11-29, RTX 3080) |
| Overall flat-rule performance (1024 trials, 64/level, deterministic) | `landed` **95.3%**, `jump_success` **94.3%** (90%+ on 12 of 16 levels, 0.0–1.1 m), mean forward travel **1.61 m**, mean peak rise **9.9 cm** |
| Left–right leg symmetry (`lr_rms`) | Pre-jump **0.172 rad**, airborne **0.060 rad** (~3.4°), post-landing **0.525 rad** — ~5× cleaner in flight than `vertical_v12` (`0.303 rad`) and ~36× cleaner than `vertical_v8` (`~2.1 rad`), achieved via `rsl_rl` mirror symmetry with zero symmetry reward terms |
| Single-leap audit (no foot touch inside virtual gap) | **96.9%** at `0.0 m`, **73.4%** at `0.1 m`, **34.4%** at `0.2 m`, **31.3%** at `0.3 m`, **10.9%** at `0.4 m`, **0.0%** at `≥ 0.5 m` (`virtual_gap_touch_rate = 80.9%` overall) |
| **Verdict** | **PARTIAL / DIAGNOSTIC PASS (warm-start ready, not a single-leap upper bound).** Mirror symmetry completely eliminated erratic/crooked launches (`0.060 rad` airborne `lr_rms`) and achieved 94.3% settled flat-rule success. However, because `FlatJumpTerrainCfg` has no virtual-gap foot-contact penalty, the policy learned to **bound/multi-hop** across the solid virtual gap for `≥ 0.2 m`. Ready to warm-start Stage 3 (`DogBird-GO2-StandJump`, real pit) or re-run Stage 2 with a virtual-pit touch penalty. |

## What to look for

- **`distance_jump_side.mp4`** (6 s at `0.50 m` virtual gap, fixed side camera, 960×544, 50 fps, 117 KB): the Dog holds still before `go`, launches forward with clean left–right leg symmetry, takes intermediate bounding contacts on the flat ground across the virtual gap, then lands on target and stands still for the rest of the episode.
- **`distance_jump_measurement.png`, left:** `landed` (green) and flat-rule `success` (blue) stay near 90–100% across `0.0–1.5 m`, while `single-leap success (no gap touch)` (red dashed) drops off past `0.1–0.3 m`, exposing the flat-ground bounding behavior. **Right:** forward displacement `x − spawn_x` for 6 virtual-gap levels (`0.1–1.4 m`), showing clean target tracking and flat post-landing hold.
- **`distance_training_curve.png`:** mean curriculum level climbs smoothly to `3.12` (still rising at iter 999), stochastic `landed` reaches ~99%, and `Mean symmetry loss` converges to `0.0004`.
- **`distance_jump_measurement.json`:** full 16-level breakdown (`landed_rate`, `success_rate`, `single_leap_success_rate`, `virtual_gap_touch_rate`, `mean_dx_m`, `mean_peak_rise_m`, and `lr_rms_rad`).

## Files

| File | What it shows |
| --- | --- |
| `distance_jump_side.mp4` | One episode (`0.50 m` virtual gap), deterministic policy, fixed side camera, 960×544, 50 fps (117 KB) |
| `distance_jump_measurement.png` | Per-level success vs single-leap rate (1024 trials) and forward-travel traces (95 KB) |
| `distance_jump_measurement.json` | Exact per-level and overall metrics |
| `distance_training_curve.png` | Per-iteration curriculum level, landing/success rates, and symmetry loss (80 KB) |
| `render_distance.py` | Script that rendered all outputs |

## Regenerate

From `training/`, at `e639001`:

```bash
MUJOCO_GL=egl PYTHONPATH=$PWD:$PWD/third_party/unitree_rl_mjlab .venv/bin/python \
    ../docs/media/2026-11-29_plan-2-distance-jump_e639001/render_distance.py \
    --checkpoint ~/dogbird_data/logs/rsl_rl/go2_jump_distance/distance_v5/2026-11-29_13-34-24_seg0/model_999.pt \
    --train-log ../.agents/runs/2026-11-28-plan-2-jump-experiment/t7_distance5.log \
    --run-label distance_v5 \
    --out ../docs/media/2026-11-29_plan-2-distance-jump_e639001
```
