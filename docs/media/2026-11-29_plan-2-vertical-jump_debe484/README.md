# Plan 2 review media: stage 1, vertical jump (`vertical_v12`)

- **Date:** 2026-11-29
- **Branch:** `plan-2/jump-experiment-antigravity`
- **Commit:** `debe484f36a5de4188c4badf8c9920200c9acefe` (`debe484`, "fix(training): add leg symmetry, hip neutral, and warm-start min_std")
- **Policy:** `go2_jump_vertical/vertical_v12/2026-11-28_22-41-36_seg0/model_799.pt` under `$DOGBIRD_DATA/logs/rsl_rl/`, trained at the `debe484` code state (800 iterations, 4096 envs, warm-started from `vertical_v10` with `min_std=0.35`, `njmax=300`, `ccd_iterations=50`, 78,643,200 steps in 8m 37s).
- **Upstream:** `unitree_rl_mjlab` `f954f6e`; mjlab 1.6.0, MuJoCo 3.11.0, MuJoCo Warp 3.11.0

Stage 1 of Plan 2's staged training: on flat ground, the Go2 holds still, gets "go", jumps as high as it can, lands back near its start, and stands still for 2 s continuously. It runs with the real Go2 limits: 23.5 / 23.5 / 45 N·m, 30.1 / 30.1 / 15.7 rad/s, DC-motor torque-speed curve.

## Verification record

This folder stands in for a CI artifact until CI/CD exists.

| Check | Result |
| --- | --- |
| Media rendered at | `debe484` (`render_vertical.py` in this folder) |
| Test suite at `debe484` | `cd training && PYTHONPATH=.:third_party/unitree_rl_mjlab .venv/bin/python -m pytest -v`: **85 passed**, 9 warnings in 77.59s (2026-11-29, RTX 3080) |
| Jump height (1024 trials, deterministic policy) | Peak base rise: mean **25.3 cm**, median **25.6 cm**, 90th percentile **27.1 cm**, max **28.9 cm** (`mean_successful` **25.3 cm**) |
| Landing | **1024 / 1024** (`100%`) landed upright after a real flight phase (≥ 5 cm of rise) |
| Stand still for 2 s after landing (`jump_success`) | **99.5%** (`success_rate = 0.9951171875`), clearing `SUCCESS_RATE_MIN = 0.90`. Pre-jump and in-flight left–right symmetry `lr_rms` improved from `~2.1` (`vertical_v8`) to `0.287 / 0.303` (`p50`) |
| **Verdict** | **PASS against Stage 1 goal.** Highest success rate yet (**99.5%**), zero post-landing rebounds across all 6 plotted traces, and substantially cleaner pre-jump/in-flight symmetry (`lr_rms` down ~7× vs `v8`), while keeping `fine_std = 0.28 rad` rough-cell slack on `stand_pose` |

## What to look for

- **`vertical_jump_side.mp4`** (6 s, fixed side camera, 169 KB): the Dog holds a clean pre-jump crouch, launches straight up, lands softly without bouncing, and stands tall and stationary for the remainder of the episode (one rear leg still tucks slightly forward at rest in `env 0`, a mild remnant from `v5–v8`).
- **`vertical_jump_measurement.png`, left:** peak rise distribution across 1024 trials, tightly grouped around 22–28 cm (mean `25.3 cm`, max `28.9 cm`), `landed 100%, success 100%` (rounded from `99.5%`). **Right:** base height for 6 trials. Every trace crouches around −11 cm until its dotted `go` line, peaks at +23–27 cm above start, sticks the landing with **no bounce**, and holds steady near −2 to −5 cm until episode end.
- **`vertical_training_curve.png`:** stochastic training rollouts hit `landed` ~1.0 by iteration 100, mean peak rise stabilizes around `24–27 cm`, and stochastic episode `success` reaches `~0.4–0.5` (deterministic inference is `99.5%`).
- **`vertical_jump_measurement.json`:** the exact 1024-trial numbers above.

## Files

| File | What it shows |
| --- | --- |
| `vertical_jump_side.mp4` | One episode, deterministic policy, fixed world camera from the side, 960×544, 50 fps (173 KB) |
| `vertical_jump_measurement.png` | Histogram of peak base rise (1024 trials), plus base-height traces for 6 trials (80 KB) |
| `vertical_jump_measurement.json` | Landing and success rates, peak-rise statistics |
| `vertical_training_curve.png` | Per-iteration episode means: peak rise, landing and success rates (77 KB) |
| `render_vertical.py` | Script that rendered all outputs (`--step video` runs in a fresh process to avoid Warp multi-env teardown error 700) |

## Regenerate

From `training/`, at `debe484`:

```bash
MUJOCO_GL=egl PYTHONPATH=$PWD:$PWD/third_party/unitree_rl_mjlab .venv/bin/python \
    ../docs/media/2026-11-29_plan-2-vertical-jump_debe484/render_vertical.py \
    --checkpoint ~/dogbird_data/logs/rsl_rl/go2_jump_vertical/vertical_v12/2026-11-28_22-41-36_seg0/model_799.pt \
    --train-log ../.agents/runs/2026-11-28-plan-2-jump-experiment/t7_vertical12.log \
    --run-label vertical_v12 \
    --out ../docs/media/2026-11-29_plan-2-vertical-jump_debe484
```

Training context: `training/README.md`, "Staged training record".
