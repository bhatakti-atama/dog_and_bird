# Plan 2 review media: stage 1, vertical jump (`vertical_v8`)

- **Date:** 2026-11-28
- **Branch:** `plan-2/jump-experiment-antigravity`
- **Commit:** `7c78f4960b720698902aeae306ce407966a86c90` (`7c78f49`, "fix(training): add post-landing stability rewards and lower entropy coef")
- **Policy:** `go2_jump_vertical/vertical_v8/2026-11-28_21-41-03_seg0/model_599.pt` under `$DOGBIRD_DATA/logs/rsl_rl/`, trained at the `7c78f49` code state (600 iterations, 4096 envs, warm-started from `vertical_v7`, `njmax=300`, `ccd_iterations=50`, 58,982,400 steps in 6m 10s).
- **Upstream:** `unitree_rl_mjlab` `f954f6e`; mjlab 1.6.0, MuJoCo 3.11.0, MuJoCo Warp 3.11.0

Stage 1 of Plan 2's staged training: on flat ground, the Go2 holds still, gets "go", jumps as high as it can, lands back near its start, and stands still for 2 s continuously. It runs with the real Go2 limits: 23.5 / 23.5 / 45 N·m, 30.1 / 30.1 / 15.7 rad/s, DC-motor torque-speed curve.

## Verification record

This folder stands in for a CI artifact until CI/CD exists.

| Check | Result |
| --- | --- |
| Media rendered at | `7c78f49` (`render_vertical.py` in this folder) |
| Test suite at `7c78f49` | `cd training && PYTHONPATH=.:third_party/unitree_rl_mjlab .venv/bin/python -m pytest -v`: **85 passed**, 9 warnings in 80.07s (2026-11-28, RTX 3080) |
| Jump height (1024 trials, deterministic policy) | Peak base rise: mean **31.2 cm**, median **31.7 cm**, 90th percentile **33.2 cm**, max **34.7 cm** (`mean_successful` **31.2 cm**) |
| Landing | **1024 / 1024** (`100%`) landed upright after a real flight phase (≥ 5 cm of rise) |
| Stand still for 2 s after landing (`jump_success`) | **98.6%** (`success_rate = 0.986328125`), clearing `SUCCESS_RATE_MIN = 0.90`. On a 64-env probe before timeout reset: mean target distance `0.048 m` (max `0.086 m` ≤ `0.15 m`), mean linear speed `0.001 m/s`, all 4 feet down `1.00` |
| **Verdict** | **PASS against Stage 1 goal.** Multi-scale `settle`, `stand_pose`, `post_land_target`, continuous `success_bonus`, and `entropy_coef = 0.002` eliminated post-landing bouncing/drift and lifted deterministic success from `1.1%` (`vertical_v5`) to `98.6%` while raising mean jump height from `20.9 cm` to `31.2 cm` |

## What to look for

- **`vertical_jump_side.mp4`** (6 s, fixed side camera, 161 KB): the Dog holds a steady crouch before `go`, launches vertically, lands on all four feet, and remains completely stationary for the remainder of the episode.
- **`vertical_jump_measurement.png`, left:** peak rise distribution across 1024 trials, tightly concentrated around 30–34 cm (mean `31.2 cm`, max `34.7 cm`), `landed 100%, success 99%`. **Right:** base height for 6 trials. Every trace crouches near −16 cm until its dotted `go` line, spikes to +30–32 cm above start, absorbs landing with at most one small rebound before `t = 2 s`, and stays flat around −6 to −7 cm until episode end.
- **`vertical_training_curve.png`:** stochastic training rollouts hit `landed` ~1.0 by iteration 80, mean peak rise climbs smoothly to ~30 cm by iteration 400, and stochastic episode `success` rises from ~0 to ~0.2–0.3 (under exploration noise `std = 0.15`; deterministic inference is `98.6%`).
- **`vertical_jump_measurement.json`:** the exact 1024-trial numbers above.

## Files

| File | What it shows |
| --- | --- |
| `vertical_jump_side.mp4` | One episode, deterministic policy, fixed world camera from the side, 960×544, 50 fps (164 KB) |
| `vertical_jump_measurement.png` | Histogram of peak base rise (1024 trials), plus base-height traces for 6 trials (81 KB) |
| `vertical_jump_measurement.json` | Landing and success rates, peak-rise statistics |
| `vertical_training_curve.png` | Per-iteration episode means: peak rise, landing and success rates (62 KB) |
| `render_vertical.py` | Script that rendered all outputs (`--step video` runs in a fresh process to avoid Warp multi-env teardown error 700) |

## Regenerate

From `training/`, at `7c78f49`:

```bash
MUJOCO_GL=egl PYTHONPATH=$PWD:$PWD/third_party/unitree_rl_mjlab .venv/bin/python \
    ../docs/media/2026-11-28_plan-2-vertical-jump_7c78f49/render_vertical.py \
    --checkpoint ~/dogbird_data/logs/rsl_rl/go2_jump_vertical/vertical_v8/2026-11-28_21-41-03_seg0/model_599.pt \
    --train-log ../.agents/runs/2026-11-28-plan-2-jump-experiment/t7_vertical8.log \
    --run-label vertical_v8 \
    --out ../docs/media/2026-11-28_plan-2-vertical-jump_7c78f49
```

Training context: `training/README.md`, "Staged training record".
