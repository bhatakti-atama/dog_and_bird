# Plan 2 review media: stage 1, vertical jump (`vertical_v5`)

- **Date:** 2026-11-28
- **Branch:** `plan-2/jump-experiment-antigravity`
- **Commit:** `ef1be4ef642f8c6d1070d280c9a2fe7136e73c16` (`ef1be4e`, "fix(training): clip actions, clean warm-start, recoverable settle, 4096 envs")
- **Policy:** `go2_jump_vertical/vertical_v5/2026-11-28_20-52-53_seg0/model_599.pt` under `$DOGBIRD_DATA/logs/rsl_rl/`, trained at the `ef1be4e` code state (600 iterations, 4096 envs, from scratch, `njmax=300`, `ccd_iterations=50`, 58,982,400 steps in 6m 04s).
- **Upstream:** `unitree_rl_mjlab` `f954f6e`; mjlab 1.6.0, MuJoCo 3.11.0, MuJoCo Warp 3.11.0

Stage 1 of Plan 2's staged training: on flat ground, the Go2 holds still, gets "go", jumps as high as it can, lands back near its start, and should stand still for 2 s continuously. It runs with the real Go2 limits: 23.5 / 23.5 / 45 N·m, 30.1 / 30.1 / 15.7 rad/s, DC-motor torque-speed curve.

## Verification record

This folder stands in for a CI artifact until CI/CD exists.

| Check | Result |
| --- | --- |
| Media rendered at | `ef1be4e` (`render_vertical.py` in this folder) |
| Test suite at `ef1be4e` | `cd training && PYTHONPATH=.:third_party/unitree_rl_mjlab .venv/bin/python -m pytest -v`: **84 passed**, 9 warnings in 76.33s (2026-11-28, RTX 3080) |
| Jump height (1024 trials, deterministic policy) | Peak base rise: mean **20.9 cm**, median **21.2 cm**, 90th percentile **27.0 cm**, max **34.7 cm** |
| Landing | **1024 / 1024** (`100%`) landed upright after a real flight phase (≥ 5 cm of rise) |
| Stand still for 2 s after landing (`jump_success`) | **1.1%** (`success_rate = 0.01074`; `mean_successful` peak rise **22.7 cm**). Most trials keep hopping or land > 0.15 m from spawn |
| **Verdict** | **FAIL against the stage goal, PASS as a hold-then-jump.** Compared to `vertical_v2` (14.7 cm mean, 0% true still success), `vertical_v5` holds a steady crouch before `go` and jumps significantly higher (20.9 cm mean, 34.7 cm max), with ~1% settling cleanly. However, `entropy_coef = 0.01` pushed `action std` to 1.48, `settle` (`std = 0.5`) saturates at landing speeds, and `at_target` lacks smooth post-landing distance shaping |

## What to look for

- **`vertical_jump_side.mp4`** (6 s, fixed side camera, 327 KB): the Dog settles into a stable crouch before `go`, launches cleanly into a high vertical jump, and lands—then keeps bouncing rather than holding a still stand.
- **`vertical_jump_measurement.png`, left:** peak rise distribution across 1024 trials, shifted up to 10–35 cm (mean 20.9 cm). **Right:** base height for 6 trials. Every trace holds a flat crouch (~−13 cm) up to the dotted `go` line, spikes +15 to +28 cm above start, and only two traces (green and brown) flatten near −7 cm late in the episode while the others continue bouncing.
- **`vertical_training_curve.png`:** `landed` jumps to ~0.92 around iteration 50; mean peak rise climbs to ~27 cm by iteration 400 and settles near 20 cm by iteration 599, while `success` remains near 0 throughout.
- **`vertical_jump_measurement.json`:** the exact 1024-trial numbers above.

## Files

| File | What it shows |
| --- | --- |
| `vertical_jump_side.mp4` | One episode, deterministic policy, fixed world camera from the side, 960×544, 50 fps (327 KB) |
| `vertical_jump_measurement.png` | Histogram of peak base rise (1024 trials), plus base-height traces for 6 trials (139 KB) |
| `vertical_jump_measurement.json` | Landing and success rates, peak-rise statistics |
| `vertical_training_curve.png` | Per-iteration episode means: peak rise, landing and success rates (69 KB) |
| `render_vertical.py` | Script that rendered all outputs (`--step video` runs in a fresh process to avoid Warp multi-env teardown error 700) |

## Regenerate

From `training/`, at `ef1be4e`:

```bash
MUJOCO_GL=egl PYTHONPATH=$PWD:$PWD/third_party/unitree_rl_mjlab .venv/bin/python \
    ../docs/media/2026-11-28_plan-2-vertical-jump_ef1be4e/render_vertical.py \
    --checkpoint ~/dogbird_data/logs/rsl_rl/go2_jump_vertical/vertical_v5/2026-11-28_20-52-53_seg0/model_599.pt \
    --train-log ../.agents/runs/2026-11-28-plan-2-jump-experiment/t7_vertical5.log \
    --out ../docs/media/2026-11-28_plan-2-vertical-jump_ef1be4e
```

Training context: `training/README.md`, "Staged training record".
