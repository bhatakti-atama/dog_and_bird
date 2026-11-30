# Plan 3 Task 1: `DogBird-GO2-Walk` (`walk_v1`) Verification Media

- **Date:** 2026-11-30
- **Branch:** `plan-3/sim-ros-bird`
- **Verdict:** **PASS** (10/10 on Plan 3 Task 1 waypoint-and-hold gate; 6/6 on omnidirectional navigation suite vs PIE's 0/6)
- **ONNX policy:** `$DOGBIRD_DATA/logs/rsl_rl/go2_walk/walk_v1/2026-11-30_00-51-48_seg0/policy.onnx`

## What to look for
- [walk_v1_waypoint.mp4](walk_v1_waypoint.mp4) / [walk_v1_waypoint.gif](walk_v1_waypoint.gif): Go2 with real DC-motor limits (`config/robots/go2_edu.yaml`) walks 1.5 m diagonally to `(1.50, 0.20)` with yaw `0.10 rad`, stops within `0.060 m`, and holds still (`0.024 m/s`) for 2.0 s.

## Measurements
- **10-trial waypoint-and-hold gate (≤ 0.10 m, hold < 0.05 m/s):** `walk_v1` **10/10 PASS** (`0.062 m` mean pos err, `0.025 m/s` mean hold speed, `0.15 ms` p50 step) vs `parkour_mjlab` PIE **2/10 FAIL** (`0.101 m` mean pos err, `0.44 ms` p50 step).
- **6-scenario mission suite:** `walk_v1` **6/6 PASS** (straight, offset, 90° turn-in-place, 0.5 m sidestep, 0.5 m backup, L-turn detour) vs PIE **0/6**.
- **Rough-terrain spot check:** `walk_v1` (flat-trained) clears 4 cm rubble (`5.14 s`) without falling and never falls on 8 cm rubble/steps, though PIE clears 8 cm rubble/steps faster (`3.1 s`); a rough-terrain walker will be trained in Plan 5.

## Regeneration
```bash
cd training
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python eval/walk_eval.py \
  --onnx "$DOGBIRD_DATA/logs/rsl_rl/go2_walk/walk_v1/2026-11-30_00-51-48_seg0/policy.onnx" \
  --trials 10 --render-dir ../docs/media/2026-11-30_plan-3-walk-v1
```
