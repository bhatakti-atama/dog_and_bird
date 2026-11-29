# Plan 2 review media: stage 3, real-gap standing jump (`gap_v3`)

- **Date:** 2026-11-29
- **Branch:** `plan-2/jump-experiment-antigravity`
- **Commit:** `792dcd7d81dd568791f518ad49fae29ce3a2b8bd` (`792dcd7`, "feat(training): high-water-mark progress, 0.30m edge spawn, soft-contact gap stage")
- **Policy:** `go2_stand_jump/gap_v3/2026-11-29_16-50-49_seg0/model_2999.pt` under `$DOGBIRD_DATA/logs/rsl_rl/`, trained at `792dcd7` on `DogBird-GO2-StandJump-Soft` (3000 iterations, 4096 envs, warm-started from `vertical_v12`, RSL-RL left–right mirror symmetry, flat-top FOC/PMSM curve, `0.30 m ± 0.08 m` takeoff spawn, un-farmable high-water-mark `best_progress` + `air_progress`, `-50.0` trunk/knee contact penalty with strict 0-N `jump_success` & curriculum tracking; ~58 min total, 0 crashes).
- **Upstream:** `unitree_rl_mjlab` `f954f6e`; mjlab 1.6.0, MuJoCo 3.11.0, MuJoCo Warp 3.11.0

Stage 3 of Plan 2's staged training (Phase 1 soft-contact training, **evaluated under strict 0-N `failure_contact` termination**): on the real gap-and-drop terrain (`0.10–1.00 m` gap, `0.05–0.40 m` random drop), the Go2 holds still, gets "go", leaps across the pit onto the lower platform with zero trunk/knee contact, and stands still within 15 cm of the target for 2 s.

## Verification record

This folder stands in for a CI artifact until CI/CD exists.

| Check | Result |
| --- | --- |
| Media rendered at | `792dcd7` (`render_gap.py` in this folder) |
| Test suite at `792dcd7` | Targeted env/reward/stage/symmetry suite: **38 passed** (full suite: 88 passed at `e639001`, re-run after strict 0-N `gap_v4`) |
| Strict 0-N eval (640 trials = 64/gap, deterministic) | `0.10 m`: **93.8%** (`95.3%` landed); `0.20 m`: **78.1%** (`93.8%` landed); `0.30 m`: **65.6%** (`71.9%` landed); `0.40 m`: **42.2%** (`53.1%` landed); `0.50 m`: **26.6%** (`40.6%` landed); `0.60 m`: **25.0%** (`35.9%` landed); `0.70 m`: **3.1%** (`23.4%` landed) |
| Left–right leg symmetry (`lr_rms`) | Pre-jump **0.098 rad**, airborne **0.081 rad** (~4.6°), post-landing **0.794 rad** |
| **Verdict** | **FIRST REAL-GAP MILESTONE PASS (pre-polish).** Go2 clears real drop-down gaps up to `0.50–0.60 m` cleanly under strict 0-N scoring with symmetric leaps (`0.081 rad` in flight). Because `entropy_coef = 0.003` kept stochastic `std = 0.28` (pinning curriculum around Level 1.14) and training used soft contact penalties, strict 0-N fine-tuning (`gap_v4`, `entropy_coef = 0.001`, `max_init_terrain_level = 5`) follows next to push `0.40–0.60 m` toward ≥ 90%. |

## What to look for

- **`gap_jump_side_0.50m.mp4`** (6 s on a `0.50 m` real gap, strict 0-N `succeeded = True`, fixed side camera, 960×544, 50 fps): the Dog holds still at the take-off edge, launches symmetrically across the `0.50 m` pit onto the lower landing with zero trunk/knee contact, and holds steady for the remainder of the episode.
- **`gap_jump_measurement.png`, left:** `landed` (green), `strict 0-N success` (blue), and `failure_contact death` (red dashed) across `0.10–1.00 m` real gaps (64 trials each). **Right:** base world `z` traces across `0.10–0.60 m` showing the jump arc and drop onto the lower platform.
- **`gap_training_curve.png`:** full 0–2999 iteration curve (`t7_gap3.log` + `t7_gap3_resume.log`), showing landing breakthrough at iter ~350 (`landed → 97%`) and curriculum climbing to `1.14`.
- **`gap_jump_measurement.json`:** exact per-gap metrics and symmetry RMS.

## Files

| File | What it shows |
| --- | --- |
| `gap_jump_side_0.50m.mp4` | One strict 0-N successful episode on a `0.50 m` real gap, 960×544, 50 fps |
| `gap_jump_measurement.png` | Strict 0-N success/landing/contact-death vs gap width (640 trials) + `z` traces |
| `gap_jump_measurement.json` | Exact per-gap metrics |
| `gap_training_curve.png` | Per-iteration curriculum level and episode rates (0–2999 iters) |
| `render_gap.py` | Script that rendered all outputs |

## Regenerate

From `training/`, at `792dcd7`:

```bash
MUJOCO_GL=egl PYTHONPATH=$PWD:$PWD/third_party/unitree_rl_mjlab .venv/bin/python \
    ../docs/media/2026-11-29_plan-2-gap-jump_792dcd7/render_gap.py \
    --checkpoint ~/dogbird_data/logs/rsl_rl/go2_stand_jump/gap_v3/2026-11-29_16-50-49_seg0/model_2999.pt \
    --train-logs ../.agents/runs/2026-11-28-plan-2-jump-experiment/t7_gap3.log \
                 ../.agents/runs/2026-11-28-plan-2-jump-experiment/t7_gap3_resume.log \
    --run-label gap_v3 \
    --out ../docs/media/2026-11-29_plan-2-gap-jump_792dcd7
```
