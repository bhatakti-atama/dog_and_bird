# Plan 2 review media: stage 1, the vertical jump

- **Date:** 2026-11-28
- **Branch:** `plan-2/jump-experiment`
- **Commit:** `1af5b02f141b3e749807a85659e1c43b89e9e14d` (`1af5b02`, "docs(training): vertical stage jumps (0.15-0.18 m mean rise, 77% success)")
- **Policy:** `go2_jump_vertical/vertical_v2/2026-11-28_19-14-51_seg0/model_999.pt` under `$DOGBIRD_DATA/logs/rsl_rl/`, trained at `71092e1` (1000 iterations, 1024 envs, from scratch). The code it ran is unchanged at `1af5b02`.
- **Upstream:** unitree_rl_mjlab `f954f6e`; mjlab 1.6.0, MuJoCo 3.11.0, MuJoCo Warp 3.11.0

Stage 1 of Plan 2's staged training (the plan's "Revision 1"): on flat ground, the Go2 holds
still, gets "go", jumps as high as it can, lands back near its start, and should stand
still for 2 s. It runs with the real Go2 limits: 23.5 / 23.5 / 45 N·m, 30.1 / 30.1 / 15.7 rad/s,
DC-motor torque-speed curve.

## Verification record

This folder stands in for a CI artifact until CI/CD exists.

| Check | Result |
| --- | --- |
| Media rendered at | `1af5b02` |
| Test suite at the branch tip `1af5b02` | `cd training && uv run pytest -q`: **78 passed**, 9 warnings (2026-11-28, RTX 3080) |
| Jump height (1024 trials, deterministic policy) | Peak base rise: mean **14.7 cm**, median 15.7 cm, 90th percentile 17.8 cm, max **20.1 cm** |
| Landing | 1024 / 1024 landed upright after a real flight phase (≥ 5 cm of rise) |
| Stand still for 2 s after landing | **Not met.** The Dog keeps hopping for the rest of the episode and slowly turns |
| **Verdict** | **FAIL against the stage goal, PASS as a jump.** The Go2 makes real vertical jumps of about 15 cm with the real motor limits, but it doesn't settle. The logged 100% "success" is wrong: the stability check only tested that the Dog stayed upright, and hopping in place is upright. Fix: stability must mean standing still (next run, `vertical_v3`) |

## What to look for

- **`vertical_jump_side.mp4`** (6 s, fixed side camera): the Dog stands, crouches slightly, and
  leaves the ground with all four feet (clearest at about 1.5 s), then keeps hopping and turns
  until it faces the other way. The hopping is the defect.
- **`vertical_jump_measurement.png`, left:** peak rise across 1024 trials. Most trials rise
  15–18 cm, with a tail down to 8 cm. **Right:** base height for 6 trials. One jump soon after
  each dotted go line, **then continuous hopping until 6 s**. A settled Dog would show one
  spike and then a flat line.
- **`vertical_training_curve.png`:** learning starts near iteration 170. Peak rise climbs to
  about 18 cm by iteration 400, then settles near 15–16 cm while the logged success rises.
  The policy trades height for consistency.
- **`vertical_jump_measurement.json`:** the numbers above.

## Files

| File | What it shows |
| --- | --- |
| `vertical_jump_side.mp4` | One episode, deterministic policy, fixed world camera from the side, 960×540, 50 fps |
| `vertical_jump_measurement.png` | Histogram of peak base rise (1024 trials), plus base-height traces for 6 trials |
| `vertical_jump_measurement.json` | Landing and success rates, peak-rise statistics |
| `vertical_training_curve.png` | Per-iteration episode means: peak rise, landing and logged success rates |
| `render_vertical.py` | The script that made all four |

The measurement uses play settings: no observation noise, and the episode's first 6 s
(300 steps). "Peak rise" is the base's highest point above its start pose during the episode,
so it counts the highest of the repeated hops, not only the first jump.

## Regenerate

From `training/`, at the commit above:

```bash
MUJOCO_GL=egl uv run python ../docs/media/2026-11-28_plan-2-vertical-jump_1af5b02/render_vertical.py \
    --checkpoint ~/dogbird_data/logs/rsl_rl/go2_jump_vertical/vertical_v2/2026-11-28_19-14-51_seg0/model_999.pt \
    --train-log <the vertical_v2 training log>
```

It writes to `~/dogbird_data/media/plan2_vertical/`. Copy the outputs into this folder.
Training context: `training/README.md`, "Staged training record".
