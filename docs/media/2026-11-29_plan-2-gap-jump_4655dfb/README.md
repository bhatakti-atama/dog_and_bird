# Plan 2 review media: stage 3, strict 0-N real-gap standing jump (`gap_v4`)

- **Date:** 2026-11-29
- **Branch:** `plan-2/jump-experiment-antigravity`
- **Commit:** `4655dfb5f5d9bcf404deb393dcfed7b462342f03` (`4655dfb`, "fix(training): strict 0-N gap polish config (entropy_coef=0.001, max_init_terrain_level=5)")
- **Policy:** `go2_stand_jump/gap_v4/2026-11-29_18-23-24_seg0/model_3999.pt` under `$DOGBIRD_DATA/logs/rsl_rl/`, trained at `4655dfb` on **strict 0-N `DogBird-GO2-StandJump`** (4000 iterations, 4096 envs, warm-started from `gap_v3/model_2999.pt`, `entropy_coef=0.001`, `max_init_terrain_level=5`, RSL-RL left–right mirror symmetry, flat-top FOC/PMSM curve, `0.30 m ± 0.08 m` takeoff spawn, un-farmable high-water-mark `best_progress` + `air_progress`; ~75 min total, 0 crashes).
- **Upstream:** `unitree_rl_mjlab` `f954f6e`; mjlab 1.6.0, MuJoCo 3.11.0, MuJoCo Warp 3.11.0

Stage 3 of Plan 2's staged training (**trained and evaluated under strict 0-N `failure_contact` termination**): on the real gap-and-drop terrain (`0.10–1.00 m` gap, `0.05–0.40 m` random drop), the Go2 holds still, gets "go", leaps symmetrically across the pit onto the lower platform with zero trunk/knee contact, and stands still within 15 cm of the target for 2 s.

## Verification record

This folder stands in for a CI artifact until CI/CD exists.

| Check | Result |
| --- | --- |
| Media rendered at | `4655dfb` (videos/plots) + `0c4b513` (Task 10 40-cell CPU & Warp sweep CSVs and `envelope_table.png`) |
| Full test suite at `0c4b513` | `cd training && .venv/bin/python -m pytest -v`: **93 passed**, 11 warnings in 86.86s (2026-11-29, RTX 3080; includes `test_cpu_obs_and_trajectory_match_warp` < 2 cm live jump parity) |
| Official CPU MuJoCo ONNX envelope (`config/jump_envelope.yaml`, 50 trials/cell) | **0.70 m** at `0.05 m` drop (**94%**), **0.60 m at 100%** across all four drops (`0.05, 0.15, 0.25, 0.40 m`), **0.40–0.60 m** at 92–100% across all drops; 35/40 cells agree with Warp within ≤10 pp (all passing cells within 0–4 pp) |
| Strict 0-N eval (640 trials = 64/gap across random `0.05–0.40 m` drops, deterministic) | **Overall: 84.7% strict 0-N success** (`87.8%` landed, `11.1%` `fc_death`). Per gap: `0.10 m` **96.9%**, `0.20 m` **96.9%**, `0.30 m` **93.8%**, `0.40 m` **87.5%**, `0.50 m` **87.5%**, `0.60 m` **79.7%**, `0.70 m` **79.7%**, `0.80 m` **81.2%** (`90.6%` landed), `0.90 m` **79.7%**, `1.00 m` **64.1%** (`70.3%` landed) |
| Left–right leg symmetry (`lr_rms`) | Pre-jump **0.069 rad** (~4.0°), airborne **0.081 rad** (~4.6°), post-landing **0.195 rad** |
| Peak vertical rise during forward leap | **24–28 cm** across `0.40–0.90 m` gaps |
| **Verdict** | **PASS (Plan 2 complete; Go2 confirmed capable — no As2 swap needed).** Go2 clears real drop-down standing gaps up to `0.70 m` (94% at `0.05 m` drop) and `0.60 m` at 100% across all four drops in CPU MuJoCo ONNX under strict 0-N zero trunk/knee contact, with < 2 cm live CPU–Warp parity and `0.081 rad` airborne symmetry. Ready to merge into `main` and proceed to Stage 1 / Plan 3. |

## What to look for

- **`gap_jump_side_0.80m.mp4`** (6 s on a `0.80 m` real gap, strict 0-N `succeeded = True`, 960×544, 50 fps, 136 KB): clean symmetric standing launch, ~26 cm apex rise over the 0.80 m pit, soft zero-contact landing, and 2 s motionless hold.
- **`gap_jump_side_1.00m.mp4`** (6 s on a `1.00 m` real gap, strict 0-N `succeeded = True`, 960×544, 50 fps, 148 KB): full-power standing leap across a 1.00 m pit onto the lower platform with zero trunk/knee contact.
- **`gap_jump_measurement.png`, left:** `landed` (green), `strict 0-N success` (blue), and `failure_contact death` (red dashed) across `0.10–1.00 m` real gaps. **Right:** base world `z` traces across `0.10–1.00 m`.
- **`gap_training_curve.png`:** full 0–3999 iteration curve (`t7_gap4.log` + `t7_gap4_resume.log`), showing curriculum reaching `5.12` and stochastic strict 0-N success reaching `71.4%`.

## Files

| File | What it shows |
| --- | --- |
| `gap_jump_side_0.80m.mp4` | Strict 0-N successful standing jump across a `0.80 m` real gap (136 KB) |
| `gap_jump_side_0.80m.gif` | Animated GIF of the `0.80 m` standing jump for the root `README.md` (299 KB) |
| `gap_jump_side_1.00m.mp4` | Strict 0-N successful standing jump across a `1.00 m` real gap (148 KB) |
| `gap_jump_measurement.png` | Strict 0-N success/landing/contact-death vs gap width (640 trials) + `z` traces (105 KB) |
| `gap_jump_measurement.json` | Exact per-gap metrics |
| `gap_training_curve.png` | Per-iteration curriculum level and episode rates (0–3999 iters, 84 KB) |
| `envelope_table.png` | Side-by-side 40-cell `gap × drop` heatmap: Ours (CPU ONNX), Ours (Warp GPU), and PIE baseline |
| `stand_jump_sweep.csv` / `stand_jump_sweep_warp.csv` | Raw 40-cell × 50-trial CPU and Warp sweep results |
| `render_gap.py` | Script that rendered all outputs |

## Regenerate

From `training/`, at `4655dfb`:

```bash
MUJOCO_GL=egl PYTHONPATH=$PWD:$PWD/third_party/unitree_rl_mjlab .venv/bin/python \
    ../docs/media/2026-11-29_plan-2-gap-jump_4655dfb/render_gap.py \
    --checkpoint ~/dogbird_data/logs/rsl_rl/go2_stand_jump/gap_v4/2026-11-29_18-23-24_seg0/model_3999.pt \
    --train-logs ../.agents/runs/2026-11-28-plan-2-jump-experiment/t7_gap4.log \
                 ../.agents/runs/2026-11-28-plan-2-jump-experiment/t7_gap4_resume.log \
    --run-label gap_v4 \
    --out ../docs/media/2026-11-29_plan-2-gap-jump_4655dfb
```
