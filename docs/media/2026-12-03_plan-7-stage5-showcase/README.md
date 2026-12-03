# Stage 5 (Plan 7b) Milestone 1 Showcase & Evidence Media Verification Record

- **Date:** 2026-12-03
- **Branch:** `plan-7b/eval-suite-showcase` (evaluating frozen Plan 7a `main` at `43c4debca85583edbe589911fd29bd299459958a`)
- **Mode:** Strictly **`mode:=real`** (`0` `/ground_truth/*` runtime subscribers, `gt_quarantine_guard` active, zero hardcoded terrain)
- **Verdict:** **PASS**

## Media Artifacts (all `< 1 MB` in git)

| File | Size | Purpose |
| --- | ---: | --- |
| `showcase_real.gif` | `831.2 KiB` (`0.851 MB`) | Web-ready preview of full `mode:=real` mission on `stage4_mission_canyon.xml` (`MISSION_COMPLETE`, `0.295 m` GT target err, `0-N` contact, `3.13 BW` peak foot GRF, `2319 W` peak power, `0` GT subs). Full 1280×400 MP4 (`1.60 MB`) saved outside git at `$DOGBIRD_DATA/videos/dog_and_bird_milestone1_showcase.mp4`. |
| `ablation_bar.png` | `84.4 KB` | 3-way map ablation (`Fused 81%` vs `Bird-only 0%` vs `Dog-only 0%` vs `PIE 0%`, `N = 100`) + live `mode:=real` E2E (`Go2 EDU 80%`, `Go2 X 60%`) with 95% Wilson CIs. |
| `refusal_curve.png` | `81.6 KB` | `6 × 4` live `mode:=real` planner refusal curve at `drop = 0.25 m` overlaid with `config/jump_envelope.yaml`. |
| `hardware_safety.png` | `103.5 KB` | Go2 per-foot landing GRF (`BW`, median + p95) and peak mechanical power (`W` vs `3000 W` ceiling) across split & live E2E runs. |

## What to Look For in `showcase_real.gif`

1. **Opening aerial survey:** Bird climbs and builds `/bird/coarse_map` (grayscale background on the right panel).
2. **Gap A refusal & detour:** Bird scouts Gap A (`0.80 m`), publishes `REFUSE route_A`, and safely detours Dog onto `route_B`.
3. **Blind rough jump over Gap B:** Bird scouts Gap B (`0.45 m / 0.25 m / 0.02 m` rubble), builds source-colored `/fused_map` (Dog = green, Bird = blue, Both = cyan), publishes `JUMP route_B`, and Dog executes a clean `0-N` contact jump.
4. **GPS target arrival & safety HUD:** Dog reaches `(8.2, 0.0)` within `0.295 m` (`≤ 1.0 m` spec); final banner displays live `eval_summary.json` hardware-safety telemetry (`3.13 BW` GRF, `2319 W < 3000 W`, `0` GT subs).

## Full Test Suites at Branch Tip

- **ROS 2 (`colcon test` across all 5 packages):** `53/53` PASS (`0` errors, `0` failures, `0` skipped)
- **Training + telemetry + visibility (`pytest`):** `82/82` non-GPU + `11/11` `test_sim2sim.py` & `test_visibility_rule.py` PASS (`90/90` unique tests, `0` failures)

## Regeneration Commands

```bash
# 1. Split batch + 3-way ablation + PIE + occluded stress slice
cd training && uv run python scripts/eval_stage5_split.py --mode real --num-worlds 100 --num-occluded-stress 10 --out-dir "$DOGBIRD_DATA/eval/stage5_split"

# 2. Live mode:=real E2E batch (20 EDU + 10 Go2 X) + 6x4 refusal sweep
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
python3 ros2_ws/src/dog_bird_bringup/scripts/eval_stage5_e2e_batch.py --mode real --num-edu 20 --num-go2x 10 --out-dir "$DOGBIRD_DATA/eval/stage5_e2e"

# 3. Publication-ready plots
cd training && uv run python scripts/plot_stage5_evidence.py --split-dir "$DOGBIRD_DATA/eval/stage5_split" --e2e-dir "$DOGBIRD_DATA/eval/stage5_e2e"

# 4. Showcase MP4 + <1 MB preview GIF
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
python3 ros2_ws/src/dog_bird_bringup/scripts/record_stage5_showcase.py
```
