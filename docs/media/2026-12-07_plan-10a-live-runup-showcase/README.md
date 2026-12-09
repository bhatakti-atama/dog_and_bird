# Plan 10a (Stage 8a) Verification Media — Live `mode:=real` Upright Run-Up Hurdle & Rough Step-Up Showcase

**Date:** 2026-12-09
**Branch:** `plan-10a/live-runup-showcase`
**Mode:** Full `mode:=real` (`0` `/ground_truth/*` subscribers, `gt_quarantine_guard` active)
**Scene:** `ros2_ws/src/dog_bird_sim/scenes/stage7_runup_canyon.xml`

## Preview GIFs (`< 1 MB`)

### Tilt Canyon Overview (`03_tilt_canyon_overview.mp4`)

![Stage 8a mode:=real upright run-up hurdle & rough step-up finale (tilt overview)](stage8a_live_runup_tilt.gif)

- **File:** `stage8a_live_runup_tilt.gif` (`881.1 KiB` `< 1 MB`, `640px @ 12 fps`)

### Side-Tracking View

![Stage 8a mode:=real upright run-up hurdle & rough step-up finale (side view)](stage8a_live_runup_real.gif)

- **File:** `stage8a_live_runup_real.gif` (`836.7 KiB` `< 1 MB`, `320px @ 8 fps`)
- **Capture metrics (`eval_clean_duo_edu_v5`):**
  - **Outcome:** `MISSION_COMPLETE` in `71.3 s` sim time
  - **Jump 1 (`0.90 m + 0.14 m` occluder hurdle):** `runup_clean_hurdle_v2` → `PASS` (`0-N` contact, `2.0 s` hold)
  - **Jump 2 (`+0.40 m` rough finale ledge):** `runup_clean_stepup_v1` → `PASS` (`0-N` contact, `2.0 s` hold)
  - **Strict 0-N failure contact:** `had_failure_contact = false` across the entire mission
  - **Final GPS target error:** `0.083 m` (`final_dog_xyz = [9.871, 0.026, 0.343]`)
  - **Peak mechanical power:** `2,263.7 W` (`< 3,000 W` real Go2 ceiling)
  - **GT quarantine:** `0` unauthorized `/ground_truth/*` subscribers

## 8 Synchronized `1280×720 @ 30 fps` Showcase Reels (`$DOGBIRD_DATA/videos/stage8a_runup_reels/`)

All 8 reels share the exact same `2,279`-frame (`76.0 s`) timeline rendered from `render_trace.bin` (`0.0 mm` ground penetration):

- `01_global_top_view.mp4` (`4.86 MB`)
- `02_side_view_gap_b.mp4` (`2.80 MB`)
- `03_tilt_canyon_overview.mp4` (`5.75 MB`)
- `04_dog_chase_follow.mp4` (`40.49 MB`)
- `05_gap_b_landing_closeup.mp4` (`3.15 MB`)
- `06_bird_gimbal_rgb.mp4` (`71.20 MB`)
- `07_dog_front_rgb.mp4` (`20.59 MB`)
- `08_fused_map_2d.mp4` (`1.16 MB`)
