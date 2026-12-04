# Stage 6 Verification Record — All-Rough Textured Canyon & Step-Up Finale (`mode:=real`)

- **Date:** 2026-12-04
- **Branch:** `plan-8/step-up-rough-canyon`
- **Source Commit:** `874c784`
- **Preview GIF:** [`stage6_stepup_real.gif`](stage6_stepup_real.gif) (`599,843 bytes` / `585.8 KiB`, `< 1 MB`, `640×360 @ 8 fps`, 8× timelapse of exact-physics `03_tilt_canyon_overview.mp4`)
- **8-Camera Synchronized HD Reels (`1280×720 @ 30 fps`, outside git):** `$DOGBIRD_DATA/videos/stage6_reels/` (`01_global_top_view.mp4` through `08_fused_map_2d.mp4`, 3,248 frames each from 5,416 exact 50 Hz MuJoCo physics samples)
- **Verdict:** **PASS**

## Full Test-Suite Results at Branch Tip

- **Training & GPU parity (`cd training && uv run python -m pytest -v`):** **119 passed, 0 failed, 0 skipped** (includes `< 2.0 cm` CPU–Warp parity on `rough_v4` drop-down and `stepup_v2` step-up)
- **Scene visibility & all-rough verification (`test_visibility_rule.py`):** **9 passed, 0 failed**
- **ROS 2 Jazzy workspace (`colcon build && colcon test && colcon test-result --verbose`):** **59 passed, 0 errors, 0 failures, 0 skipped**

## Live `mode:=real` Showcase Capture Metrics (`0` `/ground_truth/*` subscribers)

- **State:** `MISSION_COMPLETE` (`108.24 s` sim)
- **GT Target XY Error:** `0.220 m` (on top of elevated Finale Ledge C)
- **Strict 0-N Failure Contact:** `False` (zero trunk/knee contact)
- **Hardware-Safety Telemetry:** Peak foot GRF `4.91 BW`, Peak mechanical power `1895 W` (`< 3000 W` Go2 ceiling)
- **Quarantine Violations:** `0`

## What to Look For

1. Textured desert canyon environment (`canyon_sandstone`, `canyon_rubble`, `canyon_terracotta`, non-colliding canyon rim mesas) with rough 20 cm stone cells across every walkable plateau, detour, gap landing, and finale ledge.
2. Opening aerial survey by Skydio X2, refusal of Gap A (`0.80 m`), rough-plateau detour to Route B, blind 0-N drop-down jump over Gap B (`0.40 m`, `0.25 m` drop, `rough_v4`), rough lower-terrace traversal (`walk_rough_v2`), and blind 0-N standing step-up jump onto Finale Ledge C (`+0.18 m`, `stepup_v2`) to the green GPS target pad.

## Regeneration Steps

```bash
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
python3 ros2_ws/src/dog_bird_bringup/scripts/record_showcase_reels.py \
  --out-dir ~/dogbird_data/videos/stage6_reels \
  --launch-file stage6_rough_stepup.launch.py \
  --scene ros2_ws/src/dog_bird_sim/scenes/stage6_rough_stepup_canyon.xml \
  --target-x 8.95 --target-y 0.0 --timeout-wall-s 180
```
