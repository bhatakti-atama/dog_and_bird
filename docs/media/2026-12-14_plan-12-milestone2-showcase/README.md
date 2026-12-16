# Plan 12 (Stage 10) Milestone 2 Showcase Verification Media

- **Date:** 2026-12-15
- **Branch:** `plan-12/active-bird-sim2real`
- **Scene:** `ros2_ws/src/dog_bird_sim/scenes/stage10_m2_showcase_canyon.xml` (`4 cm` continuous `<hfield>` + `1 cm/px` 3-tier `4→8→16 cm` baked desert canyon texture + canyon overhang arch)
- **Live Run Metrics (`mode:=real`, `sim2real_perturb:=true`, `ROS_DOMAIN_ID=77`):**
  - **Go2 EDU:** `MISSION_COMPLETE` in `80.26 s`, `0.477 m` target err, **0-N failure contact**, `2,028 W < 3,000 W`, `0` `/ground_truth/*` subscribers (`gt_quarantine_guard` active).
  - **Go2 X LiDAR-only (`enable_dog_depth:=false`):** `MISSION_COMPLETE`, `0.404 m` target err, **0-N failure contact**, `2,214 W < 3,000 W`, `0.99×` RTF, `0` `/ground_truth/*` subscribers.
- **Full Test Suite Verdict:** **PASS** — `87/87` ROS 2 tests + `129` training non-GPU tests + `3/3` `test_sim2real_parity.py` (including GPU `< 2.0 cm` Stop Point #2 parity).

## Review Media (`< 1 MB` each)

| File | Size | What to look for |
| --- | ---: | --- |
| [stage10_m2_sim2real.gif](stage10_m2_sim2real.gif) | `242 KiB` | Tilt canyon overview: Bird opening survey → Route A (`0.85 m`) refusal → Route B (`Gap B`) blind drop-down jump under `20 ms` delay (`sim2real_parkour_v2_s42`) → Finale Ledge C step-up (`sim2real_stepup_v1`) → GPS target pad (`MISSION_COMPLETE`, 0-N). |
| [stage10_m2_chase.gif](stage10_m2_chase.gif) | `808 KiB` | Close-up Go2 chase camera showing `1 cm/px` 3-tier baked rock textures, upright `run_v5` sprint across continuous `4 cm` `<hfield>`, and both sim-to-real jumps. |

Full 8-camera synchronized `1280×720 @ 30 fps` MuJoCo EGL reels are stored locally (git-ignored) under `media/stage10_m2_reels/` (`01_global_top_view.mp4` through `08_fused_map_2d.mp4`).

## Regeneration Command

```bash
ROS_DOMAIN_ID=77 bash -c "source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash && \
  python3 ros2_ws/src/dog_bird_bringup/scripts/record_showcase_reels.py \
  --launch-file stage10_m2_showcase.launch.py \
  --scene ros2_ws/src/dog_bird_sim/scenes/stage10_m2_showcase_canyon.xml \
  --target-x 8.95 --target-y 0.0 --out-dir media/stage10_m2_reels"
```
