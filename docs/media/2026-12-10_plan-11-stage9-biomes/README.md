# Plan 11 (Stage 9) Verification Media — Continuous `4 cm` `<hfield>` Biomes & Offline Blender Replay

**Date:** 2026-12-14  
**Branch:** `plan-11/continuous-biomes-blender`  
**Verdict:** **PASS** (live `mode:=real` verified on `desert_edu`, `desert_go2x`, and `alpine_edu`; `0` `/ground_truth/*` subscribers; `0-N` failure contact; `< 3,000 W`; offline Blender 4.0.2 EEVEE replay verified on both Desert Canyon and Alpine Scree traces; Urban Rubble live capture deferred per user instruction).

## Tracked Preview GIFs (`< 1 MB` each)

| File | Size | Source | What to Inspect |
| --- | ---: | --- | --- |
| [`stage9_desert_hfield_real.gif`](stage9_desert_hfield_real.gif) | `272 KB` | `media/stage9_reels/desert_go2x/03_tilt_canyon_overview.mp4` | Live `mode:=real` continuous `4 cm` `<hfield>` Desert Canyon with `1 cm/px` 3-tier (`4 cm → 8 cm → 16 cm`) sandstone/cliff textures (`0-N` contact, `1,906 W`, `0` GT subs). |
| [`stage9_alpine_scree_real.gif`](stage9_alpine_scree_real.gif) | `276 KB` | `media/stage9_reels/alpine_edu/03_tilt_canyon_overview.mp4` | Live `mode:=real` continuous `4 cm` `<hfield>` Alpine Scree with `1 cm/px` 3-tier (`4 cm → 8 cm → 16 cm`) granite/slate textures (`0-N` contact, `0.464 m` err, `1,852 W`). |

## Untracked HD Reels & Blender Renders (Local / `$DOGBIRD_DATA`)

- **MuJoCo EGL 8-cam `1280×720 @ 30 fps` reels + `render_trace.bin`:**
  - `media/stage9_reels/desert_edu/` (`MISSION_COMPLETE` in `92.14 s` sim, `0.319 m` err, `0-N`, `1,913 W`, `0` quarantine violations)
  - `media/stage9_reels/desert_go2x/` (`MISSION_COMPLETE` in `94.74 s` sim, `0.537 m` err, `0-N`, `1,906 W`, `0` quarantine violations)
  - `media/stage9_reels/alpine_edu/` (`MISSION_COMPLETE` in `86.94 s` sim, `0.464 m` err, `0-N`, `1,852 W`, `0` quarantine violations)
- **Offline Blender 4.0.2 EEVEE renders (`960×540 @ 15 fps`):**
  - `media/stage9_blender/desert_eevee.mp4` (`1.7 MB`)
  - `media/stage9_blender/alpine_eevee.mp4` (`1.2 MB`)

## Regeneration Commands

```bash
# 1. Regenerate Stage 9 scenes & binary float32 .bin heightfields
cd training && uv run python scripts/generate_stage9_scenes.py

# 2. Run live mode:=real Stage 9 capture (isolated ROS_DOMAIN_ID=77)
ROS_DOMAIN_ID=77 ros2 launch dog_bird_bringup stage9_biome.launch.py \
  biome:=desert mode:=real enable_dog_depth:=true \
  render_trace_path:=media/stage9_reels/desert_edu/render_trace.bin

# 3. Render offline Blender 4.0.2 EEVEE replay from render_trace.bin
cd training && uv run python scripts/blender_replay.py \
  --scene ../ros2_ws/src/dog_bird_sim/scenes/stage9_desert_hfield.xml \
  --trace ../media/stage9_reels/desert_edu/render_trace.bin \
  --biome desert_canyon --engine BLENDER_EEVEE --width 960 --height 540 --fps 15 \
  --out ../media/stage9_blender/desert_eevee.mp4
```
