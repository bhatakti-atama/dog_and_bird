# Lessons Learned — Plan 11 (Stage 9: Continuous `4 cm` `<hfield>` Biomes & Offline Blender Replay)

**Date:** 2026-12-14  
**Branch:** `plan-11/continuous-biomes-blender`

## 1. Use MuJoCo Native Binary Float32 `.bin` Heightfields (Not PNG)
MuJoCo 3.11.0 downsamples 16-bit PNG heightfields to 8-bit internally (`8.5 mm` quantization error over a `2.5 m` elevation span). Writing `<hfield file="...">` assets in MuJoCo's native little-endian binary format (`<ii` `nrow, ncol` + `<f4` `[nrow * ncol]`) yields **`0.0 mm`** quantization error and bit-exact parity with in-memory `MjSpec.userdata`.

## 2. MuJoCo Warp `<hfield>` Contacts Diverge from CPU on Explosive Push-Off
Even when static drop-settle (`< 2.0 cm`) and `mj_ray` (`< 0.01 cm`) match across all 3 biomes, MuJoCo Warp's `ccd_hfield_kernel` emits `3–6` contacts per foot during explosive takeoff vs CPU MuJoCo's `12–17` prism-triangle contacts, producing `9.72 cm` ballistic divergence. Furthermore, fine `0.04 m` `<hfield>` grids overflow Warp's hardcoded 50-triangle-per-geom limit when Go2's torso touches terrain (`0.12 m` avoids overflow). Empirically, fine-tuning on Warp `<hfield>` regressed CPU `4 cm` `<hfield>` success (`60.0% → 33.3%`). **Rule for Plan 12+:** keep `4 cm` continuous `<hfield>`s for CPU/ROS 2/Blender worlds, and train GPU RL policies on analytic box/hybrid terrains (`0.055 cm` CPU–Warp parity) with slope/height-map DR.

## 3. Keep Continuous `<hfield>` Relief $C^1$-Smooth for Newton Solver Stability
Sharp non-differentiable heightfield features (`np.abs(...)` V-creases in `alpine_scree` or `np.floor(...)` step discontinuities in `urban_rubble`) pinch Go2's `2.2 cm` spherical foot geoms between opposing prism triangles and trigger Newton solver spikes (`P > 1e8 W`). Smooth multi-octave spectral relief fields (`sin`/`cos` ridges and waves) preserve distinct visual/geometric biome character with zero contact explosions (`< 1,920 W` live peak).

## 4. Coarse-Map Gap Detection Needs Lateral Ground Reference & Post-Jump Cooldown
On continuous rough `<hfield>` terrain, Bird's coarse `0.25 m` map can contain Dog's own torso elevation or single-cell stereo noise right in front of Dog, causing false-positive gap triggers. Sampling a lateral `±0.35 m` ground reference, requiring `drop_streak >= 3` / `rise_streak >= 3`, adding a `2.5 s` post-jump cooldown, resuming `FOLLOW_ROUTE` when fine-map analysis reports `"No gap edge detected"`, and giving Bird `6.8 s` scout dwell for full 180° yaw turns eliminated mission stalls across both Desert Canyon and Alpine Scree.

## 5. Split Blender Replay into Two Processes (Python 3.11 MuJoCo → Blender 4.x `bpy`)
System Blender 4.0.2 ships its own embedded Python 3.10 without `mujoco`. Splitting `blender_replay.py` into Stage A (`save_blender_bundle`, run in `training/.venv` to bake `<hfield>` meshes + per-frame world body transforms into `.npz` + `.json`) and Stage B (`blender --background --python`, using only stdlib + `numpy` + `bpy`) works cleanly with zero Blender venv hacks and renders full 90-second missions in ~27 s each under EEVEE.

## 6. Always Run Full `pytest` After Multi-Replacement Edits
An `edit_file` call on `terrains.py` matched a duplicated block from an earlier edit and silently masked `FallRecoveryTerrainCfg.function` until the full non-GPU suite caught `test_fall_recovery_terrain_geometry`. Running the full ROS 2 (`79/79`) and Python (`137/137`) suites before committing caught and eliminated the regression cleanly.

## Open Items Carried Forward
- **Urban Rubble live `mode:=real` capture:** `stage9_urban_rubble.xml` (with dynamic shifting debris), `config/missions/stage9_urban_rubble.yaml`, C++ load test, and blind-landing visibility test all pass; live capture was skipped at the user's request ("skip rubble for now") and can be run anytime with `stage9_biome.launch.py biome:=urban`.
- **RunPod balance (`$6.97`) + 50 GB network volume (`kxhrf5n251`, `EU-RO-1`):** `0` pods running; ready for Plan 12 if GPU burst training is needed.
