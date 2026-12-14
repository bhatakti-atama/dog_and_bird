# Plan 11 (Stage 9) Evidence Report — Continuous `4 cm` `<hfield>` Biomes & Offline Blender Replay

**Date:** 2026-12-14  
**Branch:** `plan-11/continuous-biomes-blender`  
**Spend:** **\$0.00** (RunPod balance preserved at **\$6.97**, `0` pods active).  
**Test Suites:** **79/79 ROS 2** (`colcon test`) + **137/137 non-GPU training/visibility** (`pytest`) + **6/6 GPU `<hfield>` parity tests** PASS.

---

## 1. Task 1 — `4 cm` Continuous `<hfield>` Parity & Zero-Shot Gate

Full details in [2026-12-10-plan-11-hfield-parity-gate.md](2026-12-10-plan-11-hfield-parity-gate.md).

- **Binary float32 `.bin` `<hfield>` precision:** MuJoCo 3.11.0 downsamples 16-bit PNG heightfields to 8-bit (`8.5 mm` error over `2.5 m`). Switching to MuJoCo's native binary `<hfield>` format (`write_hfield_bin`: `<ii` + `<f4`) achieved **`0.0 mm`** quantization error.
- **CPU–Warp drop-settle & ray-cast parity:** **PASS** on all 3 biomes (`desert_canyon` `1.85 cm`, `alpine_scree` `0.52 cm`, `urban_rubble` `0.44 cm`; `mj_ray` `< 0.01 cm`).
- **Stop Point #2 ruling (user-approved Option A):** Live jumps diverged `9.72 cm` between CPU MuJoCo (`12–17` prism-triangle contacts per foot) and Warp (`3–6` contacts in `ccd_hfield_kernel`). Approved keeping `4 cm` `<hfield>` for all CPU/ROS 2/Blender worlds and box/hybrid Warp only if RL fine-tuning is needed.
- **Zero-shot multi-biome CPU gate (`N = 10`/cell, calibrated Go2 EDU noise, strict 0-N):** `rough_v4` (`60.0%`), `stepup_v2` (`53.3%`), `runup_clean_hurdle_v2` (`73.3%`), `runup_clean_stepup_v1` (`66.7%`) → triggered Task 2.

---

## 2. Task 2 — Continuous Multi-Biome Fine-Tuning Ablation

Registered `DogBird-GO2-HfieldParkour`, `DogBird-GO2-HfieldStandDrop`, and `DogBird-GO2-HfieldStepUp` (`training/dogbird_training/tasks/hfield_parkour.py`, 596-float ABI, `0.12 m` Warp grid spacing to prevent Warp's 50-triangle-per-geom collision overflow) and `config/runpod_plan11_burst.yaml`.

- **Local RTX 3080 empirical gate (`$0.00`, 300 iters warm-start from `rough_v4` @ `50.7k steps/s`):**
  - `rough_v4` (box-trained, `0.055 cm` CPU–Warp parity): **`60.0%`** strict 0-N on CPU `4 cm` `<hfield>` across all 3 biomes.
  - `hfield_drop_v1_clean` (Warp `<hfield>` fine-tuned): **`33.3%`** (`13/30` body contacts) on CPU `4 cm` `<hfield>`.
- **Conclusion:** Fine-tuning on MuJoCo Warp `<hfield>` actively degrades CPU `4 cm` `<hfield>` performance due to Warp's `ccd_hfield_kernel` contact mismatch. Retained the Stage 6/8a box-trained specialists (`rough_v4`, `stepup_v2`, `runup_clean_hurdle_v2`, `runup_clean_stepup_v1`, `walk_rough_v2`, `run_v5`), preserving the `$6.97` RunPod balance.

---

## 3. Task 3 — Multi-Biome ROS 2 Worlds & Live `mode:=real` E2E

Generated 3 full `4 cm` continuous `<hfield>` ROS 2 scenes (`stage9_{desert_hfield,alpine_scree,urban_rubble}.xml`) + binary `.bin` heightfields + procedural biome textures + mission configs + `stage9_biome.launch.py`.

- **C++ Scene Load Test (`test_hfield_scene_load.cpp`):** **PASS** across all 3 biomes (loads `.bin` heightfields, verifies `nhfield == 1`, `hfield_nrow >= 100`, `hfield_ncol >= 200`, and finite `qpos` across 100 physics steps).
- **Visibility Check (`test_visibility_rule.py::test_stage9_biome_scenes_blind_landing`):** **PASS** across all 3 biomes (Stage-6-style canyon geometry without `+0.14 m` occluder wall: verifies near-edge LiDAR `>= 518` hits and Bird top-down landing coverage `>= 322` hits on Gap B and Ledge C).
- **$C^1$-smooth relief hardening:** Replacing `np.abs(...)` V-creases (`alpine_scree`) and `np.floor(...)` step jumps (`urban_rubble`) with smooth multi-octave spectral waves eliminated Go2 foot-sphere pinching (`P > 1e8 W` solver spikes).
- **Live `mode:=real` E2E (`ROS_DOMAIN_ID=77`, `0` `/ground_truth/*` subscribers, `gt_quarantine_guard` active):**

| Run | Biome | Robot Sensor Mode | Outcome | Sim Time | Target Err | Failure Contact | Peak Power | Quarantine Violations | Media & Trace |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| `desert_edu` | `desert_canyon` | Go2 EDU (L1 + D435i) | **MISSION_COMPLETE** | `92.14 s` | `0.319 m` | **0-N** | `1,913 W` | `0` | 8 HD reels + `render_trace.bin` |
| `desert_go2x` | `desert_canyon` | Go2 X (L1 LiDAR-only) | **MISSION_COMPLETE** | `94.74 s` | `0.537 m` | **0-N** | `1,906 W` | `0` | 8 HD reels + `render_trace.bin` |
| `alpine_edu` | `alpine_scree` | Go2 EDU (L1 + D435i) | **MISSION_COMPLETE** | `86.94 s` | `0.464 m` | **0-N** | `1,852 W` | `0` | 8 HD reels + `render_trace.bin` |
| `urban_edu` | `urban_rubble` | Go2 EDU (dynamic debris) | *Deferred* | — | — | — | — | — | Scene + C++ load + visibility tests PASS; live capture skipped per user request |

---

## 4. Task 4 — Offline Blender 4.0.2 EEVEE Replay

Built `training/scripts/blender_replay.py` (split into Stage A `save_blender_bundle` in Python 3.11 with `mujoco` and Stage B headless `blender --background --python` using only stdlib + `numpy` + `bpy`) and `training/tests/test_blender_replay.py` (`3/3` PASS in `3.66 s`).

- **Real headless Blender 4.0.2 EEVEE renders (54 s total for both missions, zero impact on live ROS 2 RTF):**
  - `media/stage9_blender/desert_eevee.mp4` (`1.7 MB`, `960×540 @ 15 fps`) → `< 1 MB` preview GIF [`stage9_desert_blender_eevee.gif`](../media/2026-12-10_plan-11-stage9-biomes/stage9_desert_blender_eevee.gif) (`607 KB`).
  - `media/stage9_blender/alpine_eevee.mp4` (`1.2 MB`, `960×540 @ 15 fps`, 1,306 frames).
