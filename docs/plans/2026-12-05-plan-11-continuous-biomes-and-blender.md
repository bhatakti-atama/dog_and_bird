# Plan 11: Stage 9 — Continuous High-Res `hfield` Terrain, Multi-Biome Courses & Offline Blender Replay

> **Status:** Draft (follows Plan 10).

**Goal:** Replace 20 cm discrete box tiles with **realistic `2–5 cm` continuous eroded `hfield` / rock-mesh terrain** (maintaining the strict `< 2 cm` CPU–Warp parity gate), expand to **three distinct sculpted biomes** (**Desert Canyon**, **Alpine Scree**, **Urban Rubble** with shifting/dynamic debris), fine-tune `unified_parkour_v1` across all three biomes on RTX 5090, and add an **offline Blender Cycles/EEVEE replay pipeline** consuming `render_trace.bin` for photorealistic showcase videos with zero impact on live ROS 2 RTF.

**Architecture:**
- **Continuous Terrain (`training/dogbird_training/terrains.py`, `visual_assets.py`):** Generate deterministic `2–5 cm` multi-octave eroded MuJoCo `<hfield>` heightfields + sculpted craggy 3D canyon walls, talus boulders, and atmospheric fog/lighting across three biome presets (`desert_canyon`, `alpine_scree`, `urban_rubble`), plus optional kinematic moving/shifting debris obstacles in `urban_rubble`.
- **Cloud Fine-Tuning (`config/runpod_plan11_burst.yaml`):** Fine-tune `unified_parkour_v1` on continuous `hfield` biomes at `4,096` envs on RTX 5090 (reusing the Plan 9 50 GB Network Volume) with `post_cmd` `cloud_gate.py`.
- **Offline Blender Replay (`training/scripts/blender_replay.py`):** Headless Blender Python (`blender --background --python`) script that imports Go2 + Skydio X2 meshes, biome `hfield`/rock geometry, and replays `mujoco_sim_node`'s binary `render_trace.bin` (`qpos` at 30–60 fps) with Cycles/EEVEE PBR shaders, volumetric canyon dust/fog, and smooth tracking cameras.

**Tech Stack:** RunPod RTX 5090 (32 GB) + Plan 9 Network Volume, MuJoCo 3.11.0 `<hfield>` + Warp, ROS 2 Jazzy, Blender 4.x (headless CLI, offline only).

**Spec links:**
- [09-world-and-knowledge.md](../specs/2026-11-27-bird-guided-blind-jump/09-world-and-knowledge.md) — Visibility rule, zero hardcoded terrain
- [Plan 1 & Plan 5 lessons](../lessons/2026-12-01-plan-5-rough-landings.md) — Why 10 cm boxes previously OOM'd on RTX 3080 (`hfield` avoids 11k box geoms!)

**Plan series position:** Stage 9 / Plan 11 (follows Plan 10; followed by Plan 12 Active Bird + Chained Parkour + Sim-to-Real + Cloud Teardown).

**Demo at the end of this plan:** Live ROS 2 Jazzy `mode:=real` missions (`≥ 0.95×` RTF, `0` `/ground_truth/*` subs) across **all 3 continuous `hfield` biomes** (`stage9_desert_hfield.xml`, `stage9_alpine_scree.xml`, `stage9_urban_rubble.xml`) on both Go2 EDU and Go2 X, plus a photorealistic offline Blender Cycles/EEVEE showcase reel (`$DOGBIRD_DATA/videos/stage9_blender/`) and `< 1 MB` preview GIF.

---

## Decisions in this plan

### Locked user decisions
1. **Reuse Plan 9 Network Volume:** Zero new RunPod storage provisioned; volume stays until Plan 12 teardown.
2. **Scope:** `2–5 cm` continuous `hfield` terrain, 3 biomes (Desert Canyon, Alpine Scree, Urban Rubble + dynamic debris), and offline Blender Cycles/EEVEE replay of `render_trace.bin`.

### Agent-proposed defaults
1. **Cell resolution:** `4 cm` (`0.04 m`) `hfield` grid (5× finer than 20 cm boxes while keeping MuJoCo `<hfield>` contact lookup fast in both Warp and CPU MuJoCo).
2. **Blender optionality:** `blender_replay.py` is strictly offline and optional for tests (unit tests verify scene/trace parsing without requiring GPU Cycles rendering in CI).

---

## Global Constraints

- **Stop point (Task 1 gate):** If MuJoCo Warp `<hfield>` contacts diverge `> 2.0 cm` from CPU MuJoCo, **stop immediately and escalate** (fallback: triangulated rock meshes or hybrid `hfield` + box lip).
- **Ground-truth quarantine:** Zero `/ground_truth/*` subscriptions in `mode:=real`.
- **Visibility rule:** `check_scene_visibility()` must pass `0` Dog hits on blind landings across all 3 biome worlds.
- **Git workflow:** Feature branch `plan-11/continuous-biomes-blender`, squash-merged into `main` after pre-merge doc gate.

---

## Review Focus

1. **Warp vs CPU `<hfield>` contact parity:** Heightfield triangle diagonal conventions can differ subtly between engines.
   - *Pinned by:* `training/tests/test_hfield_parity.py::test_hfield_cpu_warp_drop_and_jump_parity`.
2. **Live ROS 2 RTF with high-res `hfield` + 4 EGL cameras:** Must remain `≥ 0.95×` on local RTX 3080.
   - *Pinned by:* Task 3 live `mode:=real` RTF telemetry check across all 3 biome worlds.
3. **Trace-to-Blender coordinate fidelity:** Quaternion ordering (`wxyz` in MuJoCo vs Blender) and mesh scale alignment.
   - *Pinned by:* `training/tests/test_blender_replay.py::test_trace_frame_parsing_and_transforms`.

---

## Tasks

### Task 1: Continuous `hfield` Generator, 3 Biomes & `< 2 cm` CPU–Warp Parity Gate

**Files:**
- Modify: `training/dogbird_training/terrains.py` (`ContinuousHfieldBiomeCfg` for `desert_canyon`, `alpine_scree`, `urban_rubble`)
- Modify: `training/dogbird_training/visual_assets.py` (biome PBR textures, fog, lighting, sculpted rock walls)
- Create: `training/tests/test_hfield_parity.py`
- Create: `docs/experiments/2026-12-05-plan-11-hfield-parity-gate.md`

**Steps:**
- [ ] Build `4 cm` continuous eroded `<hfield>` generator + 3 biome presets + optional shifting debris.
- [ ] Run strict CPU–Warp drop & live-jump parity tests (`< 2.0 cm` stop-point gate) and baseline `unified_parkour_v1` zero-shot on `hfield` before fine-tuning.
- [ ] Commit: `feat(training): add continuous hfield biomes and verify CPU-Warp parity`.

### Task 2: Cloud Fine-Tuning Burst 3 (RTX 5090 `--queue`) Across All 3 Continuous Biomes

**Files:**
- Create: `config/runpod_plan11_burst.yaml`
- Modify: `training/dogbird_training/tasks/stand_jump.py` (register continuous multi-biome fine-tune task)

**Steps:**
- [ ] Run `python3 scripts/runpod_launch.py run --queue config/runpod_plan11_burst.yaml` (warm-started from Plan 10 `unified_parkour_v1`, `post_cmd` `cloud_gate.py`).
- [ ] Verify `≥ 90%` 0-N across all 3 continuous biomes and `< 2 cm` CPU–Warp parity.
- [ ] Commit: `feat(training): fine-tune unified parkour policy on continuous multi-biome hfields`.

### Task 3: Multi-Biome Worlds & Live `mode:=real` Verification

**Files:**
- Create: `ros2_ws/src/dog_bird_sim/worlds/stage9_{desert_hfield,alpine_scree,urban_rubble}.xml`
- Create: `config/missions/stage9_{desert_hfield,alpine_scree,urban_rubble}.yaml`
- Create: `ros2_ws/src/dog_bird_bringup/launch/stage9_biome.launch.py`
- Modify: `training/tests/test_visibility_rule.py`

**Steps:**
- [ ] Verify `test_visibility_rule.py` passes on all 3 biome worlds.
- [ ] Run live `mode:=real` E2E on all 3 biomes (`0` GT subs, `≥ 0.95×` RTF, `< 3,000 W`, Go2 EDU + Go2 X) and record `render_trace.bin`.
- [ ] Commit: `feat(sim): add stage9 multi-biome continuous hfield worlds and launch`.

### Task 4: Offline Blender Cycles/EEVEE Replay Pipeline, Media & Pre-Merge Gate

**Files:**
- Create: `training/scripts/blender_replay.py`
- Create: `training/tests/test_blender_replay.py`
- Create: `docs/experiments/2026-12-05-plan-11-stage9-evidence.md`
- Create: `docs/media/2026-12-05_plan-11-stage9-biomes/README.md` + `< 1 MB` preview GIF
- Create: `docs/lessons/2026-12-05-plan-11-continuous-biomes-blender.md`

**Steps:**
- [ ] Implement `blender_replay.py` + unit tests for `render_trace.bin` parsing and camera rig generation.
- [ ] Render offline Blender showcase clips to `$DOGBIRD_DATA/videos/stage9_blender/` and `< 1 MB` preview GIFs into `docs/media/`.
- [ ] Update docs and squash-merge `plan-11/continuous-biomes-blender` into `main`.
