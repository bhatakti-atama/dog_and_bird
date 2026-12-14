# Plan 11: Stage 9 — Continuous High-Res `<hfield>` Terrain, Multi-Biome Courses & Offline Blender Replay

> **Status:** Executed & Ready for Review (2026-12-14 on `plan-11/continuous-biomes-blender`; Urban Rubble live capture deferred per user request; `$0.00` cloud spend).

**Goal:** Replace 20 cm discrete box tiles with **realistic `4 cm` continuous eroded MuJoCo `<hfield>` terrain** (maintaining the strict `< 2.0 cm` CPU–Warp parity stop-point gate), expand to **three sculpted biomes** (**Desert Canyon**, **Alpine Scree**, **Urban Rubble** with optional shifting/dynamic debris), test existing policies zero-shot first and fine-tune on continuous multi-biome `<hfield>`s where needed, and add an **offline Blender 4.x Cycles/EEVEE replay pipeline** consuming `render_trace.bin` (`qpos` at 50 Hz) for photorealistic showcase reels with zero impact on live ROS 2 RTF.

**Architecture:**
- **Continuous `<hfield>` Terrain & Biome Visuals (`training/dogbird_training/terrains.py`, `visual_assets.py`):**
  - Generate deterministic `4 cm` (`0.04 m`) multi-octave fractal/eroded MuJoCo `<hfield>` elevation grids (`nrow × ncol` float32 PNG/array assets) with clean cliff lips, recessed pits, and optional `+0.14 m` far-side occluders across 3 biome presets:
    1. `desert_canyon` — terracotta sandstone strata, wind-eroded ridges, warm golden sun + desert haze.
    2. `alpine_scree` — slate-grey talus slopes, angular scree scatter, crisp cool daylight + high-altitude mist.
    3. `urban_rubble` — cracked concrete slabs, rebar/curb ledges, neutral overcast light, plus optional kinematic/free-body shifting debris blocks.
  - Because a single `<hfield>` replaces ~1,500–11,000 discrete box geoms, `4 cm` resolution stays fast in both MuJoCo Warp (GPU training) and CPU MuJoCo (live ROS 2 sim).
- **Zero-Shot Gate → Continuous-Biome Fine-Tuning (`training/eval/plan11_hfield_gate.py`, `training/dogbird_training/tasks/hfield_parkour.py`, `config/runpod_plan11_burst.yaml`):**
  - Test existing Stage 8a/8b policies (`rough_v4`, `stepup_v2`, `runup_clean_hurdle_v2`, `runup_clean_stepup_v1`, `walk_rough_v2`, `run_v5`, and `unified_parkour_v3`) zero-shot on `4 cm` continuous `<hfield>`s first.
  - If any policy drops `> 5 pp` or below `85%` on continuous `<hfield>`s, fine-tune on continuous multi-biome `<hfield>`s (either local RTX 3080 DAgger/PPO or RunPod RTX 5090 burst via `config/runpod_plan11_burst.yaml` — optionally on-policy PPO fine-tuning of `ParkourCnnGruActor` to also close Plan 10b's clean `edu_calibrated` gap).
- **Multi-Biome ROS 2 Scenes & Launch (`ros2_ws/src/dog_bird_sim/scenes/`, `config/missions/`, `ros2_ws/src/dog_bird_bringup/launch/stage9_biome.launch.py`):**
  - Export 3 full mission scenes (`stage9_desert_hfield.xml`, `stage9_alpine_scree.xml`, `stage9_urban_rubble.xml`) with embedded `<hfield>` assets + matching mission configs (`config/missions/stage9_*.yaml`), all mechanically verified by `check_scene_visibility()` (`0` Dog hits on blind landings).
  - Single parameterized `stage9_biome.launch.py` (`biome:=desert|alpine|urban`, `mode:=real`, `enable_dog_depth:=true|false`).
- **Offline Blender Cycles/EEVEE Replay (`training/scripts/blender_replay.py`, `training/tests/test_blender_replay.py`):**
  - Pure-Python `render_trace.bin` loader + coordinate-transform module (`wxyz` MuJoCo → Blender quaternion & mesh alignment, testable in CI without Blender installed) plus headless Blender 4.x (`blender --background --python`) scene builder with Cycles/EEVEE PBR materials, volumetric canyon fog, and smooth tracking cameras.

**Tech Stack:** MuJoCo 3.11.0 `<hfield>` + MuJoCo Warp (PyTorch 2.x, Python 3.11 `uv`), ROS 2 Jazzy (native C++ `dog_bird_sim` / `dog_bird_perception` + Python `dog_bird_planner`), optional RunPod RTX 5090 (`scripts/runpod_launch.py`), Blender 4.x headless CLI (offline only; MuJoCo EGL 8-cam renderer remains fallback when Blender is not installed).

**Spec links:**
- [09-world-and-knowledge.md](../specs/2026-11-27-bird-guided-blind-jump/09-world-and-knowledge.md) — Visibility rule, zero hardcoded terrain
- [10-constraints-and-go2.md](../specs/2026-11-27-bird-guided-blind-jump/10-constraints-and-go2.md) — Real Go2 EDU limits & Go2 X LiDAR-only compatibility
- [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md) — "Test existing models first" gate
- [Plan 5 lessons](../lessons/2026-12-01-plan-5-rough-landings.md) — Why 10 cm box grids OOM'd (`<hfield>` avoids thousands of box geoms)
- [Plan 10b lessons](../lessons/2026-12-10-plan-10b-unified-rma-go2x.md) — `ParkourCnnGruActor` ONNX ABI, `ROS_DOMAIN_ID` isolation, and avoiding stale LiDAR scan buffering

**Plan series position:** Stage 9 / Plan 11 (follows Plan 10b `cd95af9`; followed by Plan 12 Active Bird + Chained Parkour + Sim-to-Real).

**Demo at the end of this plan:** Live ROS 2 Jazzy `mode:=real` missions (`≥ 0.95×` RTF, `0` `/ground_truth/*` subs, `0-N` failure contact, `< 3,000 W`) across **all 3 continuous `4 cm` `<hfield>` biomes** (`stage9_desert_hfield.xml`, `stage9_alpine_scree.xml`, `stage9_urban_rubble.xml`) on Go2 EDU + Go2 X, plus photorealistic offline Blender Cycles/EEVEE (or MuJoCo EGL HD if Blender is not installed) showcase reels (`media/stage9_reels/`) and `< 1 MB` preview GIFs in `docs/media/`.

---

## Decisions in this plan

### Locked user decisions
1. **Scope:** `4 cm` continuous eroded `<hfield>` terrain, 3 biomes (Desert Canyon, Alpine Scree, Urban Rubble + optional shifting debris), and offline Blender Cycles/EEVEE replay of `render_trace.bin`.
2. **Real-mode discipline:** All live demos and evidence run strictly in `mode:=real` (`0` `/ground_truth/*` subscribers, `gt_quarantine_guard` active) with real Go2 EDU actuator limits (`config/robots/go2_edu.yaml`).

### Agent-proposed defaults (confirm or override before execution)
1. **Cell resolution:** `4 cm` (`0.04 m`) `<hfield>` grid (5× finer than 20 cm boxes while keeping contact lookup fast in both Warp and CPU MuJoCo).
2. **Training budget:** Run Task 1 zero-shot gate on local RTX 3080 (`$0.00`) first; only spin up a RunPod RTX 5090 burst in Task 2 if existing policies drop below `85%` on `4 cm` `<hfield>`s (or if you want to run PPO fine-tuning of `ParkourCnnGruActor` across all 3 biomes now).
3. **Blender installation:** `blender` is not currently installed on this host. Default is to build & unit-test `blender_replay.py` in pure Python + optionally install Blender 4.x (`snap install blender --classic` or official Linux tarball) during Task 4 to render Cycles/EEVEE clips; if you prefer not to install Blender on this machine, Task 4 will still ship tested `blender_replay.py` + MuJoCo EGL HD reels.
4. **Live ROS 2 isolation:** Always run live `mode:=real` verification scripts with an isolated `ROS_DOMAIN_ID=77` (per Plan 10b Lesson #5).

---

## Global Constraints

- **Stop point #1 (Go2 limits):** Never exceed `config/robots/go2_edu.yaml` joint ranges, torque, velocity, or `3,000 W` working power ceiling.
- **Stop point #2 (Task 1 `<hfield>` parity gate):** If MuJoCo Warp `<hfield>` contacts diverge **`> 2.0 cm`** from CPU MuJoCo on drop or live-jump trajectories, **stop immediately and escalate** (fallback: triangulated rock meshes or hybrid `<hfield>` + box take-off/landing lips).
- **Ground-truth quarantine:** Zero `/ground_truth/*` subscriptions in `mode:=real`.
- **Visibility rule:** `check_scene_visibility()` must pass `0` Dog LiDAR/depth hits on blind landings across all 3 biome scenes (`stage9_desert_hfield.xml`, `stage9_alpine_scree.xml`, `stage9_urban_rubble.xml`).
- **Live RTF budget:** Live ROS 2 sim with `4 cm` `<hfield>` + 4 EGL cameras must stay **`≥ 0.95×` RTF** on local RTX 3080 / Ryzen 5 7600.
- **Git workflow:** Feature branch `plan-11/continuous-biomes-blender`, squash-merged into `main` after pre-merge doc gate and manual approval.

---

## Review Focus

1. **Warp vs CPU `<hfield>` contact parity:** Heightfield triangle diagonal conventions and `mj_ray` / `hfield` collision margins can differ subtly between MuJoCo Warp and CPU MuJoCo.
   - *Pinned by:* `training/tests/test_hfield_parity.py::test_hfield_cpu_warp_drop_and_jump_parity`.
2. **Heightfield path resolution in C++ `mujoco_sim_node`:** `<hfield file="...">` relative paths must resolve cleanly from `ros2_ws/install/dog_bird_sim/share/dog_bird_sim/scenes/` and `assets/`.
   - *Pinned by:* `ros2_ws/src/dog_bird_sim/test/test_hfield_scene_load.cpp::test_all_stage9_biome_scenes_load_and_step`.
3. **Blind-landing visibility on continuous slopes/lips:** `4 cm` continuous terrain must not accidentally expose landing footholds to Dog's L1 LiDAR or D435i.
   - *Pinned by:* `training/tests/test_visibility_rule.py::test_stage9_biome_scenes_blind_landing`.
4. **Trace-to-Blender coordinate fidelity:** Binary `render_trace.bin` parsing, quaternion ordering (`wxyz`), joint-to-link forward kinematics, and `<hfield>` mesh scaling.
   - *Pinned by:* `training/tests/test_blender_replay.py::test_trace_frame_parsing_and_transforms`.

---

## Tasks

### Task 1: Continuous `4 cm` `<hfield>` Generator, 3 Biome Presets, `< 2 cm` CPU–Warp Parity Gate & Zero-Shot Baseline

**Files:**
- Modify: `training/dogbird_training/terrains.py` (add `ContinuousHfieldBiomeCfg` for `desert_canyon`, `alpine_scree`, `urban_rubble` + deterministic `4 cm` eroded heightfield generator)
- Modify: `training/dogbird_training/visual_assets.py` (add `alpine_scree` and `urban_rubble` procedural textures, fog/skybox, lighting, and sculpted rock/concrete walls alongside `desert_canyon`)
- Modify: `training/dogbird_training/scene_export.py` (add `export_hfield_gap_scene(...)` writing `<hfield>` PNG + MJCF)
- Create: `training/eval/plan11_hfield_gate.py` (CPU–Warp parity check + zero-shot evaluation of existing policies on `4 cm` `<hfield>`s)
- Create: `training/tests/test_hfield_parity.py`
- Create: `docs/experiments/2026-12-10-plan-11-hfield-parity-gate.md`

**Interfaces:**
- *Consumes:* `GapDropTerrainCfg` / `RunUpGapTerrainCfg` geometry conventions, `CpuJumpRunner` (`sim2sim.py`), `check_scene_visibility()`.
- *Produces:* `ContinuousHfieldBiomeCfg(biome="desert_canyon"|"alpine_scree"|"urban_rubble", resolution_m=0.04, ...)`, `export_hfield_gap_scene(...)`, verified `< 2.0 cm` CPU–Warp parity gate report.

**Steps:**
- [ ] Write failing tests in `training/tests/test_hfield_parity.py` (grid resolution `0.04 m`, deterministic biome generation, `mj_ray` height queries, and `< 2.0 cm` CPU–Warp drop & live-jump parity).
- [ ] Implement `ContinuousHfieldBiomeCfg` in `terrains.py`, biome visual presets in `visual_assets.py`, and `export_hfield_gap_scene()` in `scene_export.py`.
- [ ] Run `uv run python -m pytest -v tests/test_hfield_parity.py` — **STOP AND ESCALATE** if CPU–Warp parity exceeds `2.0 cm`.
- [ ] Run `training/eval/plan11_hfield_gate.py` to measure existing policies (`rough_v4`, `stepup_v2`, `runup_clean_hurdle_v2`, `runup_clean_stepup_v1`, `walk_rough_v2`, `unified_parkour_v3`) zero-shot across all 3 continuous `4 cm` biomes and record pass/fail gate in `docs/experiments/2026-12-10-plan-11-hfield-parity-gate.md`.
- [ ] Commit: `feat(training): add 4 cm continuous hfield biomes and verify CPU-Warp parity gate`.

---

### Task 2: Continuous Multi-Biome Fine-Tuning (Triggered by Task 1 Gate)

**Files:**
- Create: `training/dogbird_training/tasks/hfield_parkour.py` (register `DogBird-GO2-HfieldParkour` multi-biome continuous `<hfield>` task)
- Create: `config/runpod_plan11_burst.yaml` (RTX 5090 fine-tune queue config with `post_cmd` `cloud_gate.py`)
- Modify: `training/dogbird_training/tasks/__init__.py` (import `hfield_parkour`)
- Test: `training/tests/test_hfield_parity.py` (verify `DogBird-GO2-HfieldParkour` task registration & 596-float ABI)

**Interfaces:**
- *Consumes:* `ContinuousHfieldBiomeCfg`, `ParkourCnnGruActor` / existing specialist checkpoints, `scripts/runpod_launch.py` & `training/eval/cloud_gate.py`.
- *Produces:* Fine-tuned ONNX policy(ies) verified `≥ 85–90%` strict 0-N across all 3 continuous `4 cm` biomes with `< 2.0 cm` CPU–Warp parity and `< 3,000 W` peak power.

**Steps:**
- [ ] Write failing registration & ABI tests for `DogBird-GO2-HfieldParkour`.
- [ ] Implement `hfield_parkour.py` and `config/runpod_plan11_burst.yaml`.
- [ ] If Task 1 zero-shot gate shows `< 85%` on any biome (or to fine-tune `ParkourCnnGruActor` with on-policy PPO across all 3 biomes), run local RTX 3080 preflight (`preflight_check.py`) then execute fine-tuning (local or RunPod RTX 5090 `--queue`) and verify `≥ 90%` 0-N + `< 2 cm` parity. (If all existing policies already clear `≥ 85%` zero-shot on all 3 biomes, document the pass and keep Task 2 lightweight.)
- [ ] Commit: `feat(training): add continuous multi-biome hfield task and fine-tuned policy`.

---

### Task 3: Multi-Biome ROS 2 Scenes, C++ Load Test & Live `mode:=real` Verification

**Files:**
- Create: `training/scripts/generate_stage9_scenes.py` (deterministic generator for all 3 biome MJCF scenes + `<hfield>` PNG assets in `ros2_ws/src/dog_bird_sim/assets/hfields/`)
- Create: `ros2_ws/src/dog_bird_sim/scenes/stage9_{desert_hfield,alpine_scree,urban_rubble}.xml`
- Create: `config/missions/stage9_{desert_hfield,alpine_scree,urban_rubble}.yaml`
- Create: `ros2_ws/src/dog_bird_bringup/launch/stage9_biome.launch.py`
- Create: `ros2_ws/src/dog_bird_sim/test/test_hfield_scene_load.cpp`
- Modify: `ros2_ws/src/dog_bird_sim/CMakeLists.txt` (register `test_hfield_scene_load`)
- Modify: `training/tests/test_visibility_rule.py` (add blind-landing checks for all 3 Stage 9 biome scenes)

**Interfaces:**
- *Consumes:* `stage7_real.launch.py` / `stage4_mission.launch.py`, `MujocoSimNode` (`render_trace_path`), `check_scene_visibility()`.
- *Produces:* 3 installable biome scenes + `<hfield>` assets, `stage9_biome.launch.py` (`biome:=desert|alpine|urban`), verified live `mode:=real` `MISSION_COMPLETE` + `render_trace.bin` for all 3 biomes.

**Steps:**
- [ ] Generate all 3 biome scenes (`desert_hfield`, `alpine_scree`, `urban_rubble` with shifting debris) + mission YAMLs.
- [ ] Add visibility tests in `test_visibility_rule.py` and C++ scene load/step gtest in `test_hfield_scene_load.cpp`; run `pytest` and `colcon build && colcon test`.
- [ ] Run isolated (`ROS_DOMAIN_ID=77`) live `mode:=real` E2E (`record_showcase_reels.py`) across all 3 biomes (Go2 EDU + Go2 X), verifying `MISSION_COMPLETE`, `0` `/ground_truth/*` subs, `0-N` failure contact, `≥ 0.95×` RTF, `< 3,000 W`, and capturing `render_trace.bin` + 8-cam reels.
- [ ] Commit: `feat(sim): add stage9 multi-biome continuous hfield worlds and launch`.

---

### Task 4: Offline Blender Cycles/EEVEE Replay Pipeline, Media & Pre-Merge Gate

**Files:**
- Create: `training/scripts/blender_replay.py` (pure-Python `render_trace.bin` reader + FK/transform helpers + headless Blender 4.x Cycles/EEVEE scene/camera/PBR script)
- Create: `training/tests/test_blender_replay.py` (unit tests for binary trace parsing, `wxyz` quaternion conversion, `<hfield>` mesh export, and camera keyframing — runs cleanly with or without Blender installed)
- Create: `docs/experiments/2026-12-10-plan-11-stage9-evidence.md`
- Create: `docs/media/2026-12-10_plan-11-stage9-biomes/README.md` + `< 1 MB` preview GIFs (all 3 biomes)
- Create: `docs/lessons/2026-12-10-plan-11-continuous-biomes-blender.md`
- Modify: `AGENTS.md`, `README.md`, `training/README.md`, `docs/plans/2026-12-05-plan-11-continuous-biomes-and-blender.md`

**Interfaces:**
- *Consumes:* `render_trace.bin` (written by `mujoco_sim_node`), `ros2_ws/src/dog_bird_sim/scenes/stage9_*.xml`, Go2 & Skydio X2 mesh assets.
- *Produces:* `blender_replay.py` CLI (`blender --background --python training/scripts/blender_replay.py -- --scene ... --trace ... --out ...`), `< 1 MB` biome showcase GIFs, full Stage 9 evidence report.

**Steps:**
- [ ] Write failing unit tests in `training/tests/test_blender_replay.py`.
- [ ] Implement `training/scripts/blender_replay.py` and verify `pytest tests/test_blender_replay.py -v` passes.
- [ ] Render offline showcase clips (`media/stage9_blender/` if Blender 4.x is installed, plus `media/stage9_reels/` MuJoCo EGL HD) and encode `< 1 MB` preview GIFs into `docs/media/2026-12-10_plan-11-stage9-biomes/`.
- [ ] Run full test suites (`colcon test` + `pytest -m "not gpu"`), run fresh-eyes `research` subagent review on `git diff main..HEAD`, sync all docs, and wait for manual approval before squash-merging `plan-11/continuous-biomes-blender` into `main`.
