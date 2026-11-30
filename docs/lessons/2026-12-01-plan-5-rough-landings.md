# Plan 5 lessons: Stage 3 — Rough Landings & Full Jump Policy

- **Date:** 2026-12-01
- **Branch:** `plan-5/rough-landings`
- **Plan:** [Plan 5](../plans/2026-11-30-plan-5-rough-landings.md)
- **Baseline gate report:** [Plan 5 Rough Baseline Gate](../experiments/2026-11-30-plan-5-rough-baseline-gate.md)
- **GPU benchmark:** [Rough-Landing GPU Memory & Cell-Size Benchmark](../../training/experiments/gpu_memory_rough_jump/README.md)
- **Verification media:** [docs/media/2026-12-01_plan-5-stage3-rough-jump/](../media/2026-12-01_plan-5-stage3-rough-jump/README.md) (`738.9 KB` 3-panel live `mode:=real` GIF)
- **Updated configs:** [config/map_synthesis_calibration.yaml](../../config/map_synthesis_calibration.yaml), [config/jump_envelope.yaml](../../config/jump_envelope.yaml)

## 1. Summary

Plan 5 delivered **Stage 3 ("Rough landings")** by calibrating training-map synthesis directly from Stage 2's recorded real `.npz` maps, training the rough-landing jump policy (`rough_v4`) and rough-terrain walker (`walk_rough_v2`), measuring the 3D `(gap_width × drop × roughness)` CPU MuJoCo envelope under real-map noise, and passing live `mode:=real` E2E jumps onto uneven 20 cm rubble for both Go2 EDU and Go2 X (LiDAR-only).

| Task | Outcome |
| --- | --- |
| 1. Real-map calibration & baseline gate | Extracted empirical stats from 9 Stage 2 `.npz` maps (`bird_sigma=0.8 cm`, `cliff_smear=-12.2 ± 21.0 cm`, `var=0.0001–0.00048`). Gate **FAIL** for both existing candidates: `gap_v4` dropped from `95.0%` (flat) to `17.2%` (`0.04 m` rough), `2.2%` (`0.08 m` rough), and `83.9%` on real `.npz` maps; PIE scored `0–5%` on `0.40–0.60 m` rough. |
| 2. Calibrated fused-map synthesizer | Built GPU-vectorized `map_synthesis.py` matching C++ `PolicyRunner::sample_height_grid` (`596`-float ABI, `unc = clamp(sigma, 0, 1)`, unknown → `(1.0, 1.0)`). Added `1e-6 m` cell-seam overlap in `terrains.py`, fixing Warp ray seam slips and passing `test_rough_landing_live_jump_cpu_matches_warp` (`< 2 cm`). |
| 3. `10 cm` vs `20 cm` GPU VRAM benchmark | Added `rubble_patch_size = (1.8, 1.8)` (~5.5× fewer geoms). Selected **`20 cm`**, `cols=4`, `rows=8`, **`2048` envs**, `njmax=300`, `nconmax=24` (`5,482 MiB` peak, `45.8k steps/s`, `nefc_max=24/300`, 0 crashes). `10 cm` fits at `1024`/`2048` envs (`6.8`/`9.6 GB`) but is 2× slower (`20–22k steps/s`) with only `0.4 GB` headroom at `2048`. |
| 4. Rough-landing jump policy (`rough_v4`) | Iterated `rough_v1 → rough_v4` (`_sanitize_kept_normalizer`, curriculum-free `8×4` grid, `feet_planted`, `0–5 cm` fallback band, `hold_still=-4.0`). Achieved `0/180` `moved_before_go`, `60.6%` on `0.04 m` rough (3.5× over `gap_v4`), `72.8%` with `0.06 m` lip, and **`0.055 cm`** live CPU-vs-Warp parity (`36×` inside 2 cm stop point). |
| 5. Official 3D envelope sweep | Swept 105 cells (`0.10–0.70 m × 0.05–0.40 m × 0.00–0.06 m`, 50 trials/cell, strict 0-N, calibrated map noise) → `config/jump_envelope.yaml`. Passing (`≥ 90%`): `0.50 m` at `0.15/0.25 m` drop on both `0.00 m` and `0.02 m` rough; closed Plan 2's short-gap/deep-drop OOD cells (`0.10–0.30 m` now `90–100%`). |
| 6. Rough-terrain walker (`walk_rough_v2`) | Trained `DogBird-GO2-Walk-Rough` (1500 iters, 18m 16s, 0 crashes, privileged height-scan critic + 47-float proprioceptive actor): **10/10** waypoint gate (`0.051 m` err, `0.0047 m/s` hold, `0.15 ms/step`) and **3/3** rough traversal (`4 cm` rubble `4.68 s`, `8 cm` rubble `6.58 s`, `8 cm` step `8.06 s`, 0 falls). |
| 7. Stage 3 rough scene & heading planner | Built `stage3_rough_gap_050.xml` (`0.50 m` gap, `0.25 m` drop, `0.04 m` 20 cm rubble), verified strict occluded rough visibility rule (`4/4` PASS), generalized `dog_commander` ROI and `bird_flight` scout standoff for arbitrary jump headings, added `stage3_real.launch.py`. |
| 8. Stage 3 live `mode:=real` E2E & media | **PASS** on both **Go2 EDU** (`0.085 m` err, `1.19 cm` landing RMSE, `40 ms` delay, `1.04×` RTF, 0-N) and **Go2 X LiDAR-only** (`0.129 m` err, `0.94 cm` landing RMSE, `40 ms` delay, `1.00×` RTF, 0-N), `0` `/ground_truth/*` subs. Full suites: **112/112** training + **36/36** ROS 2 PASS. |

## 2. What we learned

1. **`rubble_patch_size = (1.8, 1.8)` unlocked 2× rough-terrain env capacity (and explained Plan 1's 10 cm bottleneck):**
   Subdividing the entire `5 m × 4 m` landing apron wasted ~88% of terrain geoms outside the jump zone. Restricting fine rubble boxes to the active `1.8 m × 1.8 m` landing + scan zone cut geoms ~5.5× (`2,518` at 20 cm, `9,664` at 10 cm), lifting 20 cm capacity to `2048` envs at `5.48 GB` (`45.8k steps/s`).
2. **`1e-6 m` cell-seam overlap fixes Warp vertical ray-cast seam slips permanently:**
   The center ray row (`gy = 0.0`, `y = 2.0 m`) fell directly on the `iy = 9 / 10` 20 cm box seam, letting Warp rays slip through to the pit while CPU's `+1e-6` retry hit the box. Overlapping adjacent rubble boxes by `1e-6 m` eliminated seam misses completely and brought live rough-landing CPU–Warp parity to **`0.055 cm`**.
3. **Warm-starting with newly active observation channels requires sanitizing dead normalizer variances:**
   Dropping `obs_normalizer` (`rough_v1`) destroyed `gap_v4`'s wide-gap skills, while keeping raw `obs_normalizer` divided newly active `height_uncertainty` (`var = 0.0` in `gap_v4`) by `eps`. `_sanitize_kept_normalizer` in `warm_start.py` preserves active channels (`0..320`) while resetting dead channels (`var < 1e-4`) to `std = 1.0`.
4. **Demoting curricula trap rough-landing warm starts at narrow gaps:**
   Under strict 0-N contact, `terrain_levels_jump` (`down = ~success`) demoted `rough_v2` to `level 2.34` (`0.20–0.30 m` gaps), erasing `0.40–0.60 m` skills. Switching to a curriculum-free uniform `8 × 4` grid (`rough_v3`/`rough_v4`) preserved wide-gap accuracy while learning rough landings.
5. **Physical knee-clearance ceiling at `±0.08 m` (`16 cm` peak-to-peak) rubble under strict 0-N contact:**
   Go2's `calf1` knee sits only ~14 cm above the foot; `16 cm` vertical steps between adjacent 20 cm boxes caused unavoidable knee contact (`14–18/20`). Falling back to `0.00–0.05 m` (`10 cm` peak-to-peak, per `10-constraints-and-go2.md`) yielded clean 0-N rough landings and honest measured refusal boundaries in `config/jump_envelope.yaml`.
6. **Walker-to-jumper standing-height handoff matters:**
   `walk_rough_v2` stood crouched at `z = 0.272 m` (5 cm below `rough_v4`'s trained `0.32 m` takeoff height), causing far-edge clips during live handoff. Using `walk_v1` (`z = 0.31 m`) for the flat take-off approach immediately resolved the handoff.

## 3. Open items for Plan 6 (Stage 4: Survey, Planner, Refusals, Routes, Mission)

- **Strict blind-landing visibility rule on live demo scenes (`09-world-and-knowledge.md`):** On a `0.50 m` gap with Dog at `x = 3.70 m` (D435i head camera at `x = 4.03 m, z = +0.36 m`), achieving literal `0` Dog D435i landing hits on `0.04–0.06 m` rubble requires a far-side occluder lip at `z_top ≈ +0.12 m` above takeoff (`test_stage3_rough_scene_passes_visibility_rule` pins this check), which `rough_v4` (trained on drop-down lips strictly `< 0`) clips. For Plan 6's final mission world, either add a brief fine-tune segment including `+0.08–0.12 m` far-side occluder lips OR use a deeper drop (`≥ 0.40 m`) / stepped occluder geometry that blocks D435i below `z = 0`.
- Read `config/jump_envelope.yaml` (`max_gap_by_drop_and_roughness` / `cells`) in the Stage 4 jump-or-refuse planner so Bird refuses gaps/roughness outside the measured `≥ 90%` envelope and routes Dog to the jumpable candidate route.
- If Stage 4 has rough approach terrain before take-off, either add a `0.5 s` stand-up transition (`default_joint_pos`) between `walk_rough_v2` and `rough_v4` in `PolicyRunner` or train `walk_rough_v2` with an explicit `0.32 m` base-height pose target so rough walking hands off at exact jump height.
- **Plan 7 (Stage 5) hardware-safety telemetry (user decision, 2026-12-01):** Log peak per-foot landing GRF (N and multiples of body weight), peak joint torque/velocity utilisation (`%` of `config/robots/go2_edu.yaml`), and peak total mechanical power (`∑ |τ_i · ω_i|` vs Go2's `3000 W` ceiling) in the Plan 7 evaluation harness to verify jumps stay within real Go2 limb/gearbox/power margins.
- Note on `training/.venv/bin/pytest`: its shebang points to `../dog_and_bird/training/.venv/bin/python`; invoke `uv run python -m pytest` (or re-run `uv sync` to refresh entry-point scripts).
