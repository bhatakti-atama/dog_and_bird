# Plan 2 lessons: jump experiment

- **Date:** 2026-11-29
- **Branch:** `plan-2/jump-experiment-antigravity`
- **Plan:** [Plan 2](../plans/2026-11-28-plan-2-jump-experiment.md)
- **Verification record & media:** [docs/media/2026-11-29_plan-2-gap-jump_4655dfb/](../media/2026-11-29_plan-2-gap-jump_4655dfb/README.md) (PASS; 0.80 m & 1.00 m strict 0-N videos, 40-cell `envelope_table.png`, CSVs)
- **Envelope config:** [config/jump_envelope.yaml](../../config/jump_envelope.yaml)

## 1. Summary

Plan 2 answered the Stage 0 risk question — *"Can a Go2 with its real torque, velocity, and joint limits make meaningful standing jumps onto lower platforms?"* — with a decisive **YES**:

- **Measured CPU MuJoCo ONNX envelope (strict 0-N zero trunk/knee contact, ≥90% success, 50 trials/cell):**
  - **`0.70 m` gap** at `0.05 m` drop (**94%**)
  - **`0.60 m` gap** across **all four drops** (`0.05, 0.15, 0.25, 0.40 m` — **100% on every cell, 200/200!**)
  - **`0.40–0.60 m` gaps:** **92–100%** across all four drops (vs PIE baseline's `0.30 m` max at `0.40 m` drop only, with a run-up)
- **Warp-vs-CPU parity:** live full-power jump trajectory agreed within **< 2 cm** (`test_cpu_obs_and_trajectory_match_warp` PASSED), and **35/40 sweep cells agreed within ≤10 pp** (all passing cells within 0–4 pp).
- **Exit decision recommendation:** **Keep Go2 EDU and the scene as designed** (exceeds the ≥0.50 m threshold comfortably; no As2 swap needed).

## 2. What we learned

1. **RSL-RL mirror symmetry (`rsl_rl.extensions.symmetry`) beats reward-based symmetry:**
   Adding `leg_symmetry + hip_neutral + stand_pose` rewards created a grounded local optimum (`vertical_v11`: 0 cm rise). Replacing them with `rsl_rl`'s left–right mirror data augmentation + mirror loss (`use_data_augmentation=True, use_mirror_loss=True`) cut airborne asymmetry to **`0.060–0.081 rad`** (~4°) with **zero** standing-still bias.
2. **Positive-only velocity rewards are farmable; high-water-mark progress is not:**
   `toward_target` + `flight` clamped at `0.0` allowed `gap_v1` to oscillate forward/backward on the takeoff platform for `+23.5` reward with `0%` landings. Replacing them with high-water-mark `best_progress` + `air_progress` eliminated the hack completely.
3. **Training curriculum vs evaluation strictness:**
   0-N instant-death `failure_contact` from iteration 0 killed 57/64 robots on the takeoff platform at `dx = 0.08 m`. Training Phase 1 with a `-50.0` contact penalty (`DogBird-GO2-StandJump-Soft`, keeping `jump_success` & curriculum strictly 0-N) broke the wall (`gap_v3`), and fine-tuning on strict 0-N `DogBird-GO2-StandJump` with `entropy_coef = 0.001` + `max_init_terrain_level = 5` (`gap_v4`) pushed `0.40–0.60 m` to **92–100%** and `0.70 m` to **94%**.
4. **Actuator & soft-limit realism matters for jumping:**
   Setting `saturation_effort = effort_limit` linearly derated torque from 0 rad/s (cutting mechanical power ~2×), and `soft_joint_pos_limit_factor = 0.90` penalized full knee extension (`-1.31` in `v12`). A flat-top FOC/PMSM curve (`saturation_effort = 2 × effort_limit`, keeping `effort_limit` strictly at `23.5 / 23.5 / 45 N·m` and `velocity_limit` at `30.1 / 15.7 rad/s`) + `0.98` soft limit restored clean full-power takeoffs.
5. **Takeoff pose distance from edge (`0.30 m` vs `0.50 m`):**
   Spawning `base_link` `0.50 m ± 0.15 m` behind the cliff added `+0.25–0.40 m` of fake extra gap width. Spawning at `0.30 m ± 0.08 m` (front feet ~11 cm behind the cliff) matches a real standing jump.
6. **GPU VRAM sizing (`nconmax = 24`, `njmax = 300`, `num_cols = 1` on flat stages):**
   Lowering `njmax` from 1500 → 300 and `nconmax` from `None` (48/env) → `24/env` unlocked **4096 envs** on the RTX 3080 (10 GB) across all three stages (~90–160k steps/s, 0 crashes).
7. **CPU MuJoCo sensor freshness (`mj_forward`):**
   In CPU MuJoCo, `mj_step` evaluates `sensordata` (`imu_ang_vel`) before the final velocity integration step. Calling `mujoco.mj_forward(model, data)` after the `decimation` loop is essential for Plan 3's C++ simulator node to match Warp's post-step observation timing.

## 3. Open items for Plan 3+

- **C++ simulator node (Plan 3):** Port `sim2sim.py`'s exact `dc_motor_torque` (with `saturation_effort = 2 × effort_limit`), post-decimation `mj_forward` sensor refresh, `0.005 s` physics timestep (matching training, not 1–2 ms), and `1e-6 m` vertical-ray seam fallback.
- **Short-gap / deep-drop OOD cells (`w=0.10–0.20 m, d=0.25–0.40 m`):** `random_drop_max_by_difficulty = (0.10, 0.40)` excluded deep drops on 10–20 cm gaps during Plan 2 training; remove that cap in Plan 5 so the full `gap × drop` grid is covered.
- **Walking policy (Plan 3):** Train a ~15-minute `Unitree-GO2-Flat` walker from `unitree_rl_mjlab` rather than integrating PIE's depth-CNN + GRU from MuJoCo 3.5.0.
- **Rough-terrain VRAM (Plan 5):** Re-check `njmax` and `nconmax` on 20 cm rough landings before Plan 5 training.
