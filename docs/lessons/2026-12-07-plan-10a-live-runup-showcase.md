# Lessons Learned — Plan 10a (Stage 8a: Upright Run-Up Hurdle & Rough Step-Up Showcase)

**Date:** 2026-12-09
**Branch:** `plan-10a/live-runup-showcase`

## What Worked

1. **Dedicated upright specialists + 6-policy C++ ONNX dispatch:**
   - Splitting `DogBird-GO2-RunUpParkour` into `DogBird-GO2-RunUpHurdle` (`0.45–1.15 m` gaps + `+0.14 m` hurdles) and `DogBird-GO2-RunUpStepUp` (`+0.20..+0.42 m` rough ledges) with identical 596-float ABI let each specialist hit **`10/10 (100%)` strict 0-N** on CPU MuJoCo without compromising takeoff posture.
   - `run_v5` (`base_height_l2 = -25.0`, `roughness_range = (0.0, 0.03)`) eliminated low crouching during rough-terrain running (`z = 0.31–0.34 m`).
2. **Hard anti-crouch termination + flat-orientation penalty + low mirror loss:**
   - Soft `approach_base_height = -20.0` was ignored (200× smaller than jump progress). Combining `crouch_in_approach` hard termination (`base_z < 0.24 m`), `approach_base_height = -120.0`, `approach_flat_orientation = -45.0` (which killed the `21.5°` nose-up wheelie shortcut), `hip_neutral = 2.0`, and `mirror_loss_coeff = 0.25` produced tall, flat, symmetric run-ups.
3. **Stage-2 low-entropy polish (`entropy_coef = 0.0002`) on RunPod `4,096` envs:**
   - Warm-starting `runup_clean_hurdle_v2` from `runup_clean_hurdle_v1/model_2599.pt` with `entropy_coef = 0.0002` and `approach_flat_orientation = -45.0` lifted CPU hurdle clearance from `3/10 → 10/10` and cut approach pitch by `32%` in `45 min` (`~$0.70`).
4. **Live `nconmax` hot-patching & RunPod volume caching:**
   - Keeping `.venv`, Warp kernels, and checkpoints on `kxhrf5n251` (`EU-RO-1`) enabled `~72k steps/s` on RTX 4090 (`$0.89/hr`) with instant warm-starts and zero cold-start overhead.

## What Failed & Why (Do Not Repeat)

1. **2-policy `run_v5 → dyn_jump` mid-stride handoff:**
   - Tested across 4 policies (`dyn_jump_v1..v4`, `dyn_jump_4090_v1`) and 3 handoff distances (`0.80, 0.55, 0.35 m`). `run_v5` caps at `~1.4 m/s`, which lacks the kinetic energy to clear a `0.90 m + 0.14 m` upward hurdle lip (`x_peak = 4.56–4.73 m`), whereas end-to-end `runup` accelerates naturally to `3.5 m/s`. Keep `use_momentum_handoff = False` by default.
2. **Shadowed pit `unc = 1.0` OOD spike on `EmpiricalNormalization`:**
   - `runup_clean_stepup_v1` was trained on `config/map_synthesis_calibration.yaml` (`unc ∈ [0.01, 0.022]`, `std ≈ 0.004`). In `mode:=real`, shadowed `NaN` cells in the `0.20 m` step-up slot produced `unc = 1.0` (`+250 σ`), dropping clearance from `4/5 (0.79 m)` to `0/5 (0.36 m)`. Clamping `unc_out` to `[0.01, 0.025]` and setting missing pit depth to `0.45f` for `runup_stepup` in `PolicyRunner` resolved this completely.
3. **`dist < 0.0` in `PolicyRunner::sample_height_grid`:**
   - MuJoCo `mj_ray` returns `0.0` (not `1.0`!) when a downward ray origin starts inside a raised solid (`elev > sz`, which occurs on `+0.40 m` ledges). Keep `if (dist < 0.0) hgrid_out[i] = 0.0f;`.
4. **Post-landing back-pedal vs `dog_commander` settle speed:**
   - When a `3.5 m/s` run-up jump overshoots the landing marker by `0.6–0.9 m`, the jump policy back-pedals at `~0.6–0.8 m/s`, tripping a strict `0.35 m/s` settle gate even after a clean 0-N landing. Raising `max_stable_speed = 1.00 m/s` for `is_runup` (while keeping `0.35 m/s` for standing jumps) eliminated false timeouts.

## Carry-Forward to Plan 10b

- Train `map_synthesis.py` with realistic shadowed-pit `NaN` / elevated uncertainty so the Plan 10b unified 2D CNN+GRU policy handles raw `unc = 1.0` natively without C++ clamping.
- Address residual Bird scout timing/coverage variance on Go2 X LiDAR-only (`60% → ≥ 85%`) via active Bird viewpoint refinement.
