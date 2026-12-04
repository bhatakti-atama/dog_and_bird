# Plan 8 Lessons — Standing Step-Up Ledge Finale, All-Rough Terrain & Shared Canyon Visuals

**Date:** 2026-12-04  
**Branch:** `plan-8/step-up-rough-canyon`  
**Plan:** [2026-12-04-plan-8-step-up-rough-canyon.md](../plans/2026-12-04-plan-8-step-up-rough-canyon.md)  
**Evidence:** [2026-12-04-plan-8-stage6-evidence.md](../experiments/2026-12-04-plan-8-stage6-evidence.md)

---

## Key Lessons Learned

1. **Opposing motor synergies break single small-MLP unification; dual-skill ONNX dispatch eliminates regression.**
   - Drop-down standing jumps pitch forward (`+pitch`) with horizontal hind-leg extension, whereas standing step-ups onto `+0.18–0.20 m` ledges pitch sharply backward (`-pitch`) to lift front paws over a vertical riser and tuck hind legs vertically.
   - Both unified-MLP runs (`unified_z0_v2` from scratch, `unified_v3` warm-started from `rough_v4` on `1024` envs) regressed drop-down performance from `90–100%` down to `34–75%` and failed the zero-regression gate.
   - Keeping `rough_v4` untouched for drop-downs and dispatching a dedicated `stepup_v2` policy inside C++ `PolicyRunner` when `target.z > takeoff_ground_z + 0.05` (exact same 596-float ABI, zero ROS message changes) delivered **0% drop-down regression** and **92–100% 0-N upright step-up landings** on `+0.15–0.20 m` rough ledges.

2. **Never offset `scan_center` in `base_link` Z (`pitch-swing` CPU–Warp parity trap).**
   - Mounting `scan_center` at `z = +1.0 m` in `base_link` to avoid raycasting from below an elevated ledge caused `±50 cm` world-X ray-grid swing during `~30°` takeoff pitch, creating a `58 cm` CPU–Warp divergence.
   - Keeping `scan_center` at `z = 0.0` in `base_link` (only adding world-Z `+1.0 m` inside CPU `mj_ray` and clamping `dist < 0.0 -> 0.0` in `sim2sim.py` and `policy_runner.cpp`) restored **`< 0.01 cm` CPU–Warp parity** on both drop-downs and step-ups.

3. **Flush vertical step-up risers need physical standoff and pit-aware width measurement.**
   - On a `0.05 m` elevation grid, a flush vertical riser spans 1–2 transitional cells (`0.05–0.10 m`), which must be classified as `measured_width = 0.0 m` when no pit (`z < z_near - 0.10`) exists between near and far surfaces (`gap_analyzer.py`).
   - Unlike drop-down cliffs (empty air ahead), a vertical step-up wall physically blocks Go2's front feet (`~0.22 m` ahead of `base_link`) if `takeoff_standoff` is `< 0.36 m`. Setting `eff_standoff = 0.42 m` for step-ups placed Go2 cleanly inside `stepup_v2`'s `[0.30, 0.44 m]` training range and eliminated take-off alignment timeouts.

4. **Generalize `align_map_z_datum` for multi-jump missions across elevation terraces.**
   - Hardcoding `expected_takeoff_z = 0.0` in `dog_commander.py` worked for single-jump missions starting at `z = 0`, but shifts the fused map vertically on a second jump starting from a lower terrace (`z = -0.25 m`). Passing `expected_takeoff_z = dog_ground_z` preserved exact elevation alignment on Finale Ledge C.

5. **Warp GPU stability boundary for dual-patch rough terrains (`takeoff` + `landing` rubble).**
   - `4×8` grids with both takeoff and landing 20 cm rubble (`~2,592` boxes) hit intermittent Warp memory corruption at `num_envs = 2048` on the 10 GB RTX 3080, whereas `num_envs = 1024` (`nconmax=24, njmax=300, ccd_iterations=50`) ran **0 crashes across 11,800+ consecutive iterations** (`34–37k steps/s`).

6. **Controlled negative-control scenes should share the same terrain seed.**
   - Varying only `finale_rise` (`0.18 m -> 0.50 m`) on the same `seed = 6` terrain gives a true single-variable refusal control without confounding rough-block placement at Gap B.
