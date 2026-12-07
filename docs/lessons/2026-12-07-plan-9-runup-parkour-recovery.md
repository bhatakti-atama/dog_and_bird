# Plan 9 Lessons — Stage 7: RunPod Burst Training, Run-Up Parkour & Autonomous Fall Recovery

- **Date:** 2026-12-07
- **Plan:** [docs/plans/2026-12-05-plan-9-runup-parkour-and-recovery.md](../plans/2026-12-05-plan-9-runup-parkour-and-recovery.md)
- **Evidence:** [docs/experiments/2026-12-07-plan-9-stage7-evidence.md](../experiments/2026-12-07-plan-9-stage7-evidence.md)

---

## 1. Mandatory `$0` Local RTX 3080 Pre-Flight Before Any Cloud GPU Spend
- Running a 150-iteration local pre-flight (`training/eval/preflight_check.py`, `1,024` envs, ~30 s) caught reward-sign, curriculum, and NaN issues at `$0` before renting a RunPod GPU.
- Persisting `WARP_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` on the RunPod Network Volume (`scripts/runpod_worker.sh`) eliminated repeated cold-start compilation overhead across queued runs.
- Teardown hygiene: explicitly verify both `runpod_launch.py status` (empty) and `runpodctl network-volume list` (`[]`) and clear `.env.runpod` IDs when pausing between sprint phases so idle billing stays at `\$0.00/mo`.

## 2. Proprioceptive Height for `FALL_RECOVERY` Hysteresis
- **Bug caught in fresh-eyes review:** Computing `base_height_m = wz - ground_z` with a fallback `ground_z = 0.0` outside the gap-anchored frozen map would falsely trigger and permanently trap `FALL_RECOVERY` on lower terraces (`z <= -0.18 m`).
- **Fix:** Compute `base_height_m = wz - min_f(foot_geom_z[f])` directly from the Dog's own feet (`foot_geom_ids_`). It is elevation-invariant across arbitrary multi-terrace canyons and requires zero map or ground-truth data.

## 3. Run-Up Parkour Breaks the Standing `+0.14 m` Hurdle Ceiling — With a Perception Caveat
- Standing policies (`rough_v4`, `stepup_v2`, PIE) all scored `0%` on `+0.14 m` far-side occluder hurdles. Adding a `2.2 m` run-up (`DogBird-GO2-RunUpParkour`) pushed `runup_v2` to **`100%` (30/30)** strict 0-N clearance across `0.90 m + 0.14 m` hurdles, `1.00 m` drop-downs, and `+0.35 m` rough ledges (`runup_v1_s42`: `90%` at `< 2,710 W`).
- However, in live `mode:=real`, backing up `2.2 m` without first locking the near edge with Dog's L1 LiDAR left `dog_only_cells = 0` at the cliff and exposed the jump to Bird's `+8 cm` VIO drift (`52.2 cm` near-edge RMSE vs `0.53 cm` landing RMSE).
- **Takeaway for Plans 10 & 12:** Plan 10's unified 2D CNN+GRU RMA policy should include `±10 cm` height-map edge-shift domain randomization, and Plan 12's active Bird perception should explicitly minimize near-edge / landing map variance and VIO drift.

## 4. Narrow-Beam Traversal Needs Exteroception (Deferred to Plan 10)
- `DogBird-GO2-RunBeam` without a height scan achieved **`1.44 m/s`** rough running (`run_v4`, `899.5 W`), but blind proprioceptive MLPs cannot reliably track a `30 cm` narrow beam centerline without stepping off.
- Narrow-beam traversal is cleanly deferred to **Plan 10** where the unified 2D CNN+GRU policy ingests the local height map directly.

## 5. Coarse-Map Runway Backfill & Standing Rough-Stone Tolerance
- Expanding `/fused_map` from `6.0 × 6.0 m` → `8.0 × 8.0 m` and backfilling runway cells from `/bird/coarse_map` prevented unmapped (`NaN -> pit`) cells behind the Dog during `2.2 m` run-ups — but `max_forward_u` must stay capped at `<= 1.50 m` (behind the minimum `1.60 m` run-up standoff) so coarse cells never smear into the gap pit.
- On all-rough stone plateaus, relaxing standing takeoff `pos_tol` from `0.035 m` → `0.10 m` only after `10.0 s` elapsed preserves tight convergence when unobstructed while eliminating micro-stall timeouts near step-up ledges (`plan9_runup_reels/` finished `MISSION_COMPLETE` at `0.155 m` err, `0-N`, `1,738 W`).
