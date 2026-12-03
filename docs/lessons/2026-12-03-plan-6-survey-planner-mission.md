# Plan 6 lessons: Stage 4 — Opening Survey, Envelope Planner, Refusals, Routes & Full Mission

- **Date:** 2026-12-03
- **Branch:** `plan-6/survey-planner-mission`
- **Plan:** [Plan 6](../plans/2026-12-03-plan-6-survey-planner-mission.md)
- **Task 1 gate report:** [Plan 6 Stage 4 Gate](../experiments/2026-12-03-plan-6-stage4-gate.md)
- **Verification media:** [docs/media/2026-12-03_plan-6-stage4-mission/](../media/2026-12-03_plan-6-stage4-mission/README.md) (`932.1 KB` 3-panel live `mode:=real` GIF)
- **Authored mission configs (zero terrain):** [config/missions/stage4_canyon.yaml](../../config/missions/stage4_canyon.yaml), [config/missions/stage4_infeasible.yaml](../../config/missions/stage4_infeasible.yaml)

## 1. Summary

Plan 6 delivered **Stage 4 ("Real decisions")** — the complete autonomous mission in strict **`mode:=real`** (`0` `/ground_truth/*` runtime subscribers, zero hardcoded terrain or gap geometry): opening survey → coarse route ranking → automatic gap-ahead detection → gap-anchored fine map → envelope-driven refusal of Gap A (`0.80 m`) → safe plateau detour to Route B → acceptance & blind rough jump over Gap B (`0.45 m`, `0.25 m` drop, `0.02 m` rubble, 0-N contact) → `JUMP_GO -> WALK` handoff → GPS target arrival (`≤ 1.0 m`).

| Task | Outcome |
| --- | --- |
| 1. Stage 4 canyon world & gate | Built `build_stage4_mission_scene.py`, `stage4_mission_canyon.xml`, `stage4_infeasible_canyon.xml`, zero-terrain `stage4_{canyon,infeasible}.yaml`; generalized `check_scene_visibility()` y-bounds (`5/5` PASS); gate-tested `rough_v4` (`0.069 m` err at `x_far + 0.45 m`). |
| 2. Two-layer fusion (`dog_bird_perception`) | Added `ElevationFusionGrid::recenter()` (with finite-coord validation), `/fusion/anchor_center` (`geometry_msgs/PointStamped`), and `require_dog_self_filter` toggle so one C++ binary powers both `0.25 m` `/bird/coarse_map` and gap-anchored `0.05 m` `/fused_map`. |
| 3. Bird flight (`bird_flight.py`) | Added `SURVEY` (`z = 4.8 m` hover waypoints) and `JUMP_VANTAGE` (elevated lateral vantage viewing take-off + landing); increased `BUDDY` yaw clamp to `1.0 rad/s` for faster post-scout AprilTag re-lock. |
| 4. Envelope & Gap Analyzer (`envelope.py`, `gap_analyzer.py`) | Loaded Plan 5's 3D `config/jump_envelope.yaml`; built purely fine-map gap measurement with cliff-smear-immune trimmed `p10..p90` roughness estimator & lateral foothold scoring; verified on synthetic, rotated, and real Stage 3 `.npz` maps. |
| 5. Coarse Route Ranker & Detector (`route_planner.py`) | Built `MissionConfig`, 3-point survey pattern, coarse-map route ranker (length + tall walls only, never drops/gaps), gap-ahead detector, and shared-prefix safe detour junction finder. |
| 6. Mission Manager (`mission_manager.py`, `dog_commander.py`) | Implemented decoupled `MissionStateMachine` + thread-safe `MissionManagerNode` (`RouteDecision`, `active_route`, `decision_marker`), plus AprilTag `/bird/dog_pose_est` re-lock wait & `JUMP_VANTAGE` in `dog_commander`. |
| 7. Bringup (`stage4_mission.launch.py`, `stage4.rviz`) | Wired dual-layer `coarse_elevation_fusion` + gap-anchored `elevation_fusion`, perception, planner, and `gt_quarantine_guard` for Go2 EDU & Go2 X. |
| 8. Live `mode:=real` E2E, review & media | **PASS** on Go2 EDU (`0.362 m` target err, 0-N, `0.99×` RTF), Go2 X LiDAR-only (`0.335 m` target err, 0-N, `0.99×` RTF), and Infeasible (`MISSION_INFEASIBLE`, `0` jumps, `0.98×` RTF); `50/50` ROS 2 + `84/84` training/visibility tests PASS; `932.1 KB` 3-panel GIF recorded. |

## 2. What we learned

1. **Cliff-wall smear cells blow up raw height variance in landing roughness checks:**
   Even 5–8% cliff-wall smeared cells right behind `u_far` (`z ≈ -0.60 m`) inflated raw `var(z)` to `0.068–0.129 m` on true `0.02 m` rubble, causing false refusals. Switching `gap_analyzer.py` to a trimmed `p10..p90` roughness estimator (`(q90 - q10) / 1.6 - 0.5 * sigma_meas`) and tightening `slice_is_far` to `z_near - 0.48 m` eliminated false refusals completely (`rough = 0.010–0.012 m`, `fh = 0.90–0.92`).
2. **Grid-snapping `/fusion/anchor_center` to `0.05 m` is critical for Go2 X (LiDAR-only):**
   An unaligned re-anchor like `(4.81, -3.01)` caused `0.05 m` cells to straddle the physical `x = 4.000` cliff edge, letting L1 LiDAR top-surface points smear `x = 4.00` to `-0.099 m` (5 cm forward) and making `rough_v4` jump short on Go2 X. Snapping `anchor_center` to `0.05 m` multiples resolved Go2 X LiDAR-only on the very first run (`0.335 m` final target err, 0-N contact).
3. **Explicit AprilTag re-lock wait after `SCOUT_LANDING` prevents blind cliff approaches:**
   During `SCOUT_GAP`, Bird faces away from Dog for `4.5 s`. Requiring a fresh `/bird/dog_pose_est` sighting after switching back to `BUDDY` before walking to `takeoff_pose` ensures closed-loop EKF accuracy right at the cliff lip.
4. **Shared-prefix detour indexing prevents canyon-cutting bugs:**
   Because all candidate routes terminate at the same GPS target, matching "last shared waypoint" picked the target across the canyon. Walking only the shared prefix from start reliably selects the safe upstream plateau junction `(2.5, 0.0)`.
5. **Fresh-eyes review hardening:**
   Added `None` guard in `GridMapAccessor.__init__`, `MutuallyExclusiveCallbackGroup` + `threading.Lock` in `MissionManagerNode`, clearing stale `self._fused_map = None` on re-anchor, and `std::isfinite` validation in `ElevationFusionGrid::recenter()`.

## 3. Open items for Plan 7 (Stage 5: Evaluation & Showcase Video)

- **Split + End-to-End evaluation harness (`01-intent-and-scene.md`):** Build randomized world generator & batch runner measuring:
  - split mapping/fusion error + jump policy evaluation with injected real error;
  - ~30 full-pipeline `mode:=real` runs;
  - 3-way ablation (`Fused` vs `Bird-only` vs `Dog-only`) + Go2 X LiDAR-only run + envelope-edge refusal curve;
  - **hardware-safety telemetry** (user decision 2026-12-01): peak per-foot landing GRF (N & BW multiples), peak joint torque/velocity utilisation vs `config/robots/go2_edu.yaml`, and peak total mechanical power (`∑ |τ_i · ω_i|` vs Go2's `3000 W` ceiling).
- **Polished showcase video:** Record final high-resolution `mode:=real` showcase video with side-by-side Dog/Bird views, source-colored fused map overlay, and live `RouteDecision` captions.
