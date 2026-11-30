# Plan 4b lessons: Stage 2b — Map Fusion & Full `mode:=real`

- **Date:** 2026-11-30
- **Branch:** `plan-4b/map-fusion-real-mode` (reviewed and squash-merged into `main`)
- **Plan:** [Plan 4b](../plans/2026-11-30-plan-4b-map-fusion-real-mode.md)
- **Gate report:** [elevation_mapping_cupy Gate](../experiments/2026-11-30-elevation-mapping-cupy-gate.md)
- **Verification media:** [docs/media/2026-11-30_plan-4b-stage2b-fusion/](../media/2026-11-30_plan-4b-stage2b-fusion/README.md) (`398.6 KB` 3-panel live `mode:=real` GIF)

## 1. Summary

Plan 4b replaced the last remaining Stage 1 oracle stand-in (`oracle_map`) with live two-robot elevation map fusion, completing **Stage 2 ("Real eyes")** in full **`mode:=real`** with **zero** `/ground_truth/*` subscribers for both **Go2 EDU** and **Go2 X (LiDAR-only)**.

| Task | Result |
| --- | --- |
| 1. `elevation_mapping_cupy` gate | **FAIL on Criterion 1** (no Jazzy apt package, no `nvcc`/CUDA toolkit, no `cupy` in PEP-668 Python 3.12; also robot-centric scrolling with no native `source` layer). Switched immediately to the approved spec fallback: custom C++ `grid_map` node (`ros-jazzy-grid-map-* 2.2.2` already installed). |
| 2. `depth_to_points_node` (C++ component) | Projects `32FC1` Bird stereo depth and optional Dog D435i depth into optical-frame `PointCloud2` preserving exact capture timestamps, with endianness/step/intrinsics validation. `test_depth_to_points` **PASS**. |
| 3. `elevation_fusion_node` (C++ `grid_map`) | Fixed gap-anchored `map`-frame `GridMap` (`elevation`, `variance`, `source` = `1=Dog, 2=Bird, 3=Both`) + per-robot ablation maps (`/dog/elevation_map`, `/bird/elevation_map`), inverse-variance Kalman updates, Dog OBB self-filtering in `dog/base_link` TF, and `/fusion/bird_delay_ms` latency telemetry. `test_elevation_fusion` **PASS** (exact `PolicyRunner` column-major layout parity). |
| 4. Bird `SCOUT_LANDING`, map readiness & `frozen_map_recorder` | `bird_flight` shuttles ahead (`SCOUT_LANDING`) to map the landing with its `60°`-downward stereo camera while `dog_commander` accumulates `≥ 1.5 s` of 11 Hz L1 LiDAR and checks near-edge + landing ROI coverage/variance before freezing `/fused_map`. `frozen_map_recorder` saves paired `(fused_map, gt_terrain)` `.npz`/`.json` to `$DOGBIRD_DATA/real_maps/` with zero `/ground_truth/*` subscriptions. |
| 5. `stage2_real.launch.py`, E2E (`mode:=real`) & media | Both **Go2 EDU** (`0.102 m` err, `1.65 cm` near / `1.16 cm` landing RMSE, `40.0 ms` Bird delay, `1.26×` RTF) and **Go2 X LiDAR-only** (`0.060 m` err, `1.39 cm` near / `0.46 cm` landing RMSE, `40.0 ms` Bird delay, `1.00×` RTF) **PASS** with **0-N** trunk/knee contact, `gt_quarantine_guard` alive, and **0** `/ground_truth/*` subscribers. Full ROS 2 suite: **35/35 PASS**. |

## 2. What we learned

1. **Depth point-cloud queue latency (`360 ms` → `40 ms`):**
   With `stride = 2` (19.2k pts/frame × 2 depth cameras × 15 Hz) and default `SensorDataQoS` (depth 5), `elevation_fusion_node` built a 5-frame backlog in Go2 EDU mode (`bird_delay_p50 = 360 ms`). Switching to `SensorDataQoS().keep_last(1)` and `stride = 3` (still >2× denser than the 5 cm grid) dropped `bird_delay_p50` 9× to **`40.0 ms`** on both EDU and Go2 X while keeping `< 1.7 cm` RMSE and `≥ 1.00×` RTF.
2. **Vertical cliff-wall smearing & take-off precision:**
   Real 3D depth/LiDAR returns on the vertical cliff walls (`x = 4.00` and `x = 4.50`) average into boundary 5 cm cells (e.g. `-0.79 m` at `x = 4.45`). When Dog stopped at the outer edge of `dog_commander`'s `0.05 m` arrival band (`x = 3.646 m`, `5.4 cm` back from `3.70 m`), flat-trained `gap_v4` clipped the far edge on one EDU trial. Tightening take-off arrival to `<= 0.035 m` (`<= 0.06 rad`) resolved this cleanly, and the saved real `.npz` maps now give Plan 5 exact cliff-smear statistics to train against.
3. **Quarantine-clean `mode:=real` E2E verification:**
   Adding an optional `eval_summary_path` parameter to `mujoco_sim_node` (default `""`) lets `stage2b_real_e2e_verify.py` assert exact physics landing pose and `0-N` failure contact post-shutdown while maintaining **literally zero** `/ground_truth/*` ROS subscribers during the live run.
4. **Fresh-eyes review catches fixed before merge:**
   - Moved ROS publishers above subscriptions/services/timers in `depth_to_points_node.hpp` and `elevation_fusion_node.hpp` for safe component shutdown unwind order.
   - Replaced unread `stdout=subprocess.PIPE` with `subprocess.DEVNULL` in E2E/media scripts to prevent 64 KB pipe-buffer deadlocks.
   - Required Dog self-filter TF (with `TimePointZero` fallback) before integrating Bird points so Dog's chassis can never leak into `/fused_map`, switched `elevation_fusion_node` to a sim-time timer (`rclcpp::create_timer`), guarded malformed `PointCloud2` and `NaN` variances, and unblocked `SCOUT_LANDING` from the `BUDDY` EKF covariance hover gate.

## 3. Open items for Plan 5 (Stage 3: Rough Landings & Full Jump Policy)

- Calibrate training-map synthesis in `training/` from the saved `$DOGBIRD_DATA/real_maps/*.npz` snapshots (near/landing noise `~1–2 cm`, cliff-wall boundary smearing, `40 ms` Bird fusion delay, and `0.02–0.05 m` Bird VIO drift).
- Test Plan 2's `gap_v4` (and PIE) on uneven rubble landings with real-map noise + far-side occluder lip (`09-world-and-knowledge.md` strict visibility rule) as Plan 5 Task 1 gate before warm-starting rough-landing training.
- Parameterize `dog_commander` ROI orientation and `bird_flight` scout vector for arbitrary jump headings (currently `+X` aligned for Stage 2).
