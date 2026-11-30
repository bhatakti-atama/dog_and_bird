# Verification Media: Plan 4b (Stage 2b — Map Fusion & Full `mode:=real`)

- **Date:** 2026-11-30
- **Branch:** `plan-4b/map-fusion-real-mode`
- **Plan:** [Plan 4b](../../plans/2026-11-30-plan-4b-map-fusion-real-mode.md)
- **Media:** [stage2b_fusion_real.gif](stage2b_fusion_real.gif) (`398.6 KB`, `37` frames, `< 1 MB`)
- **Mode:** **`mode:=real`** (zero `oracle_*` nodes, zero `/ground_truth/*` subscribers, `gt_quarantine_guard` active with `abort_on_violation:=True`)

## What to look for

1. **Left panel (Bird RGB):** Bird tracks Dog's dorsal `tag36h11:0` (green quad overlay) during approach, then shuttles forward (`SCOUT_LANDING`) to map the far landing surface before returning to `BUDDY` vantage for the jump.
2. **Middle panel (Dog Front RGB):** Dog walks to take-off `(3.70, 2.00)`, stands still accumulating 11 Hz Unitree L1 LiDAR scans on the near edge, freezes the live `/fused_map`, and executes a standing jump across the `0.50 m` gap / `0.15 m` drop.
3. **Right panel (Live `/fused_map` by `source`):**
   - **Green (`source = 1.0`):** Dog-only cells (near edge / L1 LiDAR + D435i).
   - **Blue (`source = 2.0`):** Bird-only cells (far landing mapped during `SCOUT_LANDING`).
   - **Cyan (`source = 3.0`):** Overlapping cells fused by inverse-variance weighting.
   - **White trail / dot:** Real EKF `/dog/odom`; **orange dot:** noisy `/bird/odom`; **yellow cross:** landing target `(4.95, 2.00)`.

## Measured Stage 2b `mode:=real` E2E Results

| Variant | Jump result | True target err | Failure contact | Near-edge RMSE (cov) | Landing RMSE (cov) | Bird delay p50 | RTF | GT subs / violations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Go2 EDU** (`enable_dog_depth:=true`) | **PASS** (2 s hold) | `0.094 m` | **0-N (`False`)** | `0.0168 m` (`100%`) | `0.0113 m` (`100%`) | `40.0 ms` | `1.00×` | `0 / 0` (`guard_alive=True`) |
| **Go2 X** (`enable_dog_depth:=false`, LiDAR-only) | **PASS** (2 s hold) | `0.080 m` | **0-N (`False`)** | `0.0152 m` (`100%`) | `0.0038 m` (`100%`) | `40.0 ms` | `1.00×` | `0 / 0` (`guard_alive=True`) |

- **Automated suites:** ROS 2 `colcon test` **35/35 PASS** (`0` errors, `0` failures; `training/` untouched in Plan 4b).
- **Saved paired maps (`$DOGBIRD_DATA/real_maps/`):** `frozen_1796054678559_6559999999_edu.{npz,json}`, `frozen_1796054690755_5699999999_go2x.{npz,json}`.

## Verdict

**PASS** — Both Go2 EDU and Go2 X (LiDAR-only) complete the full blind-gap jump in strict `mode:=real` on the live fused height map with `0-N` trunk/knee contact, `< 2 cm` near/landing RMSE, `40 ms` Bird fusion delay, `1.00×` RTF, and `0` quarantine violations.

## Regeneration

```bash
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
python3 ros2_ws/src/dog_bird_bringup/scripts/stage2b_real_e2e_verify.py --mode both
python3 ros2_ws/src/dog_bird_bringup/scripts/record_stage2b_media.py \
  --out docs/media/2026-11-30_plan-4b-stage2b-fusion/stage2b_fusion_real.gif
```
