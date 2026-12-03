# Plan 7a lessons: Stage 5a — System Hardening, Hardware-Safety Telemetry & Strict-Visibility Gate

- **Date:** 2026-12-03
- **Branch:** `plan-7a/hardening-telemetry-gate`
- **Plan:** [Plan 7a](../plans/2026-12-03-plan-7a-hardening-telemetry-gate.md) (first half of Stage 5, preceding [Plan 7b](../plans/2026-12-03-plan-7b-eval-suite-showcase.md))
- **Task 1 gate report:** [Plan 7a Strict-Visibility Gate](../experiments/2026-12-03-plan-7-strict-visibility-gate.md)

## 1. Summary

Plan 7a hardened the core Dog & Bird stack, instrumented Go2 hardware-safety telemetry across both C++ and Python simulators, built the strict-visibility randomized world generator, and locked a verified `mode:=real` baseline on `main` ahead of Plan 7b's statistical evidence suite and showcase video.

| Task | Outcome |
| --- | --- |
| 1. Hardware-safety telemetry & strict-visibility gate | Added `SafetyTelemetry` (`peak_foot_grf_n`, `peak_foot_grf_bw`, `peak_torque_pct`, `peak_vel_pct`, `peak_power_w`) in C++ `PolicyRunner` / `eval_summary.json` and Python `sim2sim.py` (`test_hardware_safety_telemetry_grf_and_power` PASS). Gate-tested `rough_v4` (`90.0%` / `100%` 0-N at `drop = 0.40 m, rough = 0.02 m` without a hurdle wall; `0%` on `+0.14 m` hurdle wall), PIE (`0/20` `body_contact`), and `rough_v5_soft` (`0%` strict 0-N) -> kept `rough_v4`. |
| 2. Robotics-grade hardening | Added anti-dilation cliff-aware outlier gate (`cliff_jump_threshold_m = 0.45 m`) in `elevation_fusion.cpp`, Bird-only z-datum alignment (`>= 4 cm` deadband) in `dog_commander.py`, removed the magic `0.35..0.48 -> 1.16` span override in `gap_analyzer.py` (continuous `takeoff_standoff_m = 0.24`, `landing_offset_m = 0.40`), generalized survey heading toward the mission target in `route_planner.py`, and guarded `if rclpy.ok(): rclpy.shutdown()` across Python ROS 2 nodes. |
| 3. Strict-visibility world generator & showcase scene | Built `eval_world_gen.py` (randomized width, drop, roughness, yaw, non-grid-aligned near edge, far-side occluder, rejecting any world with `landing_lidar_hits > 0` or `landing_depth_hits > 0`) and `stage5_showcase_canyon.xml` (`near_l1 = 520, land_l1 = 0, land_d435 = 0, bird = 292`; `7/7` visibility tests PASS). |
| 4. Live `mode:=real` verification, full suites & review | **PASS** on both **Go2 EDU** (`MISSION_COMPLETE`, `0.342 m` GT target err, **0-N contact**, `7.17 BW` / `1055 N` peak foot GRF, `2159 W` peak power vs `3000 W` ceiling) and **Go2 X LiDAR-only** (`MISSION_COMPLETE`, `0.298 m` GT target err, **0-N contact**, `3.81 BW` / `561 N` peak foot GRF, `2125 W` peak power). Full suites: **52/52 ROS 2** + **87/87 training/visibility** PASS. |

## 2. What we learned

1. **Physical trade-off between Go2 head-mounted D435i visibility and standing hurdle clearance:**
   At the `0.30 m` standing take-off pose, Go2's D435i sits at `x = 4.04 m, z = 0.40 m` (`4 cm` past the near edge). Achieving literal `0` D435i hits across `[x_far + 0.06, x_far + 0.80]` on a `0.45 m` gap / `0.40 m` drop geometrically requires a far-side vertical wall rising to `z = +0.14 m` *above* the take-off plateau (`0.54 m` above the landing). Under real Go2 actuator limits and strict 0-N knee contact, hurdling a `+0.14 m` wall is outside the standing jump envelope (`rough_v4`: `0%`, PIE: `0%`, `rough_v5_soft`: `0%`). We keep `rough_v4` (`90%` / `100%` 0-N on `drop = 0.40 m, rough = 0.02 m` without a hurdle wall) and report this honestly per `10-constraints-and-go2.md`.
2. **1-sided "higher-wins" cliff gates dilate cliffs into thin air:**
   Blocking downward pit returns (`z < elev_ref - thresh`) allowed noisy L1 edge-spill points (`x = 4.01, z = 0.00`) to lock the `[4.00, 4.05]` pit cell to `0.00 m`, shifting Dog's take-off pose `5–7 cm` forward so its front paws sat `8 mm` from the cliff edge. Switching to an **anti-dilation gate** (rejecting stray higher edge-spill returns `z > elev_ref + 0.45` once a pit cell has strong support `var_ref < 0.25 * v_meas`, while always allowing downward pit returns to expose cliffs) fixed both Go2 EDU and Go2 X cleanly.
3. **Z-datum alignment must isolate Bird VIO drift from Dog EKF z-offset on Go2 X:**
   On Go2 X (LiDAR-only), `dog_leg_odom` reports `z ≈ 0.258 m`, biasing L1 plateau points to `-0.036 m`. Measuring `z_offset` from `source == 1` or `source == 3` cells shifted Bird's true `-0.25 m` landing up by `+3.6 cm`. Restricting `align_map_z_datum` to Bird-only cells (`source == 2`) with a `4 cm` deadband cancels real Bird VIO z-drift without perturbing clean maps.
4. **Live `mode:=real` Go2 hardware-safety margins are well inside real hardware ceilings:**
   Clean jumps on `stage4_mission_canyon.xml` recorded **`3.81–7.17 BW`** (`561–1055 N`) peak per-foot landing GRF and **`2125–2159 W`** peak total mechanical power — comfortably below Go2's `3000 W` working power ceiling.

## 3. Ready for Plan 7b (Stage 5b: Statistical Evidence Suite & Showcase Video)

- Frozen, reviewed Plan 7a stack on `main` with `SafetyTelemetry` wired end-to-end in both `sim2sim.py` and `mujoco_sim_node` (`eval_summary.json`).
- Execute [Plan 7b](../plans/2026-12-03-plan-7b-eval-suite-showcase.md): `N = 100` split batch + 3-way map ablation (`Fused` / `Bird-only` / `Dog-only`) + PIE baseline, `N = 30` live `mode:=real` E2E (`20` EDU + `10` Go2 X) + refusal curve, evidence report + plots, and final `1080p` showcase video + Milestone 1 doc closure.
