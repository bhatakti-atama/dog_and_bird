# Plan 3 lessons: Stage 1 — Simulator node, ROS 2 plumbing, and Bird companion flight

- **Date:** 2026-11-30
- **Branch:** `plan-3/sim-ros-bird` (reviewed and squash-merged into `main` at `72bb80d`)
- **Plan:** [Plan 3](../plans/2026-11-30-plan-3-sim-ros-bird.md)
- **Verification media:** [docs/media/2026-11-30_plan-3-walk-v1/](../media/2026-11-30_plan-3-walk-v1/README.md) (`walk_v1`) and [docs/media/2026-11-30_plan-3-stage1-oracle/](../media/2026-11-30_plan-3-stage1-oracle/README.md) (Stage 1 live E2E **ORACLE** demo)

## 1. Summary

Plan 3 retired Stage 1's integration risk: **both robots (Go2 EDU + Skydio X2) are now wired into a single native ROS 2 Jazzy + C++ MuJoCo 3.11.0 simulator node** with an in-process 50 Hz ONNX policy runner (walk + jump), a dedicated 15 Hz EGL camera rendering thread, Bird companion flight, and mechanically enforced ground-truth quarantine.

| Task | Result |
| --- | --- |
| 1. PIE walker gate & `DogBird-GO2-Walk` | PIE failed (`2/10` waypoint gate, `0/6` omnidirectional suite: no `vy`, no reverse, low-speed deadzone). Trained `walk_v1` in 27m 11s (`4096` envs × `3000` iters, DC-motor limits): **10/10** waypoint gate (`0.062 m` mean err, `0.025 m/s` hold), **6/6** nav suite, `0.15 ms/step`. |
| 2. Edge-strike parity & URDF mounts | Short-window (0.25 s) CPU-vs-Warp edge-strike parity **PASSED** (< 2 cm). Exact `lidar_l1` (`radar_joint`), `front_rgb` (`front_camera_joint`), and `depth_d435i` mounts populated in `config/robots/go2_edu.yaml`. |
| 3. ROS 2 workspace & `dog_bird_interfaces` | `ros2_ws/` initialized; MuJoCo 3.11.0 C SDK installed under `$DOGBIRD_DATA/deps/`; ONNX Runtime 1.22.0 linked from vendored `unitree_rl_mjlab`; `Jump.action` and `RouteDecision.msg` built. |
| 4. Combined Dog + Bird + Gap scene | Menagerie `skydio_x2` vendored (Apache-2.0) with `gimbal_rgb` and `stereo_depth`; combined `stage1_gap_050.xml` built and validated against `config/robots/go2_edu.yaml`. |
| 5. C++ `dog_bird_sim` core | `rclcpp_components` simulator node (`dt=0.005 s`, 50 Hz lockstep ONNX walk+jump runner, 200 Hz Bird PID + VIO drift noise, `/sim/reset`). All 4 gtests PASS, including C++ 0-N jump & < 2 cm GridMap-vs-raycast parity. |
| 6. Dedicated EGL renderer thread | Separate EGL thread publishing Bird RGB/Depth + Dog RGB/Depth + `CameraInfo` at `15.5 Hz` with **`1.02×` real-time factor** (zero physics blocking). |
| 7. Oracle stand-ins, quarantine, commander, Bird flight | `oracle_dog_pose`, `oracle_map`, `gt_quarantine_guard` (tested in both `oracle` and `real` modes), `dog_commander` (`/dog/jump`), and `bird_flight` built and unit-tested. |
| 8. Stage 1 live E2E ORACLE demo | Full walk (1.5 m) → freeze map → 0.50 m standing jump → 2 s hold **PASSED** (`0.073 m` target err, **0 trunk/knee contact**, Bird `0.210 m` buddy err at `z = 1.49 m`, `0` quarantine violations, `1.02×` RTF, `634 KB` GIF). |

## 2. What we learned

1. **Exact `go2_constants.py` default pose & solver flags are critical for C++ sim2sim parity:**
   Guessing hip sign (`±0.1`) or `stand_z = 0.278` caused the C++ jump to fall short into the pit. Matching `sim2sim.py` (`FL/RL hip = -0.1`, `FR/RR hip = +0.1`, `thigh = 0.9`, `calf = -1.8`, `stand_z = 0.32`, `iterations = 10`, `ls_iterations = 20`, `ccd_iterations = 50`) immediately restored 0-N jumps and < 2 cm parity.
2. **Filter `actuator_trntype == mjTRN_JOINT` in multi-robot scenes:**
   Skydio X2's 4 thrust actuators use `mjTRN_SITE`; iterating `actuator_trnid` without checking `trntype` collided site IDs `0..3` with Go2 hinge joint IDs.
3. **Clamp quadrotor yaw/attitude delta thrusts before mixing:**
   Uncapped yaw P gain (`2.0`) saturated Skydio X2's collective hover thrust (`3.25 N/rotor`) during large yaw turns, causing the drone to lose altitude. Clamping `roll/pitch` to `±1.5 N` and `yaw` to `±0.6 N` kept Bird rock-solid at `z = 1.50 m` (`0.113 m` buddy XY error).
4. **MuJoCo 3.11.0 C API `mj_ray` takes 9 arguments:**
   The 9th argument (`mjtNum* normal`) is new in MuJoCo 3.11 (pass `nullptr` when unused).
5. **Same-stage fine-tuning of a converged PPO critic (`gap_v5`) needs care:**
   Overnight `gap_v5` collapsed because exposing a converged critic to uncapped short-gap/deep-drop cells spiked value loss to `10¹²`. Keep `gap_v4` for Stage 1–2 and design Plan 5's rough-landing fine-tuning with critic warm-up / value clipping.
6. **Call `mj_camlight` after `mj_kinematics` in offscreen EGL rendering:**
   `mj_kinematics` alone does not update `cam_xpos`/`cam_xmat`, causing all fixed cameras to render from `(0, 0, 0)`. Calling `mj_camlight(model_, rdata)` fixed Bird and Dog camera framing immediately.
7. **Never silently fall back to ground-truth raycasts at runtime:**
   Fresh-eyes review caught that `PolicyRunner::sample_height_grid` could fall back to `mj_ray` if `/dog/jump_cmd` arrived before `/dog/jump_map`. Fixed to fill unknown (`1.0`) whenever `use_raycast_fallback == false` and no frozen map is present, and synchronized `PolicyRunner` mode/contact state under `cmd_mutex_`.

## 3. Open items for Plan 4 (Stage 2: Real eyes — perception & fusion)

- **Add Unitree L1 LiDAR ray-casting (`/dog/lidar/points`)** to `dog_bird_sim` using the `dog/lidar_l1` site already mounted at the exact URDF `radar_joint` pose.
- **Add static TF publishers** for `dog/base_link -> dog/front_rgb_optical`, `dog/depth_d435i_optical`, `dog/lidar_l1`, and `bird/base_link -> bird/gimbal_rgb_optical`, `bird/stereo_depth_optical` so `apriltag_ros` and `elevation_mapping_cupy` can transform sensor frames cleanly.
- **Swap `oracle_dog_pose` and `oracle_map`** for real `apriltag_ros` + `robot_localization` + `elevation_mapping_cupy` (tested first per `14-delivery-stages.md`, with custom `grid_map` fallback) and run in `mode:=real`.
- **Rough-terrain walker (Plan 5):** `walk_v1` (flat-trained) handles 4 cm rubble without falling, but snags on 8 cm rubble/steps; train a rough-terrain walker in Plan 5 alongside rough-landing jumps.
