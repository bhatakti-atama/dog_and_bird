# Dog & Bird

**A robot dog jumps a gap it cannot see, trusting a drone that can.**

Dog & Bird is a simulated air–ground robot team. A Unitree Go2 quadruped (the **Dog**) and a small Skydio X2 drone (the **Bird**) travel together to a target. On the way, the Dog makes standing jumps across gaps onto rough, lower ground that its own camera and LiDAR physically cannot see. The jump works because the two robots combine what each one sees into a single terrain map:
- the Dog sees the near edge;
- the Bird sees the far side and the landing.

Neither robot could make the jump alone.

It's built as a showcase that also holds up to research scrutiny. Everything runs in simulation, with the robots' limits and sensors matched to the real hardware.

## The scene

1. **Mission start.** The pair gets a GPS-style target coordinate. The Bird climbs for a quick survey, builds a coarse map, and picks a route.
2. **Travelling.** The Bird flies low beside the Dog, like a companion rather than a distant surveillance drone.
3. **A gap.** At a gap, the Bird scouts ahead, maps the far side and the landing, and decides whether the Dog can make it.
4. **Too far: refuse.** If the gap is too wide or too deep, the Bird refuses and leads the Dog along another route.
5. **Jumpable: jump.** If the Dog can make it, the Bird guides it to the take-off spot. The Dog's sensors map the near edge, the shared map is frozen, and the Dog makes a standing jump onto ground it has never seen.
6. **Mission end.** The pair reaches the target.

## How it works

| Area | Approach |
| --- | --- |
| Simulation | MuJoCo, for both robots and the world. Training and demo use the same physics |
| Learning | Walking and jump policies are trained with mjlab (MuJoCo Warp + PyTorch), starting from Unitree's `unitree_rl_mjlab`. Existing open-source policies are tested first at each stage, and we train our own only where they fall short |
| Middleware | ROS 2 Jazzy. C++ for the simulator, perception, and fusion; Python for planning and mission logic |
| Shared terrain map | Custom C++ `grid_map` fusion (`elevation_fusion_node`, combining Dog L1 LiDAR/depth + Bird stereo depth by inverse variance with Dog self-filtering and per-cell `source` layer; selected after the `elevation_mapping_cupy` Jazzy gate) |
| Localisation | The Bird tracks an AprilTag on the Dog's back for centimetre-level positioning; `robot_localization` filters the Dog's pose |
| Robots | **Go2 EDU** (joint limits and sensors match the real robot) and **Skydio X2** (sensors modelled on the real drone) |

**Rules that keep the results honest:**
- No robot reads the simulator's true positions or terrain at run time. The only exception is clearly labelled development runs in "oracle" mode, which never count as evidence.
- The simulated Go2 is never stronger than the real one.
- Every test world is checked automatically to confirm the Dog really can't see its landing.

## Progress

The work is built in stages that **each end in something you can show**, with the riskiest part (the jump itself) first. Early stages use clearly labelled *oracle* stand-ins (simulator ground truth in place of perception), so the full mission runs end to end from Stage 1. Each later stage swaps a stand-in for the real component. Evidence and the final video always run in real mode.

### Where we are now (Milestone 2 Complete — Stage 10 Active Bird Perception, Sim-to-Real Hardening & 3-Tier Textured `<hfield>` Canyon)

#### 1. Stage 10 Milestone 2 Finale — Sim-to-Real Perturbed `mode:=real` Showcase (`stage10_m2_showcase_canyon.xml`)
![Stage 10 mode:=real sim-to-real showcase (tilt canyon overview)](docs/media/2026-12-14_plan-12-milestone2-showcase/stage10_m2_sim2real.gif)
![Stage 10 mode:=real sim-to-real showcase (Go2 chase camera)](docs/media/2026-12-14_plan-12-milestone2-showcase/stage10_m2_chase.gif)

*Live ROS 2 Jazzy Milestone 2 finale (**full `mode:=real`, `sim2real_perturb:=true` (`20 ms` actuator delay + torque/friction DR), zero `/ground_truth/*` subscribers**) across continuous `4 cm` `<hfield>` desert canyon with `1 cm/px` 3-tier (`4→8→16 cm`) baked textures, active Bird viewpoint planning, `sim2real_parkour_v2_s42` (`95.0%` 3-seed IQM on `20 ms` delay vs `0%` baseline), and `sim2real_stepup_v1`: **Go2 EDU** (`MISSION_COMPLETE` in `80.26 s`, `0.477 m` err, `0-N`, `2,028 W`) and **Go2 X LiDAR-only** (`MISSION_COMPLETE`, `0.404 m` err, `0-N`, `2,214 W`, `0.99×` RTF). See the [Milestone 2 Evidence Report](docs/experiments/2026-12-14-milestone2-evidence-report.md) and [Stage 10 Media](docs/media/2026-12-14_plan-12-milestone2-showcase/README.md).*

#### 2. Continuous `4 cm` `<hfield>` Desert Canyon & Alpine Scree (`stage9_desert_hfield.xml`, `stage9_alpine_scree.xml`)
![Stage 9 mode:=real continuous 4 cm hfield Desert Canyon with 3-tier terrain textures](docs/media/2026-12-10_plan-11-stage9-biomes/stage9_desert_hfield_real.gif)
![Stage 9 mode:=real continuous 4 cm hfield Alpine Scree with 3-tier terrain textures](docs/media/2026-12-10_plan-11-stage9-biomes/stage9_alpine_scree_real.gif)

*Live ROS 2 Jazzy showcase (**full `mode:=real`, zero `/ground_truth/*` subscribers**) across continuous `4 cm` eroded binary `<hfield>` terrain with baked `1 cm/px` 3-tier (`4 cm → 8 cm → 16 cm`) rocky textures: Go2 EDU (`0.319 m` err, `0-N`, `1,913 W`) and Go2 X LiDAR-only (`0.537 m` err, `0-N`, `1,906 W`) in Desert Canyon, plus Go2 EDU in Alpine Scree (`0.464 m` err, `0-N`, `1,852 W`). See the [Stage 9 Evidence Report](docs/experiments/2026-12-10-plan-11-stage9-evidence.md) and [Stage 9 Media](docs/media/2026-12-10_plan-11-stage9-biomes/README.md).*

#### 2. Run-Up Hurdle (`0.90 m + 0.14 m`) & `+0.40 m` Rough Step-Up Finale (`stage7_runup_canyon.xml`)
![Stage 8a mode:=real showcase (tilt canyon overview): upright rough running, blind 0-N run-up jump over 0.90 m + 0.14 m occluder hurdle, and blind 0-N run-up step-up onto +0.40 m rough finale ledge](docs/media/2026-12-07_plan-10a-live-runup-showcase/stage8a_live_runup_tilt.gif)

*Live ROS 2 Jazzy showcase (**full `mode:=real`, zero `/ground_truth/*` subscribers, zero hardcoded terrain**): Skydio X2 surveys (`/bird/coarse_map`) and guides Unitree Go2 EDU (`run_v5` upright runner) through a blind **0-N run-up jump** over the `0.90 m + 0.14 m` occluder hurdle (`runup_clean_hurdle_v2`), then across the rough lower terrace and up onto the **`+0.40 m` rough finale ledge** (`runup_clean_stepup_v1`) to reach the GPS target (`MISSION_COMPLETE`, `0.083 m` err on Go2 EDU / `0.168 m` on Go2 X LiDAR-only, `had_failure_contact = false`, `2,264–2,579 W < 3,000 W`).*

#### 3. Multi-Route Canyon: Refusal, Detour, Drop-Down & Step-Up Finale (`stage6_rough_stepup_canyon.xml`, running + run-up jumps enabled)
![Stage 6 all-rough canyon regenerated with fast running and run-up jumps enabled: refuse Gap A, detour to Gap B, blind 0-N drop-down jump, and step-up onto Finale Ledge C](docs/media/2026-12-04_plan-8-stage6-stepup/stage6_stepup_runup_tilt.gif)

*Regenerated all-rough canyon scenario (**full `mode:=real`, `max_follow_vx = 1.0 m/s`, `enable_runup = true`, zero `/ground_truth/*` subscribers**): Bird surveys the canyon, refuses the oversized rough Gap A on Route A, detours Dog along Route B to Gap B, executes a blind 0-N drop-down jump onto the rough lower terrace, and leaps up onto Finale Ledge C to hit the GPS target (`MISSION_COMPLETE` in `76.72 s`, `0.442 m` err, `had_failure_contact = false`, `5.78 BW`, `2,746 W < 3,000 W`).*

*See the [Stage 8b Evidence Report](docs/experiments/2026-12-10-plan-10b-stage8b-evidence.md), [Stage 8a Evidence Report](docs/experiments/2026-12-07-plan-10a-stage8a-evidence.md), and [Stage 8a Media](docs/media/2026-12-07_plan-10a-live-runup-showcase/README.md). ([Stage 8a side view](docs/media/2026-12-07_plan-10a-live-runup-showcase/stage8a_live_runup_real.gif) · [Stage 6 original](docs/media/2026-12-04_plan-8-stage6-stepup/stage6_stepup_real.gif) · [Stage 5 showcase](docs/media/2026-12-03_plan-7-stage5-showcase/showcase_real.gif) · [Stage 4 mission](docs/media/2026-12-03_plan-6-stage4-mission/stage4_mission_real.gif) · [Stage 3 rough jump](docs/media/2026-12-01_plan-5-stage3-rough-jump/stage3_real_rough_jump.gif) · [Stage 2b flat fusion](docs/media/2026-11-30_plan-4b-stage2b-fusion/stage2b_fusion_real.gif) · [Stage 2a pose](docs/media/2026-11-30_plan-4a-stage2a-pose/stage2a_real_pose_demo.gif) · [Stage 1 ORACLE](docs/media/2026-11-30_plan-3-stage1-oracle/stage1_oracle_demo.gif))*

What is built and verified so far:
- **Plan 1 — Training foundations:** Built the isolated Python 3.11 `mjlab` (MuJoCo Warp) training stack outside ROS, locked real Go2 EDU actuator and joint limits in [`config/robots/go2_edu.yaml`](config/robots/go2_edu.yaml), implemented procedural gap-and-drop terrains with automatic landing-visibility checks, and benchmarked the off-the-shelf `parkour_mjlab` (PIE) baseline (max 0.30 m gap, with a run-up).
- **Plan 2 — Standing-jump policy & CPU–GPU parity:** Trained a symmetric Go2 standing-jump policy (`gap_v4`) across drop-down gaps (`0.10–1.00 m`) with strict 0-N zero trunk/knee contact, exported it to ONNX, and verified < 2 cm CPU-vs-Warp parity. **Measured jump envelope ([`config/jump_envelope.yaml`](config/jump_envelope.yaml)):** **0.60 m at 100%** across all four drops (`0.05–0.40 m`) and **0.70 m at 94%** (0.05 m drop) — see the [0.80 m jump clip](docs/media/2026-11-29_plan-2-gap-jump_4655dfb/gap_jump_side_0.80m.gif) and [40-cell envelope heatmap](docs/media/2026-11-29_plan-2-gap-jump_4655dfb/envelope_table.png).
- **Plan 3 — C++ MuJoCo simulator node, ROS 2 Jazzy plumbing & Bird companion flight:**
  - Tested PIE as a walker (`2/10` waypoint gate, `0/6` omnidirectional suite) and trained `DogBird-GO2-Walk` (`walk_v1`) with real DC-motor limits (**10/10** waypoint gate, `0.062 m` mean error, **6/6** omnidirectional suite, `0.15 ms/step`; [walk demo](docs/media/2026-11-30_plan-3-walk-v1/walk_v1_waypoint.gif)).
  - Built native ROS 2 Jazzy workspace (`ros2_ws/`): `dog_bird_interfaces` (`Jump.action`, `RouteDecision.msg`), `dog_bird_sim` (C++ `rclcpp_components` MuJoCo 3.11.0 + lockstep 50 Hz ONNX walk/jump runner + 200 Hz Skydio X2 PID + dedicated 15 Hz EGL camera thread), `dog_bird_planner` (`dog_commander`, `bird_flight`), and `dog_bird_bringup` (`oracle_dog_pose`, `oracle_map`, `gt_quarantine_guard`, `stage1_sim.launch.py`, `stage1.rviz`).
  - Verified full Stage 1 E2E ORACLE mission (`PASS`, `0` quarantine violations, `1.02×` RTF, `15.5 Hz` EGL cameras, `13/13` ROS tests + `15/15` training parity/config/walk tests).
- **Plan 4a (Stage 2a) — Sensors, visibility checker & real Dog pose estimation:**
  - Swapped `oracle_dog_pose` for real `apriltag_ros` (`tag36h11` ID 0 dorsal texture) + `dog_bird_perception` (`dog_leg_odom` Go2 FK/IMU with no foot-force dependency + capture-timestamped `bird_tag_pose`) + `robot_localization` (`ekf_node`, `smooth_lagged_data: true`).
  - Added decoupled 11 Hz Unitree L1 LiDAR (`/dog/lidar/points`), D435i noise + `enable_dog_depth` toggle (Go2 X compatibility), static sensor TFs from `mjModel`, `map -> bird/base_link` TF from `/bird/odom`, and automated `check_scene_visibility()`.
  - Verified live Stage 2a E2E (`oracle_dog_pose` OFF, `oracle_map` temporary): **PASS** (`0.017 m` take-off EKF err, `0.016 m` post-jump err, `12–15 Hz` AprilTag lock, `10.9 Hz` L1 LiDAR, 0-N contact, `1.00×` RTF, `24/24` ROS tests).
- **Plan 4b (Stage 2b) — Map fusion & full `mode:=real`:**
  - Evaluated `elevation_mapping_cupy` first ([gate report](docs/experiments/2026-11-30-elevation-mapping-cupy-gate.md): failed native Jazzy/CUDA/Python 3.12 criterion) and implemented the approved C++ `grid_map` fallback (`depth_to_points_node` + `elevation_fusion_node` with inverse-variance fusion, Dog OBB self-filter, per-cell `source` layer, and `/fusion/bird_delay_ms`).
  - Added Bird `SCOUT_LANDING`, `dog_commander` LiDAR accumulation & map-readiness gate, quarantine-clean `frozen_map_recorder` (`$DOGBIRD_DATA/real_maps/`), `stage2_real.launch.py`, and `stage2.rviz`.
  - Verified full `mode:=real` E2E (`0` `/ground_truth/*` subscribers, `gt_quarantine_guard` alive) on both **Go2 EDU** (`0.102 m` err, `1.65 cm` near / `1.16 cm` landing RMSE, `40 ms` delay, `1.26×` RTF) and **Go2 X LiDAR-only** (`0.060 m` err, `1.39 cm` near / `0.46 cm` landing RMSE, `40 ms` delay, `1.00×` RTF); `35/35` ROS tests PASS.
- **Plan 5 (Stage 3) — Rough landings, calibrated real-map synthesis & rough walker:**
  - Calibrated training-map synthesis (`config/map_synthesis_calibration.yaml`, `map_synthesis.py`) directly from 9 Stage 2 real `.npz` maps; ran the baseline gate ([report](docs/experiments/2026-11-30-plan-5-rough-baseline-gate.md): `gap_v4` dropped to `17.2%` / `2.2%` on `0.04` / `0.08 m` rough, PIE `0–5%`).
  - Added `rubble_patch_size = (1.8, 1.8)` (~5.5× fewer geoms) and `1e-6 m` cell-seam overlap; benchmarked `10 cm` vs `20 cm` VRAM (`20 cm` @ `2048` envs: `5.48 GB`, `45.8k steps/s`, 0 crashes).
  - Trained `rough_v4` (`0.055 cm` CPU–Warp parity) and updated [`config/jump_envelope.yaml`](config/jump_envelope.yaml) via a 105-cell × 50-trial 3D CPU MuJoCo sweep with calibrated map noise (`≥ 90%` up to `0.50 m` on flat & `0.02 m` rough; closed short-gap/deep-drop OOD cells). Trained `DogBird-GO2-Walk-Rough` (`walk_rough_v2`: `10/10` waypoint gate, `3/3` rough rubble/step traversal).
  - Generalised `dog_commander` & `bird_flight` for arbitrary jump headings and verified Stage 3 live `mode:=real` E2E (`0` GT subs) on `stage3_rough_gap_050.xml` for both **Go2 EDU** (`0.085 m` err, `1.19 cm` landing RMSE, `1.04×` RTF) and **Go2 X LiDAR-only** (`0.129 m` err, `0.94 cm` landing RMSE, `1.00×` RTF); `112/112` training + `36/36` ROS tests PASS.
- **Plan 6 (Stage 4) — Opening survey, envelope planner, refusals, routes & full mission:**
  - Extended `elevation_fusion_node` with `/fusion/anchor_center` recentering and `require_dog_self_filter` toggle so one C++ binary serves both the persistent `0.25 m` coarse survey map (`/bird/coarse_map`) and each gap-anchored `0.05 m` fine map (`/fused_map`).
  - Added `SURVEY` and `JUMP_VANTAGE` modes in `bird_flight`, `JumpEnvelope` (`config/jump_envelope.yaml`), cliff-smear-immune `GapAnalyzer`, coarse `route_planner`, `mission_manager` (`RouteDecision`, `active_route`, `decision_marker`), `stage4_mission.launch.py`, and `stage4.rviz`.
  - Verified full live `mode:=real` mission (`0` GT subs, zero hardcoded terrain) on **Go2 EDU** (`0.362 m` target err, 0-N contact, `0.99×` RTF), **Go2 X LiDAR-only** (`0.335 m` target err, 0-N contact, `0.99×` RTF), and **Infeasible** negative control (`MISSION_INFEASIBLE`, `0` jumps attempted); `50/50` ROS 2 + `84/84` training/visibility tests PASS.
- **Plan 7a & 7b (Stage 5) — Hardening, hardware-safety telemetry, statistical proof & showcase video:**
  - Instrumented Go2 hardware-safety telemetry (`peak_foot_grf_n`, `peak_foot_grf_bw`, `peak_torque_pct`, `peak_vel_pct`, `peak_power_w` vs `3000 W` ceiling) across C++ `PolicyRunner` and Python `sim2sim.py`, hardened anti-dilation cliff gating & Bird-only z-datum alignment, and built `eval_world_gen.py`.
  - Executed the complete Milestone 1 statistical proof ([evidence report](docs/experiments/2026-12-03-stage5-evidence-report.md)) strictly in `mode:=real`: **`81.0%`** Fused vs **`0.0%`** Bird-only / **`0.0%`** Dog-only / **`0.0%`** PIE (`N = 100` split batch), **`80.0%`** Go2 EDU (`N = 20`, `90%` 0-N) and **`60.0%`** Go2 X LiDAR-only (`N = 10`, `80%` 0-N) live E2E (`0/30` quarantine violations, `100%` `< 3000 W` peak power), `24`-cell live refusal curve, and recorded the polished `mode:=real` showcase video (`53/53` ROS 2 + `90/90` training/telemetry/visibility tests PASS).

- **Plan 8 (Stage 6) — Standing step-up ledge finale, all-rough terrain & shared canyon visuals:**
  - Ran the step-up baseline gate ([report](docs/experiments/2026-12-04-plan-8-step-up-baseline-gate.md): `rough_v4` `0/160`, PIE `30–50%` at `0.20 m`, `walk_rough_v2` `10/10` on rough plateaus). After two unified-MLP runs regressed drop-down performance, implemented dual-skill ONNX dispatch in C++ `PolicyRunner` (`rough_v4` untouched for drop-downs + dedicated `stepup_v2` for upward ledges, identical 596-float ABI, `< 2 cm` CPU–Warp parity on both).
  - Extended `JumpEnvelope`, `route_planner`, `gap_analyzer`, `mission_manager`, and `dog_commander` for negative-drop step-up ledges, pit-aware flush-riser width measurement, `0.42 m` step-up standoff, and multi-terrace z-datum alignment.
  - Built shared procedural desert canyon textures/lighting (`visual_assets.py`), all-rough Stage 6 scenes (`stage6_rough_stepup_canyon.xml`, `stage6_stepup_refusal_canyon.xml`), and verified live `mode:=real` E2E (`0` GT subs, `0.99×` RTF, 0-N contact) on **Go2 EDU** (`MISSION_COMPLETE`, `0.437 m` err, `2059 W`), **Go2 X LiDAR-only** (`MISSION_COMPLETE`, `0.425 m` err, `1876 W`), and **Step-Up Refusal control** (`+0.50 m` ledge refused, `MISSION_INFEASIBLE`, `0` step-up jumps attempted), plus 8-camera `1280×720 @ 30 fps` showcase reels.

| Stage | Plans | Demo at the end | Status |
| --- | --- | --- | --- |
| Design | | | ✅ Approved (2026-11-27) |
| 0. Jump first | 1. Training foundations · 2. Jump experiment | Go2 standing jumps onto lower platforms with real joint limits; first measured jump range | ✅ **Stage 0 done** (Go2 clears **0.60 m** at 100% across all drops and **0.70 m** at 94% in CPU MuJoCo under strict 0-N contact; <2 cm CPU–Warp parity) |
| 1. Both robots, wired up | 3. Simulator node, ROS, Bird companion flight | Bird follows the Dog; Dog walks and jumps using oracle map and pose; RViz | ✅ **Stage 1 done** (C++ MuJoCo 3.11 + ONNX walk/jump + 15 Hz EGL cameras + Bird PID + quarantine guard; live E2E ORACLE walk→freeze→0.50 m jump **PASS**, `0.073 m` err, `1.02×` RTF) |
| 2. Real eyes | 4a. Sensors & real Dog pose · 4b. Map fusion | Map built live from both robots, coloured by source; jump on the real map | ✅ **Stage 2 done** (full `mode:=real`, `0` GT subs; C++ `grid_map` fusion `< 1.7 cm` RMSE, `40 ms` Bird delay; Go2 EDU & Go2 X LiDAR-only E2E **PASS**, `35/35` ROS tests) |
| 3. Rough landings | 5. Full jump policy | Jumps onto rubble the Dog never saw | ✅ **Stage 3 done** (`rough_v4` calibrated on Stage 2 real maps, `0.055 cm` CPU–Warp parity; 3D `jump_envelope.yaml`; `walk_rough_v2`; live `mode:=real` rough E2E **PASS** on EDU & Go2 X, `112/112` training + `36/36` ROS tests) |
| 4. Real decisions | 6. Survey, planner, mission | Full mission: survey, refuse a gap, detour, jump, reach the target | ✅ **Stage 4 done** (dual-layer coarse + gap-anchored fine fusion, envelope refusal, safe detour, blind rough jump & GPS target in `mode:=real` **PASS** on EDU `0.362 m`, Go2 X `0.335 m`, and Infeasible `0` jumps; `50/50` ROS + `84/84` training/visibility tests) |
| 5. Proof | 7a. Hardening & telemetry · 7b. Evaluation & video | Evidence numbers and the polished video, in real mode | ✅ **Stage 5 / Milestone 1 done** (`81%` Fused vs `0%` Bird-only / `0%` Dog-only / `0%` PIE split `N=100`; `80%` EDU & `60%` Go2 X live `mode:=real` E2E `N=30`, `0/30` GT subs, `100% < 3000 W`; `24`-cell live refusal curve; showcase video; `53/53` ROS + `90/90` training/visibility tests) |
| 6. Step-up & rough canyon | 8. Step-up finale, all-rough terrain & canyon visuals | Textured all-rough canyon: refuse Gap A, drop-down jump Gap B, step-up jump onto elevated Finale Ledge C in `mode:=real` | ✅ **Stage 6 done** (`rough_v4` + `stepup_v2` dual-skill ONNX dispatch, `< 2 cm` parity; live `mode:=real` **PASS** on EDU `0.437 m`, Go2 X `0.425 m`, & `+0.50 m` refusal control `0` step-ups, `0-N` contact, `< 2100 W`, `0.99×` RTF; 8-cam HD reels) |
| 7. Run-up parkour & recovery | [Plan 9](docs/plans/2026-12-05-plan-9-runup-parkour-and-recovery.md) | Run-up blind jumps (`0.90 m + 0.14 m` hurdle, `1.00 m` drop, `+0.35 m` ledge), `1.44 m/s` rough running & autonomous fall recovery | ✅ **Stage 7 done** (`recover_v2` `100%` `< 2,300 W`, `runup_v2` `100%` 0-N, `run_v4` `1.44 m/s`; 5-policy C++ `PolicyRunner`; live `mode:=real` **PASS** on EDU `0.155 m` & Go2 X `0.374 m`, `0-N`, `0` GT subs; `145/145` training + `67/67` ROS 2 tests PASS; [evidence](docs/experiments/2026-12-07-plan-9-stage7-evidence.md)) |
| 8a. Live run-up showcase | [Plan 10a](docs/plans/2026-12-07-plan-10a-live-runup-showcase.md) | Upright rough running (`run_v5`) + live `mode:=real` 0-N blind run-up hurdle (`0.90 m + 0.14 m`) & `+0.40 m` rough step-up finale, 8-cam 720p@30fps reels | ✅ **Stage 8a done** (`runup_clean_hurdle_v2` & `runup_clean_stepup_v1` `10/10` 0-N CPU; 6-policy C++ `PolicyRunner`; live `mode:=real` **PASS** on EDU `0.083 m` `2,264 W` & Go2 X `0.168 m` `2,579 W`, `0-N`, `0` GT subs; `71/71` ROS 2 + `113/113` training tests; [evidence](docs/experiments/2026-12-07-plan-10a-stage8a-evidence.md)) |
| 8b. Unified CNN+GRU & Go2 X | [Plan 10b](docs/plans/2026-12-05-plan-10-unified-rma-and-go2x.md) | `2.05 MB` 2D Height-Map CNN+GRU (Multi-Teacher DAgger + Asymmetric RMA), C++ stateful GRU `PolicyRunner`, energy-aware routing & Go2 X EKF/LiDAR tuning | ✅ **Stage 8b done** (`unified_parkour_v3` `0% → 57.5%` on raw `unc=1.0`, `50% → 62.5%` on `go2x_lidar`, **`97.2%`** 4-ft hold, `< 1.5 ms/step` C++ GRU; energy-aware routing; live `mode:=real` Go2 X PASS; `77/77` ROS 2 + `119/119` training tests; [evidence](docs/experiments/2026-12-10-plan-10b-stage8b-evidence.md)) |
| 9. Continuous `4 cm` `<hfield>` biomes & Blender replay | [Plan 11](docs/plans/2026-12-05-plan-11-continuous-biomes-and-blender.md) | `4 cm` continuous binary `<hfield>` terrain across 3 sculpted biomes + offline Blender 4.0.2 EEVEE replay of `render_trace.bin` | ✅ **Stage 9 done** (`0.0 mm` `.bin` `<hfield>`s; live `mode:=real` **PASS** on `desert_edu` `0.319 m` `1,913 W`, `desert_go2x` `0.537 m` `1,906 W`, `alpine_edu` `0.464 m` `1,852 W`, `0-N`, `0` GT subs; Blender 4.0.2 EEVEE reels; `79/79` ROS 2 + `137/137` training tests; [evidence](docs/experiments/2026-12-10-plan-11-stage9-evidence.md)) |
| 10. Milestone 2 finale | [Plan 12](docs/plans/2026-12-05-plan-12-active-bird-chained-parkour-sim2real.md) | Active Bird viewpoint planning, AprilTag occlusion recovery, banked/chained parkour, sim-to-real DR (`20 ms` delay, torque/friction) & `$0.00/mo` cloud teardown | ✅ **Stage 10 / Milestone 2 done** (`95.0%` 3-seed IQM on `20 ms` delay vs `0%` baseline, `< 2.0 cm` parity; live `mode:=real` `sim2real_perturb:=true` **PASS** on EDU `0.477 m` `2,028 W` & Go2 X `0.404 m` `2,214 W`, `0-N`, `0` GT subs; 8-cam MuJoCo EGL reels; RunPod verified `$0.00/mo`; `87/87` ROS 2 + `129` non-GPU + `3/3` GPU parity tests; [evidence](docs/experiments/2026-12-14-milestone2-evidence-report.md)) |

**Out of scope for now:** vision-language models (too heavy for the local PC), PX4 flight software, and real hardware.

## Documentation

- **[Project, Learning & ROS 2 Architecture Guide](docs/architecture-and-learning-guide.md):** end-to-end walkthrough of how the project works, how the RL policies were trained, and the live ROS 2 Jazzy node/topic architecture.
- **[Delivery stages](docs/specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md):** the build order, oracle stand-ins, and risk reduction.
- **[Design](docs/specs/2026-11-27-bird-guided-blind-jump/README.md):** the full approved design, split into topic files. It covers the decisions and the alternatives rejected, the sensors checked against the real robots, related work, and hardware.
- **[Plan 1](docs/plans/2026-11-27-plan-1-training-foundations.md)** & **[Plan 1 lessons](docs/lessons/2026-11-27-plan-1-training-foundations.md)**
- **[Plan 2](docs/plans/2026-11-28-plan-2-jump-experiment.md)** & **[Plan 2 lessons](docs/lessons/2026-11-29-plan-2-jump-experiment.md)**
- **[Plan 3](docs/plans/2026-11-30-plan-3-sim-ros-bird.md)** & **[Plan 3 lessons](docs/lessons/2026-11-30-plan-3-sim-ros-bird.md)**
- **[Plan 4a](docs/plans/2026-11-30-plan-4a-sensors-dog-pose.md)** & **[Plan 4a lessons](docs/lessons/2026-11-30-plan-4a-sensors-dog-pose.md)**
- **[Plan 4b](docs/plans/2026-11-30-plan-4b-map-fusion-real-mode.md)** & **[Plan 4b lessons](docs/lessons/2026-11-30-plan-4b-map-fusion-real-mode.md)**
- **[Plan 5](docs/plans/2026-11-30-plan-5-rough-landings.md)** & **[Plan 5 lessons](docs/lessons/2026-12-01-plan-5-rough-landings.md)**
- **[Plan 6](docs/plans/2026-12-03-plan-6-survey-planner-mission.md)** & **[Plan 6 lessons](docs/lessons/2026-12-03-plan-6-survey-planner-mission.md)**
- **[Plan 7a](docs/plans/2026-12-03-plan-7a-hardening-telemetry-gate.md)** & **[Plan 7a lessons](docs/lessons/2026-12-03-plan-7a-hardening-telemetry-gate.md)**
- **[Plan 7b](docs/plans/2026-12-03-plan-7b-eval-suite-showcase.md)**, **[Plan 7b lessons](docs/lessons/2026-12-03-plan-7b-eval-suite-showcase.md)** & **[Stage 5 Milestone 1 Evidence Report](docs/experiments/2026-12-03-stage5-evidence-report.md)**
- **[Plan 8](docs/plans/2026-12-04-plan-8-step-up-rough-canyon.md)**, **[Plan 8 lessons](docs/lessons/2026-12-04-plan-8-step-up-rough-canyon.md)** & **[Stage 6 Evidence Report](docs/experiments/2026-12-04-plan-8-stage6-evidence.md)**
- **[Plan 9](docs/plans/2026-12-05-plan-9-runup-parkour-and-recovery.md)**, **[Plan 9 lessons](docs/lessons/2026-12-07-plan-9-runup-parkour-recovery.md)**, **[Stage 7 Evidence Report](docs/experiments/2026-12-07-plan-9-stage7-evidence.md)** & **[Stage 7 Media](docs/media/2026-12-07_plan-9-stage7-runup/README.md)**
- **[Plan 10a](docs/plans/2026-12-07-plan-10a-live-runup-showcase.md)**, **[Plan 10a lessons](docs/lessons/2026-12-07-plan-10a-live-runup-showcase.md)**, **[Stage 8a Evidence Report](docs/experiments/2026-12-07-plan-10a-stage8a-evidence.md)** & **[Stage 8a Media](docs/media/2026-12-07_plan-10a-live-runup-showcase/README.md)**
- **[Plan 10b](docs/plans/2026-12-05-plan-10-unified-rma-and-go2x.md)**, **[Plan 10b lessons](docs/lessons/2026-12-10-plan-10b-unified-rma-go2x.md)** & **[Stage 8b Evidence Report](docs/experiments/2026-12-10-plan-10b-stage8b-evidence.md)**
- **[Plan 11](docs/plans/2026-12-05-plan-11-continuous-biomes-and-blender.md)**, **[Plan 11 lessons](docs/lessons/2026-12-10-plan-11-continuous-biomes-blender.md)**, **[Stage 9 Evidence Report](docs/experiments/2026-12-10-plan-11-stage9-evidence.md)** & **[Stage 9 Media](docs/media/2026-12-10_plan-11-stage9-biomes/README.md)**

## Running Stage 6 (`mode:=real`, all-rough canyon with drop-down & step-up finale)

```bash
# 1. Install pinned MuJoCo 3.11.0 + ONNX Runtime 1.22.0 C++ SDKs (outside git)
./scripts/install_cpp_deps.sh

# 2. Build the ROS 2 Jazzy workspace
source /opt/ros/jazzy/setup.bash
cd ros2_ws && colcon build && source install/setup.bash

# 3. Launch Stage 6 all-rough step-up canyon in mode:=real (Go2 EDU + RViz)
ros2 launch dog_bird_bringup stage6_rough_stepup.launch.py mode:=real rviz:=true

# Or Go2 X LiDAR-only mode (depth camera disabled):
ros2 launch dog_bird_bringup stage6_rough_stepup.launch.py mode:=real enable_dog_depth:=false rviz:=true
```

## Requirements

- Ubuntu 24.04-based Linux (developed on Pop!_OS 24.04), with ROS 2 Jazzy installed natively.
- An NVIDIA GPU. Developed on an RTX 3080 (10 GB).
- Training runs in its own Python 3.11 environment (uv), kept separate from ROS.

Training setup, test commands, and measured results: [training/README.md](training/README.md). Run instructions for the full stack will be added as later plans complete.
