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
| Shared terrain map | `elevation_mapping_cupy`, combining the Dog's LiDAR and depth camera with the Bird's cameras |
| Localisation | The Bird tracks an AprilTag on the Dog's back for centimetre-level positioning; `robot_localization` filters the Dog's pose |
| Robots | **Go2 EDU** (joint limits and sensors match the real robot) and **Skydio X2** (sensors modelled on the real drone) |

**Rules that keep the results honest:**
- No robot reads the simulator's true positions or terrain at run time. The only exception is clearly labelled development runs in "oracle" mode, which never count as evidence.
- The simulated Go2 is never stronger than the real one.
- Every test world is checked automatically to confirm the Dog really can't see its landing.

## Progress

The work is built in stages that **each end in something you can show**, with the riskiest part (the jump itself) first. Early stages use clearly labelled *oracle* stand-ins (simulator ground truth in place of perception), so the full mission runs end to end from Stage 1. Each later stage swaps a stand-in for the real component. Evidence and the final video always run in real mode.

### Where we are now (Stage 2a complete — real Dog pose + live L1 LiDAR)

![Stage 2a demo: Bird RGB with live AprilTag lock, Dog front RGB, and top-down L1 LiDAR + real EKF trajectory during 0.50 m jump](docs/media/2026-11-30_plan-4a-stage2a-pose/stage2a_real_pose_demo.gif)

*Stage 2a live ROS 2 Jazzy demo (**real AprilTag + leg/IMU EKF Dog pose**, temporary `oracle_map` until Plan 4b): Skydio X2 locks onto Go2's dorsal `tag36h11` ID 0 plate (`12–15 Hz`) while `robot_localization` fuses lagged tag sightings with Go2 FK+IMU odometry to **`1.7 cm`** take-off error (`1.6 cm` post-jump). Go2 walks 1.5 m on real `/dog/odom`, streams 11 Hz Unitree L1 LiDAR, and clears the 0.50 m / 0.15 m gap with 0 trunk/knee contact (`1.00×` RTF). ([Stage 1 ORACLE demo](docs/media/2026-11-30_plan-3-stage1-oracle/stage1_oracle_demo.gif))*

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
- **Next up (Stage 2b / Plan 4b):** `elevation_mapping_cupy` gate (with custom `grid_map` fallback), real multi-robot map fusion (`source` layer + Dog self-filter), real-map recording for Plan 5, and full `mode:=real` E2E.

| Stage | Plans | Demo at the end | Status |
| --- | --- | --- | --- |
| Design | | | ✅ Approved (2026-11-27) |
| 0. Jump first | 1. Training foundations · 2. Jump experiment | Go2 standing jumps onto lower platforms with real joint limits; first measured jump range | ✅ **Stage 0 done** (Go2 clears **0.60 m** at 100% across all drops and **0.70 m** at 94% in CPU MuJoCo under strict 0-N contact; <2 cm CPU–Warp parity) |
| 1. Both robots, wired up | 3. Simulator node, ROS, Bird companion flight | Bird follows the Dog; Dog walks and jumps using oracle map and pose; RViz | ✅ **Stage 1 done** (C++ MuJoCo 3.11 + ONNX walk/jump + 15 Hz EGL cameras + Bird PID + quarantine guard; live E2E ORACLE walk→freeze→0.50 m jump **PASS**, `0.073 m` err, `1.02×` RTF) |
| 2. Real eyes | 4a. Sensors & real Dog pose · 4b. Map fusion | Map built live from both robots, coloured by source; jump on the real map | 🚧 **Plan 4a done** (real AprilTag + leg/IMU EKF `0.017 m` err, 11 Hz L1 LiDAR, static TFs, `24/24` ROS tests); **Plan 4b next** |
| 3. Rough landings | 5. Full jump policy | Jumps onto rubble the Dog never saw | ⏳ |
| 4. Real decisions | 6. Survey, planner, mission | Full mission: survey, refuse a gap, detour, jump, reach the target | ⏳ |
| 5. Proof | 7. Evaluation and video | Evidence numbers and the polished video, in real mode | ⏳ |

**After this milestone:** running jumps, which are the next milestone. Two stretch goals: an upward jump finale onto a higher ledge, and more personality in the Bird's flying.

**Out of scope for now:** vision-language models (too heavy for the current PC), PX4 flight software, and real hardware. Renting cloud GPUs to speed up training is a possible later decision.

## Documentation

- **[Delivery stages](docs/specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md):** the build order, oracle stand-ins, and risk reduction.
- **[Design](docs/specs/2026-11-27-bird-guided-blind-jump/README.md):** the full approved design, split into topic files. It covers the decisions and the alternatives rejected, the sensors checked against the real robots, related work, and hardware.
- **[Plan 1](docs/plans/2026-11-27-plan-1-training-foundations.md)** & **[Plan 1 lessons](docs/lessons/2026-11-27-plan-1-training-foundations.md)**
- **[Plan 2](docs/plans/2026-11-28-plan-2-jump-experiment.md)** & **[Plan 2 lessons](docs/lessons/2026-11-29-plan-2-jump-experiment.md)**
- **[Plan 3](docs/plans/2026-11-30-plan-3-sim-ros-bird.md)** & **[Plan 3 lessons](docs/lessons/2026-11-30-plan-3-sim-ros-bird.md)**
- **[Plan 4a](docs/plans/2026-11-30-plan-4a-sensors-dog-pose.md)** & **[Plan 4a lessons](docs/lessons/2026-11-30-plan-4a-sensors-dog-pose.md)**

## Running Stage 1 (ORACLE mode)

```bash
# 1. Install pinned MuJoCo 3.11.0 + ONNX Runtime 1.22.0 C++ SDKs (outside git)
./scripts/install_cpp_deps.sh

# 2. Build the ROS 2 Jazzy workspace
source /opt/ros/jazzy/setup.bash
cd ros2_ws && colcon build && source install/setup.bash

# 3. Launch Stage 1 simulator + Bird companion + RViz (ORACLE mode)
ros2 launch dog_bird_bringup stage1_sim.launch.py mode:=oracle rviz:=true

# Or launch Stage 2a (real AprilTag + leg/IMU EKF Dog pose, temporary oracle_map)
ros2 launch dog_bird_bringup stage2a_pose.launch.py rviz:=true
```

## Requirements

- Ubuntu 24.04-based Linux (developed on Pop!_OS 24.04), with ROS 2 Jazzy installed natively.
- An NVIDIA GPU. Developed on an RTX 3080 (10 GB).
- Training runs in its own Python 3.11 environment (uv), kept separate from ROS.

Training setup, test commands, and measured results: [training/README.md](training/README.md). Run instructions for the full stack will be added as later plans complete.
