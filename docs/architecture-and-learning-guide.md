# Dog & Bird: Project, Learning Pipeline & ROS 2 Architecture Guide

This document explains **what Dog & Bird is**, **how we trained the RL policies**, and **how the current ROS 2 Jazzy runtime architecture works** as of Milestone 1 completion (`main @ 81ca53e`).

---

## 1. Project Overview

**Dog & Bird** is a simulated cooperative air–ground robot team:
- **Dog:** a **Unitree Go2 EDU** quadruped (also tested in **Go2 X LiDAR-only** mode with its front depth camera disabled).
- **Bird:** a low-flying **Skydio X2** companion quadrotor.

### Core Problem & Claim
The pair is given only a **GPS-style target coordinate** and a small set of authored **candidate route waypoints**. **All terrain heights and gap geometries are unknown at spawn.** Along the way, the Dog must make **standing jumps** across drop-down gaps onto **uneven rubble landings that its own sensors cannot see**:
- **Dog's sensors** (Unitree L1 3D LiDAR + Intel RealSense D435i) accurately map the **near take-off ledge and cliff edge**, but cannot see down onto the sunken landing.
- **Bird's sensors** (downward-angled stereo depth + RGB gimbal camera) fly ahead to scout the **far side and rough landing surface**, and track a dorsal **AprilTag (`tag36h11` ID 0)** on the Dog's back for centimetre-level pose alignment.
- Both views are fused into a **single shared height map** (`/fused_map`). Neither robot can make the jump alone (proven in Stage 5: **81% Fused** vs. **0% Bird-only** and **0% Dog-only** across 100 randomized worlds).
- If a gap exceeds the Dog's measured physical envelope (`config/jump_envelope.yaml`), the Bird **refuses** the gap and switches the team onto an alternate route.

### Non-Negotiable Realism & Honesty Rules
1. **Real hardware limits:** Go2 actuator torque (`23.5 / 23.5 / 45 N·m` for hip/thigh/knee), velocity (`30.1 / 30.1 / 15.70 rad/s`), URDF joint ranges (`thigh_front` and `thigh_rear` differ), and `3000 W` working power ceiling are locked in [`config/robots/go2_edu.yaml`](../config/robots/go2_edu.yaml) and enforced by unit tests.
2. **Zero ground truth at runtime:** True simulator poses/terrain exist only under `/ground_truth/*` for evaluation. `gt_quarantine_guard` mechanically aborts any `mode:=real` launch if any runtime node subscribes to `/ground_truth/*`. (Only the Bird's own `/bird/odom` uses ground truth plus simulated VIO drift noise by design.)
3. **Test existing baselines first:** At every stage, off-the-shelf candidates (`parkour_mjlab` PIE policy, `elevation_mapping_cupy`) were benchmarked against written pass criteria before training or building custom replacements.
4. **CPU–GPU physics parity:** Training runs on **MuJoCo Warp (GPU)** while the live ROS 2 demo runs on **CPU MuJoCo 3.11.0**. Automated parity tests enforce **< 2 cm** trajectory agreement (`0.055 cm` measured on live rough jumps).

---

## 2. How We Did the Learning (`training/`)

### 2.1 Environment & Physics Stack
- **Isolated Python 3.11 `uv` environment** (`training/.venv`), completely decoupled from ROS 2 Jazzy (Python 3.12).
- **The only bridge between training and ROS 2 is the exported `.onnx` policy file.**
- **Pinned stack** (via `unitree_rl_mjlab` submodule): `mjlab 1.6.0`, `MuJoCo 3.11.0`, `MuJoCo Warp 3.11.0`, `RSL-RL 5.4.2`, `PyTorch 2.9.1+cu128` running on a single **RTX 3080 (10 GB)**.
- **Real DC-motor actuator model (`DcMotorActuator`):** Torque is clipped by both stall torque and linear speed–torque droop (`τ_max(ω) = τ_sat (1 - ω / ω_max)`), replicated identically in Python (`sim2sim.py`) and C++ (`policy_runner.cpp`).

### 2.2 Training Pipeline Overview

```mermaid
flowchart LR
  subgraph BASE["1. Off-the-Shelf Gate"]
    PIE["parkour_mjlab PIE<br/>Max 0.30 m gap (run-up)<br/>Walk gate: 2/10 FAIL"]
  end

  subgraph WALK["2. Walking Policies (PPO, 47-float obs)"]
    W1["DogBird-GO2-Walk (walk_v1)<br/>Flat + standing stops<br/>10/10 waypoint, 6/6 omni"]
    W2["DogBird-GO2-Walk-Rough (walk_rough_v2)<br/>4–8 cm rubble + steps<br/>10/10 waypoint, 3/3 rough"]
    W1 --> W2
  end

  subgraph JUMP["3. Staged Standing-Jump Curriculum (PPO + Symmetry, 596-float obs)"]
    S1["Stage A: JumpVertical<br/>Flat ground, vertical leap"]
    S2["Stage B: JumpDistance<br/>Flat ground, virtual gap 0–1.5 m"]
    S3["Stage C: StandJump (gap_v4)<br/>Drop-down gaps 0.1–1.0 m<br/>Strict 0-N knee/trunk contact<br/>0.60 m @ 100%, 0.70 m @ 94%"]
    S4["Stage D: StandJump-Rough (rough_v4)<br/>20 cm uneven rubble + calibrated<br/>real-map noise (map_synthesis.py)"]
    S1 --> S2 --> S3 --> S4
  end

  subgraph DEPLOY["4. Verification & Deployment"]
    PAR["CPU vs Warp Parity<br/>0.055 cm (< 2 cm gate)"]
    ENV["3D Envelope Sweep<br/>105 cells × 50 trials<br/>config/jump_envelope.yaml"]
    ONNX["Exported ONNX Policies<br/>walk_v1.onnx + rough_v4.onnx<br/>-> C++ PolicyRunner (50 Hz)"]
    S4 --> PAR --> ENV --> ONNX
    W1 --> ONNX
  end
```

### 2.3 Walking Policies (`walk.py`)
- **Why we trained our own:** The off-the-shelf `parkour_mjlab` PIE policy failed Plan 3's Task 1 walking gate (`2/10` waypoint accuracy, `0/6` omnidirectional navigation).
- **Observation space (47 floats, proprioceptive only):**
  - `base_ang_vel` (3), `projected_gravity` (3), velocity `command` `[vx, vy, wz]` (3), gait `phase` (2), `joint_pos_rel` (12), `joint_vel` (12), `last_action` (12).
- **Action space:** 12 joint position targets (`q_target = q_default + action_scale * action`) at **50 Hz** (`dt = 0.005 s`, `decimation = 4` physics substeps).
- **Key detail:** `rel_standing_envs = 0.15` trains clean zero-velocity stops so the Dog halts stably right at the cliff take-off pose (`0.025 m/s` hold error).
- **Result:** `walk_v1` passed `10/10` waypoint (`0.062 m` mean error) and `6/6` omnidirectional nav; `walk_rough_v2` extended this to `4–8 cm` uneven rubble and steps.

### 2.4 Standing-Jump Policy (`stand_jump.py` → `gap_v4` → `rough_v4`)
Training a standing gap jump from scratch directly on gaps stalls easily (the robot learns to stand still to avoid falling into the pit). We solved this with **four key techniques**:

1. **Staged warm-start curriculum (same 596-float ABI throughout):**
   - `DogBird-GO2-JumpVertical`: learn explosive vertical take-off and clean landing on flat ground.
   - `DogBird-GO2-JumpDistance`: broad-jump across a virtual gap (`0.0–1.5 m`) on flat ground with no pit penalty yet.
   - `DogBird-GO2-StandJump` (`gap_v4`, Plan 2): real drop-down gaps (`0.10–1.00 m` wide, `0.05–0.40 m` drop) with **strict 0-N failure termination** (`is_failure_contact_geom`: any trunk, hip, thigh, or upper-calf contact fails the episode). Achieved **0.60 m at 100%** across all drops and **0.70 m at 94%**.
   - `DogBird-GO2-StandJump-Rough` (`rough_v4`, Plan 5): warm-started on uneven `20 cm` rubble boxes (`rubble_patch_size = (1.8, 1.8)` + `1e-6 m` cell-seam overlap for Warp ray-cast stability) **with calibrated real-map noise injected**.

2. **596-float Actor Observation Vector (exact ABI shared with C++ `PolicyRunner`):**
   | Slice | Dim | Content |
   | --- | ---: | --- |
   | Proprioception | 3 | Base angular velocity (IMU) |
   | Gravity | 3 | Projected gravity vector in base frame |
   | Jump command | 4 | `[go, target_dx_body, target_dy_body, target_dyaw_body]` (`go = 0` during 0.5 s hold, then `1`) |
   | Joints & action | 36 | `q_rel` (12) + `qd` (12) + `last_action` (12) |
   | Height grid | 275 | `25 × 11` local grid (`scan_center` `0.7 m` ahead of `base_link`, covering `0.5 m` behind to `1.9 m` ahead), normalized `(z_scan - elev) / 5.0` (`1.0` = missing/pit) |
   | Uncertainty grid | 275 | Matching `25 × 11` per-cell `clamp(sqrt(variance), 0.0, 1.0)` (`1.0` = unknown/missing) |
   | **Total** | **596** | **Float32 actor input** |

3. **Left–Right Mirror Symmetry (`symmetry.py`):**
   - Both **data augmentation** and **mirror loss (`mirror_loss_coeff = 1.0`)** flip `y`, roll/yaw, left↔right legs, and the `25 × 11` height/uncertainty grids, doubling sample efficiency and eliminating asymmetric jump drift.

4. **Real-Map Calibration (`map_synthesis.py` + `config/map_synthesis_calibration.yaml`):**
   - Before Plan 5 training, we recorded **9 real Stage 2 fused maps** (`$DOGBIRD_DATA/real_maps/*.npz`) during live `mode:=real` runs and measured their real sensor errors against ground truth (`dog_sigma = 0.0625 m`, `bird_sigma = 0.008 m`, cliff-edge smearing `-0.122 ± 0.210 m`, pose-freeze jitter `±3 cm xy`, `±1.5 cm z`).
   - `apply_fused_map_synthesis()` injects these exact real-world artifacts (Gaussian noise, cliff smearing, variance values, and random dropout holes `(1.0, 1.0)`) during GPU training so `rough_v4` transfers cleanly to live ROS 2 fusion without sim-to-real map collapse (**81.0% split** vs. **80.0% live `mode:=real` Go2 EDU**).

5. **GPU Memory & Stability Engineering (RTX 3080, 10 GB):**
   - Setting `nconmax = 24`, `njmax = 300`, `ccd_iterations = 50`, and `20 cm` rubble patches (`rubble_patch_size = (1.8, 1.8)`) enabled **4096 envs** on flat gaps (`~90–160k steps/s`) and **2048 envs** on rough landings (`5.48 GB` peak, `45.8k steps/s`, `0` Warp crashes).

---

## 3. Current ROS 2 Jazzy Architecture (`ros2_ws/`)

The ROS 2 workspace is native **ROS 2 Jazzy** (no Docker), split into **5 packages**, running strictly with `use_sim_time: true` driven by `/clock` from the simulator node.

### 3.1 Package Breakdown

| Package | Language | Responsibility |
| --- | --- | --- |
| `dog_bird_interfaces` | IDL | Custom interfaces only: `action/Jump.action` and `msg/RouteDecision.msg`. Everything else uses standard ROS 2 / `grid_map_msgs`. |
| `dog_bird_sim` | C++ | `mujoco_sim_node`: 200 Hz MuJoCo 3.11.0 physics, in-process 50 Hz ONNX Runtime 1.22.0 `PolicyRunner` (walk + jump + DC-motor torque + `SafetyTelemetry`), 200 Hz Skydio X2 PID (`bird_controller`), decoupled 15 Hz EGL camera thread (`egl_renderer`), decoupled 11 Hz Unitree L1 LiDAR (`lidar_l1`), static sensor TFs, optional offline `eval_summary_path` & `render_trace_path`. |
| `dog_bird_perception` | C++ | `dog_leg_odom_node` (Go2 FK + IMU velocity without foot-force sensors), `bird_tag_pose_node` (AprilTag 3D pose at image capture timestamp), `depth_to_points_node` (Bird & Dog depth → `PointCloud2`), and `elevation_fusion_node` (reused for both Layer 1 coarse survey map and Layer 2 gap-anchored fine fused map). |
| `dog_bird_planner` | Python | `mission_manager` (top-level state machine), `route_planner` (coarse route ranking), `gap_analyzer` (cliff-smear-immune gap width/drop/foothold extraction), `envelope` (`config/jump_envelope.yaml` evaluator), `dog_commander` (walk/stop/z-datum alignment/AprilTag re-lock/Jump action client), and `bird_flight` (companion escort, aerial survey, gap scout, jump vantage). |
| `dog_bird_bringup` | Python | Launch files (`stage1_sim` → `stage4_mission.launch.py`), RViz configs, `gt_quarantine_guard`, `frozen_map_recorder`, `oracle_*` dev stand-ins, E2E verification scripts, Stage 5 batch evaluator, and showcase video/reel recorders. |

### 3.2 Live `mode:=real` Node & Topic Graph (`stage4_mission.launch.py`)

```mermaid
flowchart TB
  subgraph SIM["dog_bird_sim (C++ Single Process, Multi-Threaded)"]
    MJ["mujoco_sim_node<br/>200 Hz Physics + 50 Hz ONNX PolicyRunner<br/>+ 200 Hz Bird PID + 15 Hz EGL + 11 Hz L1 LiDAR"]
  end

  subgraph POSE["Real Pose Estimation (C++ / ROS 2)"]
    AT["apriltag_ros<br/>tag36h11 ID 0"]
    BTP["bird_tag_pose_node<br/>capture-timestamped"]
    LEG["dog_leg_odom_node<br/>Go2 FK + IMU"]
    EKF["robot_localization ekf_node<br/>smooth_lagged_data: true"]
    MJ -- "/bird/camera/image_raw" --> AT -- "/bird/apriltag/detections" --> BTP
    MJ -- "/dog/joint_states + /dog/imu" --> LEG
    BTP -- "/bird/dog_pose_est" --> EKF
    LEG -- "/dog/leg_odom" --> EKF
    MJ -- "/dog/imu" --> EKF
  end

  subgraph MAP["Two-Layer Elevation Fusion (C++ grid_map)"]
    BD2P["bird_depth_to_points<br/>(stride 3, 0.3–10 m)"]
    DD2P["dog_depth_to_points<br/>(Go2 EDU only; OFF on Go2 X)"]
    COARSE["coarse_elevation_fusion<br/>0.25 m, 16×14 m, Bird-only"]
    FINE["elevation_fusion<br/>0.05 m, 6×6 m, gap-anchored<br/>Dog OBB self-filter + anti-dilation gate"]
    MJ -- "/bird/camera/depth/image_raw" --> BD2P -- "/bird/depth/points" --> COARSE
    BD2P -- "/bird/depth/points" --> FINE
    MJ -- "/dog/lidar/points (11 Hz)" --> FINE
    MJ -- "/dog/camera/depth/image_raw" --> DD2P -- "/dog/depth/points" --> FINE
  end

  subgraph PLAN["Planning, Mission & Control (Python)"]
    MM["mission_manager<br/>route_planner + GapAnalyzer + JumpEnvelope"]
    BF["bird_flight<br/>SURVEY / FOLLOW / SCOUT / JUMP_VANTAGE"]
    DC["dog_commander<br/>waypoint walk + z-align + map freeze"]
    COARSE -- "/bird/coarse_map" --> MM
    FINE -- "/fused_map" --> MM
    FINE -- "/fused_map" --> DC
    EKF -- "/dog/odom" --> MM & BF & DC
    MJ -- "/bird/odom (noisy)" --> MM & BF & DC
    MM -- "/fusion/anchor_center" --> FINE
    MM -- "/bird/mode + target" --> BF -- "/bird/cmd_pose" --> MJ
    MM -- "walk/jump goals" --> DC
    DC -- "/dog/cmd_vel + /dog/jump_map + Jump.action" --> MJ
  end

  GUARD["gt_quarantine_guard<br/>Enforces 0 /ground_truth/* runtime subs"] -.-> SIM & POSE & MAP & PLAN
```

### 3.3 Key Architectural Design Highlights

1. **In-process ONNX `PolicyRunner` inside `mujoco_sim_node`:**
   - Running the 50 Hz walk/jump ONNX policies *inside* the simulator's physics loop guarantees lockstep `dt = 0.005 s × 4` substeps with zero DDS latency jitter and exact parity with `sim2sim.py`.
   - `PolicyRunner` also tracks real-time **Go2 hardware-safety telemetry** (`peak_foot_grf_n`, `peak_foot_grf_bw`, `peak_torque_pct`, `peak_vel_pct`, `peak_power_w`) and writes `eval_summary.json` on shutdown.

2. **Decoupled Sensor Threads:**
   - `egl_renderer` (15 Hz, 4 cameras: Bird RGB/depth, Dog RGB/depth) and `lidar_l1` (11 Hz, ~1,612 pts/scan) snapshot `mjData` asynchronously off the 200 Hz physics thread, keeping the live ROS 2 stack running at **`0.99×` RTF** on the RTX 3080.

3. **Two-Layer Fusion from One C++ Node (`elevation_fusion_node`):**
   - **Layer 1 (`coarse_elevation_fusion`):** Persistent `0.25 m` × `16 × 14 m` Bird-only map (`/bird/coarse_map`) built during the opening aerial survey at `z = 4.8 m`. Used **only** to rank candidate routes — never to decide jumpability.
   - **Layer 2 (`elevation_fusion`):** Gap-anchored `0.05 m` × `6 × 6 m` high-resolution map (`/fused_map`, re-centered via `/fusion/anchor_center` snapped to `0.05 m`). Combines Dog (green, `source = 1`), Bird (blue, `source = 2`), and Both (cyan, `source = 3`) by inverse variance, with:
     - **Dog OBB self-filtering** so Go2's own legs/body never corrupt the near edge.
     - **Anti-dilation cliff gate (`0.45 m`):** rejects noisy higher edge-spill returns once a pit cell has strong support while always allowing downward pit returns to expose true cliff edges.

4. **End-to-End Mission Execution Flow (`mission_manager`):**
   1. `SURVEY`: Bird climbs to `z = 4.8 m`, builds `/bird/coarse_map`, and `route_planner` ranks candidate routes (`route_A` first).
   2. `ESCORT` / `APPROACH_GAP`: Bird drops to companion buddy altitude and escorts Dog along the active route until a cliff/gap is detected ahead.
   3. `SCOUT_GAP`: Bird flies over the gap to map the far side & uneven landing into `/fused_map`. `GapAnalyzer` extracts width, drop, roughness, and foothold score, and checks `JumpEnvelope` (`config/jump_envelope.yaml`).
   4. **Refusal & Detour:** If out of envelope (e.g., Gap A `0.80 m`), `mission_manager` publishes `RouteDecision(REFUSE)`, marks the route blocked, and safely detours Dog onto `route_B`.
   5. **Freeze & Blind Jump:** If jumpable (e.g., Gap B `0.45 m / 0.25 m / 0.02 m` rubble), Bird moves to `JUMP_VANTAGE` (keeping AprilTag lock), `dog_commander` guides Dog to the continuous take-off pose (`standoff = 0.24 m`), accumulates Dog L1 LiDAR on the near edge, aligns any Bird-only VIO z-datum offset (`≥ 4 cm` deadband), freezes `/fused_map` → `/dog/jump_map`, and triggers the `Jump` action (`0.5 s` hold + ONNX standing jump).
   6. `POST_JUMP` → `MISSION_COMPLETE`: After landing and AprilTag re-lock, Dog walks to the GPS target (`≤ 1.0 m` tolerance).

---

## 4. Measured Milestone 1 Results & Next Phase

Full statistical proof is in [`docs/experiments/2026-12-03-stage5-evidence-report.md`](experiments/2026-12-03-stage5-evidence-report.md):
- **Split batch (`N = 100`, calibrated real-map noise):** **81.0% Fused** vs. **0.0% Bird-only**, **0.0% Dog-only**, and **0.0% `parkour_mjlab` PIE** (median landing error `4.7 cm`, max power `2769 W < 3000 W`).
- **Live ROS 2 `mode:=real` E2E (`N = 30`, `0/30` quarantine violations, `0.988×` RTF):** **80.0% Go2 EDU** (`16/20`, `90%` 0-N contact, `20/20` refused Gap A) and **60.0% Go2 X LiDAR-only** (`6/10`, `80%` 0-N contact, `10/10` refused Gap A), `100%` below `3000 W` (max `2518 W`).
- **Next phase (Milestone 2):** Policy fine-tuning (potentially on a higher-tier cloud GPU), richer visual environments shared across training and rendering, fast running locomotion, and dynamic running jumps across wider gaps (`0.8–1.0 m`), high far-side occluders, and onto **upward ledges**.
