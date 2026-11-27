# Architecture: processes, languages, interfaces

Part of the [Bird-Guided Blind Jump design](README.md).

## Processes

```
┌──────────────────────── mujoco_sim (C++ node) ────────────────────────┐
│ physics loop (1–2 ms step) ── publishes /clock, /dog/joint_states,    │
│                               /dog/imu, /bird/odom (GT + drift)       │
│ subscribes /dog/jump_cmd, /dog/cmd_vel, /bird/cmd_vel,                │
│            /dog/jump_map (frozen map for the policy)                  │
│ dog policy runner (ONNX Runtime, inside this node, ~50 Hz)            │
└──────────────┬────────────────────────────────────────────────────────┘
               │ shared state
┌──────────────▼──────────────┐
│ renderer (own thread,       │── /bird/camera/{image,depth,info}
│ 15–30 Hz, EGL)              │── /dog/camera/depth, /dog/lidar/points
└─────────────────────────────┘
        ROS 2 Jazzy
┌──────────────────┐  tag pose, far-side    ┌─────────────────────────┐
│ bird_perception  │── points (stamped) ───▶│ fusion                  │
└──────────────────┘                        │ - Dog pose filter       │
┌──────────────────┐  near-side points      │ - fused height map      │
│ dog_perception   │── (stamped) ──────────▶│   (elevation, variance, │
└──────────────────┘                        │    source)              │
                                            └───────────┬─────────────┘
  Dog leg/IMU odometry ────────────────────────────────▶│
                       ┌───────────────────┐   ┌────────▼───────────┐
                       │ bird_planner      │◀──│ dog_commander      │
                       │ envelope + foot-  │──▶│ walk to take-off,  │
                       │ hold check, route │   │ freeze map, jump   │
                       └───────────────────┘   └────────────────────┘
```

**Language split**

| Part | Language | Why |
| --- | --- | --- |
| Simulator node: MuJoCo physics, rendering, image publishing | **C++** (MuJoCo C API + `rclcpp`) | Avoids the `rclpy` image bottleneck. The physics loop must never block on rendering, so rendering runs on its own thread at 15–30 Hz via EGL |
| Policy runner (walk + jump) | **C++, inside the simulator node**, loading an ONNX-exported policy (ONNX Runtime) | The ~50 Hz control loop must run in lockstep with physics. Routing it through ROS topics would add jitter a jump can't tolerate |
| Bird and Dog perception | **C++** | High data rates. `apriltag` / `apriltag_ros` and PCL are C++ |
| Fusion (map + pose filter) | **C++, or existing packages** | First choice: `elevation_mapping_cupy` for the map (see [Perception, fusion, and planning](07-perception-fusion-planning.md)) and `robot_localization` for the pose. Fallback: a small custom fusion node on the `grid_map` library |
| Planner, mission logic, `dog_commander`, Bird flight behaviour (survey, buddy position, scout-and-return) | **Python** | Low rate and logic-heavy, so it should stay easy to change |
| Launch, evaluation harness, analysis | **Python** | Standard |
| Training | **Python (mjlab: MuJoCo Warp + PyTorch, RSL-RL)**, outside ROS | See [Hardware and how to run things](11-hardware-and-running.md) |

**Performance rules**
- **The policy runner lives inside the simulator node.** This is a hard requirement, separate from anything below. It keeps the ~50 Hz control loop in lockstep with physics, so no ROS messaging delay reaches the jump.
- **Components, composed only if measured.** The C++ simulator, perception, and fusion nodes are written as ROS 2 components (`rclcpp_components`), which costs nothing extra. During development each runs as its **own process**, so a crash in one doesn't take down the others, and debugging and profiling stay simple. Load them into one component container, so images pass in memory without copying, **only if** measurement shows image transport is too costly: the camera-to-fusion delay, or the CPU spent on copying. That's a launch-file change, not a code change. Third-party nodes (e.g. `robot_localization`) can join a container only if they ship as components. At their low data rates, separate processes are fine either way.
- **Where image copies happen.**
  - The GPU-to-CPU readback is unavoidable. The simulator writes rendered pixels **directly into the ROS message buffer**, so there's no second copy.
  - Composing nodes removes copies only for subscribers **inside** the container. Read-only subscribers there share one buffer, so perception nodes should subscribe with const shared pointers and never take ownership.
  - Between separate processes, Fast DDS serialises and copies each image (its zero-copy mode only applies to fixed-size messages, and images aren't).
  - RViz, rosbag, and the video recorder always run outside the container, so they always pay that cost. Record and visualise only the streams you need.
- **Measured delay goes into training.** Measure the real end-to-end delay of the Bird's data through ROS (capture to fusion), and use that distribution as the delay in training's map synthesis ([Dog control and the jump policy](06-dog-control.md)).
- **Ground truth is quarantined.** The simulator publishes true poses and terrain only under a separate `/ground_truth/...` namespace, for evaluation and logging. No runtime node may subscribe to it. Separately, the Bird's own pose is ground-truth-derived by design, but it's published on `/bird/odom` with drift noise already added ([Bird flight](08-bird-flight.md)), so no node needs `/ground_truth` for it. Check this mechanically: a launch-time check fails if any runtime node subscribes to `/ground_truth`. **The only subscription exception is oracle mode.** During development, `mode:=oracle` allows only nodes named `oracle_*` to subscribe. They publish stand-ins on the real components' topics. Their output is labelled ORACLE everywhere, and the evaluation harness refuses to run in this mode ([Delivery stages](14-delivery-stages.md)).
- **Sim time.** All nodes use `use_sim_time: true`, with `/clock` published by the simulator node.
- **Reset.** The simulator node exposes a reset service, so the end-to-end batch can rerun a world without relaunching the stack.
- **Namespacing** follows the project convention: `/dog/...`, `/bird/...`, and prefixed TF frames (`dog/base_link`, `bird/base_link`).

## Interfaces

**Use standard ROS 2 messages everywhere they fit. Make custom types only for project-specific behaviour.** All the packages below are available as Jazzy apt packages (checked 2026-11-27).

| Data | Type | Package |
| --- | --- | --- |
| Camera images and calibration | `sensor_msgs/Image`, `sensor_msgs/CameraInfo` | standard |
| LiDAR and depth-derived points | `sensor_msgs/PointCloud2` | standard |
| IMU, joint states | `sensor_msgs/Imu`, `sensor_msgs/JointState` | standard |
| AprilTag detections | `apriltag_msgs/AprilTagDetectionArray` + TF | `apriltag_ros` |
| Dog pose estimate | `nav_msgs/Odometry` (with covariance) | `robot_localization` output |
| Bird pose | `nav_msgs/Odometry`, ground truth plus drift noise | simulator |
| Height maps: per-robot, fused, frozen jump map, coarse survey map | `grid_map_msgs/GridMap`, with layers `elevation`, `variance`, and `source` | `grid_map` |
| Mission target | `geometry_msgs/PoseStamped` in the world frame. This is the simulated stand-in for a GPS fix: in simulation the world frame *is* the GPS frame. On real hardware it would arrive as `geographic_msgs/GeoPoseStamped` and be converted | standard |
| Routes | `nav_msgs/Path` | standard |
| Velocity commands | `geometry_msgs/Twist` | standard |

**Custom types** in `dog_bird_interfaces` (`ament_cmake` + `rosidl`). Only two are needed:
- **`Jump` action:** go to take-off, accumulate scans, freeze, jump, and landed / failed. Its goal carries the take-off pose and the landing target (`geometry_msgs/PoseStamped`). No standard action covers a jump.
- **`RouteDecision` message:** which route and gap were assessed, the measured width, drop, and foothold score, the decision (jump / refuse / infeasible), and the reason. It feeds the planner log, the video overlay, and the evaluation. No standard message covers this.

The earlier custom `HeightPatch` and `FusedMap` types are dropped. `GridMap` layers cover them.
