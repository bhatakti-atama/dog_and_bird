# Perception, fusion, and planning

Part of the [Bird-Guided Blind Jump design](README.md).

Each robot contributes what it can see:
- **The Bird:** the far side, the landing surface at foothold resolution, and the Dog's pose relative to the gap, through the AprilTag.
- **The Dog:** the near edge and the ground at its feet, mainly from its L1 LiDAR, plus its depth camera ([Sensors](13-sensors.md)).

**Bird perception**
- AprilTag detection (e.g. `apriltag_ros` or the `apriltag` library) on the Bird's RGB image gives the Dog's pose.
- The Bird's stereo-style depth ([Sensors](13-sensors.md)) is projected into far-side points.
- Every output is timestamped at **image capture time** and carries uncertainty.

**Dog perception**
- Depth and LiDAR are projected into near-side points, with uncertainty.
- By the visibility rule ([World, visibility rule, and what is known at spawn](09-world-and-knowledge.md)), these can never cover the landing.

**Fusion**
- **A gap-anchored frame** is fixed when the Bird first maps the gap. The map and the Dog's pose both live in this frame.
- **Fusion engine: use the industry-standard package first.** [`elevation_mapping_cupy`](https://leggedrobotics.github.io/elevation_mapping_cupy/) from ETH's Robotic Systems Lab is the standard GPU elevation mapper for legged robots, and it has a ROS 2 Jazzy branch. It takes several point-cloud inputs, each with its own sensor noise model, and outputs a `GridMap` with `elevation` and `variance` layers. That's essentially the uncertainty-weighted fusion this design needs.
  - Feed it the Dog's LiDAR and depth points, and the Bird's depth points, each placed through TF: the Dog via the pose filter, the Bird via its drifting pose.
  - **The per-cell source isn't built in.** Run Bird-only and Dog-only instances alongside the fused one, and derive the `source` layer by comparing them. The same instances give the ablation maps. The maps are small, so three instances are cheap.
  - **Validate early.** This is the first task of Stage 2 ([Delivery stages](14-delivery-stages.md)). Check that variance fusion across multiple inputs works correctly on the Jazzy branch, that it runs fine next to MuJoCo's rendering on the 3080, and that it can hold a fixed, gap-anchored map rather than its usual map that moves with the robot.
  - **Fallback:** a small custom C++ fusion node on the `grid_map` library, implementing the rule below.
- **The fused height map** stores, for each cell, a height, an uncertainty, and its source (Dog, Bird, or both). Where readings overlap, they are combined by uncertainty, so the more confident reading dominates. The source is kept for the video overlay and for the ablation.
- **The Dog pose filter** is a Kalman filter in the gap frame:
  - *Prediction:* the Dog's leg and IMU odometry at high rate.
  - *Correction:* the Bird's tag sightings, applied **at their capture timestamp**. They arrive about 50–100 ms late, so the filter keeps a short history of past states.

  `robot_localization` is a reasonable starting point.
- **Record real maps.** At every freeze, log the frozen fused map alongside the ground-truth terrain, for calibrating and fine-tuning the jump policy ([Dog control and the jump policy](06-dog-control.md)).
- **LiDAR accumulation.** The L1 is sparse per frame, so near-edge heights are accumulated over about 1–2 s while the Dog stands at take-off.
- **Freezing the map.** When the Dog is stopped at take-off and the map's uncertainty over the near edge and landing is below thresholds, `dog_commander` freezes the map, hands it to the policy, and triggers the jump.
- **During the approach,** the Bird keeps the Dog's tag in view and steers it to the take-off pose in closed loop on the filter. Simulator ground truth of the Dog's pose is never used.

**Planner**
- Checks the fused map against the jump envelope: gap width, drop height, and enough safe footholds on the landing.
- If jumpable, it picks a **landing target** (the best foothold area) and a take-off pose (stand-off from the edge, facing the target), and hands off to `dog_commander`.
- If not, it refuses that route and switches the pair to another authored candidate route toward the target. If every route is refused, the mission ends as **infeasible**, reported honestly, never forced. *(My call.)*
- **The target** is a GPS-style marker: a world coordinate given at mission start. It is the end point of every candidate route. There is **no visual target detection**. Finding objects visually is a separate problem, deliberately out of scope.
- **Choosing a route:** candidate routes are ranked on the coarse map (length, and obvious blockages). The coarse map can't decide whether a gap is jumpable. That decision always waits for the close-up scout and the fused fine map.
