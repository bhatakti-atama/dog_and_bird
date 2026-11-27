# Left to the builder

Part of the [Bird-Guided Blind Jump design](README.md).

- Package layout beyond `dog_bird_interfaces`. A reasonable default: `dog_bird_sim`, `dog_bird_bringup`, `dog_bird_perception`, `dog_bird_fusion`, and `dog_bird_planner`, with the `training/` directory outside the ROS workspace (as Plan 1 creates it).
- Whether to stay on Fast DDS or move to `rmw_zenoh_cpp`, and whether to compose the C++ nodes into one container. Decide both by measuring the delay and CPU use.
- The robot config file's format. It must hold the model path, per-joint torque, velocity, and range limits, and the sensor mount poses, so a robot swap (e.g. to the As2) changes only that file and retraining.
- Whether walking and jumping are one policy or two, and how control switches between them.
- Reward design and curriculum (mjlab's curriculum tools are the starting point). The export format is ONNX ([Architecture: processes, languages, interfaces](05-architecture.md)).
- Map cell size and extent, the size of the policy's height grid, and the freeze thresholds.
- Camera resolutions, frame rates, and the exact AprilTag family and size.
- The Bird's hover controller, survey altitude and flight pattern, and its scout-and-return flight paths.
- The coarse map's cell size, and the route-ranking method.
- The format and tooling of the evaluation harness.
- Whether `elevation_mapping_cupy` passes its early validation, or the custom `grid_map` fusion fallback is used.
