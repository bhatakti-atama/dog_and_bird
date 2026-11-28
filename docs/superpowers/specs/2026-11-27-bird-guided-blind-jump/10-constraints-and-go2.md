# Constraints and Go2 capabilities

Part of the [Bird-Guided Blind Jump design](README.md).

- **Hardware:** a single PC. Specs and how to run the workloads are in [Hardware and how to run things](11-hardware-and-running.md).
- **Rendering performance:** keep camera resolutions modest and rendering decoupled from physics. MuJoCo's OpenGL readback is synchronous.
- **Training-engine collisions:** training runs on MuJoCo Warp, a separate GPU implementation of MuJoCo. Confirm early that the chosen landing primitives (boxes and heightfields) collide the same way in Warp and in CPU MuJoCo, which runs the demo. Box-built terrain is the safe default. mjlab is young, so expect some API churn and pin its version.
- **First build step: a framework smoke test.** Install mjlab and `unitree_rl_mjlab` in the training environment, confirm they run on this GPU and driver (the install notes target CUDA 12 drivers; this driver supports CUDA 13.2, which should be backward-compatible), and train a Go2 briefly on simple box gaps. There's no fallback framework, so this comes before anything else in training.
- **Uneven-landing training is the hardest part.** It is parkour-level research, so budget the most time here. If it stalls, fall back to flatter landings with a small roughness range, and report the measured envelope.
- **Running jumps come next.** Keep the map, the freeze step, and the fusion timestamps general enough to add take-off timing later, and keep sim-time sync tight end to end.
- **Go2 capabilities** (reference for sizing the worlds):
  - **Version emulated:** Go2 EDU. Specs are from Unitree's official spec table unless noted.
  - **Body:** about 15 kg with battery. 70 × 31 × 40 cm standing, 76 × 31 × 20 cm crouching.
  - **Power:** 28–33.6 V, about 3000 W maximum working power.
  - **Joint torque:** the official table gives about 45 N·m for the largest joint motor only. Unitree's own MuJoCo training config ([unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)) sets **hip and thigh 23.5 N·m, calf (knee) 45 N·m**. Use these per-joint values.
  - **Joint range of motion:** use Unitree's own [go2_description URDF](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2_description) (which `unitree_mujoco` and `unitree_rl_mjlab` match): hip −60° to 60°, front thigh −90° to 200°, rear thigh −30° to 260°, calf (knee) −156° to −48°. The spec table's ranges (hip −48° to 48°, thigh −200° to 90°) use a different convention and disagree with every Unitree model file. The URDF was chosen on 2026-11-27, when Plan 1's range check found the mismatch.
  - **Stock-controller limits:** maximum climb or drop height about 16 cm, and maximum slope 40°. These are for Unitree's built-in walking controller, not learned parkour. Learned policies far exceed them (see below).
  - **Speed:** 0–3.7 m/s normally, up to about 5 m/s maximum.
  - **LiDAR:** the L1, at the front of the head, covers 360° × 90°, with a 0.05 m minimum range. Take the exact mount pose from Unitree's model ([Sensors](13-sensors.md)).
  - **Learned parkour on robots this size:**
    - about 0.6 m gaps and 0.4 m climbs (Robot Parkour Learning);
    - up to 2× body length for gaps and 2× body height for climbs (Extreme Parkour, on the A1);
    - one unverified hobbyist Go2 result: a 0.5 m climb and a 0.6 m gap.

    These results are mostly *with a run-up*. Standing jumps reach less.
  - **Running-jump headroom:** no published Go2 maximum was found. By extrapolation from the A1 results, a Go2 running jump could reach gaps of roughly 0.8–1.0 m. This is an estimate, not a measurement. It suggests the running-jump milestone could add much wider gaps, not just speed.
  - **Targets for this milestone:** standing drop-down gaps of 0.5 m or more are ambitious but plausible. For the step-up stretch goal, expect roughly 0.2–0.3 m from standing. These are estimates; the trained envelope is what counts. If it comes out smaller, ship with the measured envelope and report it honestly, rather than tuning the worlds to hide it.
- **Actuator realism.** The MuJoCo Go2 model's per-joint torque limits (23.5 / 23.5 / 45 N·m), velocity limits, and joint ranges must match the real Go2's. A simulated Dog with stronger motors would make every jump result meaningless.
- **The L1's very wide view** is why the visibility rule ([World, visibility rule, and what is known at spawn](09-world-and-knowledge.md)) depends on far-side occluders and drop-downs. From the edge, the Dog's LiDAR sees most of what is in front of and below it.
