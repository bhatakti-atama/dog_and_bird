# Dog control and the jump policy

Part of the [Bird-Guided Blind Jump design](README.md).

- **Jump policy observations.** Proprioception, plus a grid of terrain heights sampled around and ahead of the Dog from the **frozen fused map**, plus each cell's uncertainty. The grid covers the near edge through the landing. It also gets the planner's **landing target**: a point and heading in the Dog's frame, because an uneven landing may have several possible spots. The policy picks its exact footholds around that target.
  - During the jump, the map does not change. The policy re-samples the frozen map at each step using its own leg and IMU odometry, so the grid moves with the Dog's body. This is the standard approach in legged-robot learning.
- **Training is cheap.** The map is synthesised from true terrain heights, with noise, delay, and missing cells matched to each source:
  - cells the Dog's sensors could see from its pose (found by ray casting from its sensor positions) get the Dog's noise;
  - cells the Bird could see (found by ray casting from its scouting viewpoints) get the Bird's noise and resolution;
  - cells neither robot could see are marked unknown.

  No images are rendered during training. Noise levels come from the measured fusion error. The terrain is static and the map is frozen, so delay doesn't change the heights. It shows up as error in where the Dog is placed within the map at freeze. That pose error is randomised using the measured ROS delay ([Architecture: processes, languages, interfaces](05-architecture.md)) and the Bird's drift noise ([Bird flight: the companion](08-bird-flight.md)).
- **Calibrate against real maps.** From Stage 2 on, real fused maps recorded at take-off, paired with ground truth, calibrate this synthesis: its noise, holes, and smoothing. They're also used to check and fine-tune the policy. A policy that only works on synthesised maps isn't done ([Delivery stages](14-delivery-stages.md)).
- **Uneven landings** are randomised in training: roughness, gaps between footholds, and slope. The policy learns where to put its feet.
- **The jump envelope** is the range of gap widths, drop heights, and landing roughness the policy clears with **at least 90% success**. It is *measured* in evaluation, not assumed. The planner reads it from a config file produced by that evaluation. The envelope's edge is the Bird's refusal boundary.
- Walking to the take-off pose uses a learned Go2 locomotion policy. Plan 3 first tests the released `parkour_mjlab` PIE policy as the walker. If it fails that test, we train our own from `unitree_rl_mjlab`'s Go2 velocity-tracking task ([Delivery stages](14-delivery-stages.md)).
- **Training stack:** mjlab (MuJoCo Warp + PyTorch) with RSL-RL PPO. The height-grid observation uses mjlab's terrain-height sensor. The visibility ray casting for the training-map synthesis uses its ray-cast sensor. Gap and uneven-landing terrains are a custom generator built on mjlab's box primitives. The policy is exported to ONNX for the C++ runner.

## Off-the-shelf models and code (surveyed 2026-11-27)

**No ready-made policy matches our jump.** Our policy reads a two-robot fused height map plus a landing target, and makes a *standing* jump. Every released parkour policy found reads the robot's own depth camera or privileged height scans, and jumps with a run-up. So the jump policy is trained by us. These resources cut the work:

| Resource | What it offers | License | How we use it |
| --- | --- | --- | --- |
| [`unitree_rl_mjlab`](https://github.com/unitreerobotics/unitree_rl_mjlab) | Official Go2 model, walking task, C++ deploy code. **No pretrained weights shipped** | per repo | Base for the walking policy, trained by us (hours on the 3080) |
| [`parkour_mjlab`](https://github.com/yhx1203/parkour_mjlab) | **mjlab-based** Go2 parkour (PIE) with **released Go2 checkpoint and ONNX** (`logs/rsl_rl/go2_pie/`). Same Go2 torque limits as ours (23.5 / 23.5 / 45 N·m). Uses a front depth camera plus height scan, on step and climb terrain | Apache-2.0 | **Main reference:** project structure, perceptive-task setup, ONNX export, and sim-to-sim scripts in our exact framework. Its Go2 policy is a comparison baseline. It isn't reusable as our policy, because its inputs differ |
| [`Isaaclab_Parkour`](https://github.com/CAI23sbP/Isaaclab_Parkour) | Extreme Parkour reproduced for the Go2 in Isaac Lab, with a downloadable teacher policy that reads height samples, on gap terrain | **GPL-3.0** | Design reference only (gap terrain, jump rewards, curriculum). Don't copy code, because of GPL. Its weights don't transfer, being trained in different physics |
| [`go2_jump`](https://github.com/qiwanggoing/go2_jump) | A Go2 jumping policy in Isaac Gym, tested in MuJoCo | none stated | Reference only: no license means no reuse |
| SF-TIM, MARG (papers) | Height-map-based jumping and gap crossing (MARG on Go1/Go2) | no code found | Reward and observation ideas |

**Test first, then train.** Each candidate above is tested at its stage before we train our own. See the test table in [Delivery stages](14-delivery-stages.md).

**Other models in the system need no training:**
- AprilTag detection, depth-to-points, and `elevation_mapping_cupy` are classical, not learned.
- The Bird's flight is a cascaded PID controller.

**Warm start.** The jump policy may start from existing weights where the inputs overlap (proprioception): our Plan 1 smoke-trained Go2, or PIE. Plan 2's first task compares these against training from scratch ([Delivery stages](14-delivery-stages.md)).
