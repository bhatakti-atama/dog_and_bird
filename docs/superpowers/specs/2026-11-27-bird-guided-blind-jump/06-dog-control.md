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
- Walking to the take-off pose uses a learned Go2 locomotion policy, starting from `unitree_rl_mjlab`'s Go2 velocity-tracking task.
- **Training stack:** mjlab (MuJoCo Warp + PyTorch) with RSL-RL PPO. The height-grid observation uses mjlab's terrain-height sensor. The visibility ray casting for the training-map synthesis uses its ray-cast sensor. Gap and uneven-landing terrains are a custom generator built on mjlab's box primitives. The policy is exported to ONNX for the C++ runner.
