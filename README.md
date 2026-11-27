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
| Learning | The jump policy is trained with mjlab (MuJoCo Warp + PyTorch), starting from Unitree's `unitree_rl_mjlab` |
| Middleware | ROS 2 Jazzy. C++ for the simulator, perception, and fusion; Python for planning and mission logic |
| Shared terrain map | `elevation_mapping_cupy`, combining the Dog's LiDAR and depth camera with the Bird's cameras |
| Localisation | The Bird tracks an AprilTag on the Dog's back for centimetre-level positioning; `robot_localization` filters the Dog's pose |
| Robots | **Go2 EDU** (joint limits and sensors match the real robot) and **Skydio X2** (sensors modelled on the real drone) |

**Rules that keep the results honest:**
- No robot reads the simulator's true positions or terrain at run time.
- The simulated Go2 is never stronger than the real one.
- Every test world is checked automatically to confirm the Dog really can't see its landing.

## Progress

| Stage | Status |
| --- | --- |
| Design | ✅ Approved (2026-11-27) |
| Plan 1: Training foundations (environment, robot limits, gap terrain, physics parity) | 📝 Written, not started |
| Plan 2: Simulator node and ROS plumbing | ⏳ To be written |
| Plan 3: Perception and fusion | ⏳ To be written |
| Plan 4: Jump-policy training | ⏳ To be written |
| Plan 5: Bird flight, planner, and mission | ⏳ To be written |
| Plan 6: Evaluation and video | ⏳ To be written |

**After this milestone:** running jumps, which are the next milestone. Two stretch goals: an upward jump finale onto a higher ledge, and more personality in the Bird's flying.

**Out of scope for now:** vision-language models (too heavy for the current PC), PX4 flight software, and real hardware.

## Documentation

- **[Design](docs/superpowers/specs/2026-11-27-bird-guided-blind-jump/README.md):** the full approved design, split into topic files. It covers the decisions and the alternatives rejected, the sensors checked against the real robots, related work, and hardware.
- **[Plan 1](docs/superpowers/plans/2026-11-27-plan-1-training-foundations.md):** the first implementation plan.

## Requirements

- Ubuntu 24.04-based Linux (developed on Pop!_OS 24.04), with ROS 2 Jazzy installed natively.
- An NVIDIA GPU. Developed on an RTX 3080 (10 GB).
- Training runs in its own Python 3.11 environment (uv), kept separate from ROS.

Setup and run instructions will be added as each plan is completed.
