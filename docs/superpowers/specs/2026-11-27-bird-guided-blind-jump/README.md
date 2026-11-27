# Design: Bird-Guided Blind Jump (Dog & Bird, Milestone 1)

Date: 2026-11-27

Supersedes the project's original plan: a Gazebo-based stack with open decisions on flight stack, world, and localisation, since replaced by the repo [README](../../../../README.md). That plan's later ideas (general herding, VLM scouting) remain possible later work. Running jumps are this design's own next milestone.

## In one paragraph

A simulated Unitree Go2 ("Dog") and a low-flying companion drone ("Bird") travel to a GPS-style target coordinate. On the way, the Dog makes standing jumps across gaps onto uneven, drop-down landings that its own camera and LiDAR cannot see. The two robots fuse what each can see into one height map: the Dog sees the near edge, and the Bird sees the far side and the landing. A learned jump policy reads that map. The Bird refuses gaps beyond the Dog's measured jump envelope and switches routes. Everything runs in MuJoCo, with a ROS 2 Jazzy backbone, C++ for the heavy and timing-critical parts, and Python for logic.

## Contents

| # | Document | What's in it |
| --- | --- | --- |
| 1 | [Intent and the scene](01-intent-and-scene.md) | Why the project exists, the mission, the step-by-step scene, success criteria, and evidence |
| 2 | [Goals, non-goals, stretch goals, anti-goals](02-goals.md) | Scope, including what would make it a failure even if it works |
| 3 | [Decisions and approaches considered](03-decisions-and-approaches.md) | Every locked decision with its reason, and the alternatives rejected |
| 4 | [Related work](04-related-work.md) | Similar projects, and how this one differs |
| 5 | [Architecture: processes, languages, interfaces](05-architecture.md) | Process diagram, the C++/Python split, performance rules, and messages |
| 6 | [Dog control and the jump policy](06-dog-control.md) | Policy inputs, training-map synthesis, and the jump envelope |
| 7 | [Perception, fusion, and planning](07-perception-fusion-planning.md) | What each robot sees, the fused map, the pose filter, and jump/refuse logic |
| 8 | [Bird flight: the companion](08-bird-flight.md) | Opening survey, buddy position, scout-and-return, and the Bird's pose noise |
| 9 | [World, visibility rule, and what is known at spawn](09-world-and-knowledge.md) | Terrain generation, the "middle" visibility rule, and the two map layers |
| 10 | [Constraints and Go2 capabilities](10-constraints-and-go2.md) | Technical risks, Go2 limits, jump targets, and actuator realism |
| 11 | [Hardware and how to run things](11-hardware-and-running.md) | PC specs, GPU sharing, environments, CPU and disk budgets |
| 12 | [Left to the builder](12-left-to-builder.md) | Details deliberately left open |
| 13 | [Sensors: matching the real robots](13-sensors.md) | Each simulated sensor checked against the real Go2 and Skydio X2, with deviations noted |
| 14 | [Delivery stages](14-delivery-stages.md) | Six demoable stages (riskiest first), oracle stand-ins and their rules, risk reduction, and deferred GPU rental |

## Where to start

- **For the vision:** read 1 and 2.
- **For the build order:** read 14.
- **To build:** read 3, then 5 through 9, and 13.
- **Before training:** read 10 and 11.
