# Related work

Part of the [Bird-Guided Blind Jump design](README.md).

This is from a broad web search on 2026-11-27, not an exhaustive literature review. The project doesn't need to be novel, but it must not be a direct copy of any existing work. The comparison below shows it isn't.

- **Drone maps for walking robots: route planning only.**
  - ETH Zurich's flying-and-walking collaborative navigation (around 2016) had a drone build an elevation map that a StarlETH quadruped used to choose a route. A related work localised the walker within the drone's elevation map.
  - Peterson et al. had a multirotor survey only the area a ground robot would cross.

  In all of these the walker moves slowly and the map informs **where to go**, not **how to move**.
- **Air-ground teams with quadrupeds.**
  - Co-GLANCE (2026) pairs a drone with a Spot for occlusion-aware perception, with the drone generating waypoints.
  - SPOMP has an aerial explorer and relay supporting ground robots.
  - Marsupial walking-and-flying systems, and subterranean legged-plus-aerial teams, share maps for exploration.
  - UAV-assisted terrain awareness (arXiv 2409.18253) has a hovering drone improve a ground robot's terrain prediction, especially through vegetation.

  None of these involve dynamic locomotion.
- **Jumping and gap-crossing policies: own sensors only.**
  - SF-TIM and MARG feed elevation maps to quadruped jumping and gap-crossing policies, but the maps come from the robot's own sensors.
  - Robot Parkour Learning and Extreme Parkour use egocentric depth.
  - Co-jump coordinates jumps between two quadrupeds, with no drone.

**The gap this project targets:** feeding another robot's perception **into a dynamic jump policy's terrain input**, under an explicit rule that the jumping robot cannot perceive its own landing. Earlier drone-plus-legged work stops at route planning and waypoints, and earlier jumping work stops at the robot's own sensors. SF-TIM and MARG are the closest single-robot comparisons for the policy, and the ETH flying-and-walking work is the closest for the map sharing.
