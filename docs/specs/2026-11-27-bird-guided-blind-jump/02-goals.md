# Goals, non-goals, stretch goals, anti-goals

Part of the [Bird-Guided Blind Jump design](README.md).

**Goals**
- A standing jump onto uneven ground, planned on a two-robot fused height map, trained and run under the same physics.
- A companion Bird that maps the far side, decides jump versus refuse, and guides the Dog.
- The Dog's LiDAR and cameras contribute whatever they can see. The terrain is what hides the landing.

**Non-goals (this milestone)**
- Running jumps: the next milestone. Design choices must not rule them out (see [Constraints and Go2 capabilities](10-constraints-and-go2.md)).
- **Updating the map mid-jump.** The landing is already known before take-off, so the map is frozen then.
- PX4 / realistic flight stack.
- **VLM use of any kind.** The current PC can't run a VLM alongside simulation and training. The target is given as a coordinate, so no target detection is needed. If revisited later, the roles discussed were:
  - understanding a plain-language mission and finding the target;
  - vetoing landings for non-geometric hazards, which needs a world whose hazards look different *and* behave differently;
  - narrating the Bird's decisions.

  A VLM must never measure the gap or control the jump.
- General "third-person camera" herding.
- **Visual target detection.** The target is given as a coordinate.
- Mapping beyond the mission area. The coarse survey map of the mission area *is* in scope ([World, visibility rule, and what is known at spawn](09-world-and-knowledge.md)). Persistent or large-scale mapping is not.
- Photorealistic rendering or a custom Bird look. Clean and legible is enough.
- Real hardware.

**Stretch goals (only after the milestone is done)**
- Personality in the Bird's motion: bobbing, turning toward the Dog ([Bird flight: the companion](08-bird-flight.md)).
- **Vertical (step-up) jump finale**: the target's ledge is **higher**, and the last move is jumping up onto it. Expect roughly 0.2–0.3 m from standing ([Constraints and Go2 capabilities](10-constraints-and-go2.md)). This needs step-up jumps added to training. The core parkour (drop-down gap jumps) stays in this milestone. Only this upward variant is a stretch goal.

**Anti-goals: the project fails if any of these is true, even if it technically works**
- The terrain, the take-off point, or the **Dog's** pose is hardcoded or read from the simulator's ground truth at run time. Ground truth is allowed only for evaluation and training, for the Bird's own pose **with simulated drift noise added** ([Bird flight: the companion](08-bird-flight.md)), and for clearly labelled **oracle-mode stand-ins** during development ([Delivery stages](14-delivery-stages.md)). Oracle mode never produces evidence or the showcase video.
- The Dog's own sensors could have measured the landing from the take-off pose.
- The jump only succeeds for the one gap in the video.
- The simulated Go2 is stronger than the real one: its joint torque or speed limits exceed the real robot's ([Constraints and Go2 capabilities](10-constraints-and-go2.md)).
