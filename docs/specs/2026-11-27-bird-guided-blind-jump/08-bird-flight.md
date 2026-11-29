# Bird flight: the companion

Part of the [Bird-Guided Blind Jump design](README.md).

- **Opening survey.** At mission start, the Bird climbs to survey altitude and maps the area coarsely ([World, visibility rule, and what is known at spawn](09-world-and-knowledge.md)). It then descends back to buddy position. This is its only high flight in the mission.
- **Default: buddy position.** The Bird hovers low, about 1–2 m above the Dog and slightly to one side or ahead, keeping the Dog's tag in view. *(My call on the height. Low flight also gives the foothold-level map resolution, about 2–5 cm per cell.)*
- **Scout and return** *(my call)*. Flying that low, the Bird's camera can't see the Dog and the far landing in one frame. When a gap appears, the Bird flies ahead, hovers over the landing to map it, and comes back to escort the Dog to take-off. For the jump itself, it holds a spot where it can see both the Dog at the edge and the landing. This shuttling also reads well on screen as the companion "checking it out first".
- **Personality motion is a stretch goal**: gentle bobbing, turning toward the Dog. It is not part of this milestone's scope. If added later, it must never cost the Bird its view of the tag when that view is needed. The Bird's look stays the stock model.
- **The Bird's own pose** comes from simulator ground truth **plus simulated drift noise** at the level of a good visual-inertial odometry system: a few centimetres over a mission. The noisy pose is used both for flight control and for placing the Bird's measurements in the world frame. This matters because the Bird often can't see the Dog and the landing in one frame while scouting, so the measurements chain through the Bird's pose, and errors there must be visible, not hidden. The drift noise is part of the Bird-cell noise model in training ([Dog control and the jump policy](06-dog-control.md)). *(My call.)*
- The Bird's *measurements* of the Dog and the terrain must come from its camera.
