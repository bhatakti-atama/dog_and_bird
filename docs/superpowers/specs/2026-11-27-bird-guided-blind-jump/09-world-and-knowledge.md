# World, visibility rule, and what is known at spawn

Part of the [Bird-Guided Blind Jump design](README.md).

## World and the visibility rule

The world is a heightfield base with box primitives for take-off ledges, drop-down gaps, and occluders on the far side such as debris or a low lip. Uneven landings are built from small boxes or heightfield patches. Worlds are generated from parameters, so evaluation can randomise them.

**The visibility rule (middle).** From the take-off pose, the Dog's LiDAR and depth camera must be able to see the near edge, and must **not** be able to measure the landing surface. Every generated world is checked automatically: simulate the Dog's depth camera and LiDAR at the take-off pose and confirm that no returns fall on the landing surface. Any world that fails is rejected.

## What's known at spawn, and the two map layers

**At spawn**
- **Authored and known:** the target's GPS-style coordinate, and the candidate route waypoints.
- **Unknown:** all terrain heights, and every gap.
- **The Dog** knows only what its own sensors show.

**Two map layers**

| Layer | Source | Resolution | Used for |
| --- | --- | --- | --- |
| Coarse map | The Bird's opening survey from altitude | Coarse (decimetres). Too coarse to resolve gap edges or footholds | Ranking routes |
| Fine gap maps | The Bird's close-up scouting plus the Dog's sensors ([Perception, fusion, and planning](07-perception-fusion-planning.md)) | About 2–5 cm per cell | Jump-or-refuse decisions, and the jump policy's input |

- Fine gap maps are anchored to the gap and stored alongside the coarse map, in the world frame.
- **The coarse map never feeds the jump policy,** and never decides whether a gap is jumpable.
- **Survey altitude** is left to the builder. It is bounded by:
  - the Bird's stereo-depth range and noise, which grows roughly with the square of distance ([Sensors](13-sensors.md)). Beyond about 5–10 m the coarse heights become unusable;
  - the camera's field of view, which sets how much area one survey covers;
  - how long the climb and descent take within the mission.

  If one hover can't cover the area between the start and the target, the survey is a short pattern of a few hover points.
