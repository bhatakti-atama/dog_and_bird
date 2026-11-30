# Intent and the scene

Part of the [Bird-Guided Blind Jump design](README.md).

## Intent

Dog & Bird is a showcase project, meant to impress on first viewing, that also holds up when a roboticist reads the method. Wherever the two goals pull apart, the rule is: **be realistic where a viewer or reviewer would notice, and take shortcuts where they wouldn't.**

The centrepiece is **a quadruped jumping a gap onto an uneven landing it physically cannot see**. The jump works because the dog's view of what it can see (the near edge and the ground at its feet) is fused with the drone's view of what it can see (the far side and the landing surface). The result is one terrain map, and the jump is planned on it. Two robots act as one body, and neither could make the jump alone.

The jumps serve a **mission**. The pair is given the target's **GPS-style coordinate** and travels to it. The target sits on a ledge, and the parkour happens on the way.

The Bird is a **close companion**. It follows low and close, staying with the Dog the way a friend would. It is not a distant surveillance drone. This shapes how it flies ([Bird flight: the companion](08-bird-flight.md)).

The research contribution has two parts:
- a jump policy whose terrain input is a **height map fused from two robots**, rather than the dog's egocentric perception alone. Existing quadruped parkour work (Robot Parkour Learning, Extreme Parkour) uses egocentric depth only.
- the fusion that builds that map and places the Dog in it.

## The scene (definition of done)

0. **Mission start.** The pair is given the target as a **GPS-style marker**: a world coordinate. Nothing about the terrain is known yet ([World, visibility rule, and what is known at spawn](09-world-and-knowledge.md)). The target sits on a ledge that is **lower** than the start, so the route there goes downhill and every jump is a drop-down. The Bird **climbs for a quick survey** and builds a coarse map of the area between the start and the target. It then drops back down to the Dog and picks a candidate route using the coarse map (see the refusal shot below).
1. The Go2 ("Dog") trots through rubble or canyon terrain with the Bird hovering low beside it. The Dog's LiDAR and cameras are live.
2. Ahead is a gap whose **landing is hidden from the Dog's sensors** (the "middle" visibility rule, [World, visibility rule, and what is known at spawn](09-world-and-knowledge.md)). The landing surface is **uneven**: rubble and broken ground, not a flat box.
3. The Bird flies ahead to look over the gap, maps the far side and the landing surface, and comes back to the Dog.
4. The Bird checks the gap against the Dog's jump envelope ([Dog control and the jump policy](06-dog-control.md)). The gap must be not too wide or too deep, and the landing must have enough safe footholds.
   - If it's jumpable, the Bird guides the Dog to a take-off pose, tracking the Dog's AprilTag.
   - If not, the Bird **refuses** and leads the Dog another way.
5. At the take-off pose, the Dog's camera and LiDAR fill in the near edge and the ground at its feet. The fused map is **frozen**, and the Dog makes a **standing jump**, choosing where its feet land on the uneven surface it never saw.
6. The video runs the Dog's view (near edge, void beyond) side by side with the Bird's view (landing mapped). An overlay of the fused map is colour-coded by which robot contributed each part.
7. **Mission end.** The Dog reaches the target on the ledge: within **1 m** of the coordinate, as tracked by the Bird *(my call; 1 m allows for GPS-level error)*.

**Refusal shot and routes** *(my call)*: one continuous mission run. The world contains a small set of authored candidate routes from the start to the target's ledge, each crossing different gaps. The Bird detects and maps each gap itself. It refuses route A at gap A, switches the pair to another route, and the Dog jumps gap B on the way to the target. The target coordinate and the candidate route waypoints are authored. Every gap's geometry must be found by the Bird. A full route planner for open terrain is out of scope.

Success means **both** of these:
- **The video:** a recording of the scene above, end to end, in **real mode** (no oracle stand-ins), with no scripted or hardcoded terrain values anywhere in the pipeline.
- **The evidence** *(my call: this is what makes it hold up to scrutiny)*:
  - a large **split** batch over randomised gaps (width, drop height, landing roughness, approach angle, far-side occluder). Mapping and fusion error are measured on rendered frames against ground truth, and the jump policy is evaluated separately with that measured error injected.
  - a smaller **end-to-end** batch, about 30 full-pipeline runs, to confirm the split numbers hold for the whole system.
  - an **ablation** on the same randomised gaps:

    | Policy input | What it shows |
    | --- | --- |
    | Fused map | The full system |
    | Bird-only map (Dog's cells blanked) | What the Dog's near-edge precision adds |
    | Dog-only map (Bird's cells blanked) | The Dog alone fails. This is the core claim |

  - a **LiDAR-only run** (depth camera off, no foot force input), to show the result also holds on a Go2 X ([Sensors](13-sensors.md)).
  - refusal behaviour at the envelope edge.
  - **hardware-safety telemetry (Plan 7):** peak per-foot landing ground-reaction force (GRF, in N and body-weight multiples), peak joint torque/velocity utilisation against `config/robots/go2_edu.yaml`, and peak total mechanical power (`∑ |τ_i · ω_i|` vs Go2's 3000 W ceiling) to verify jumps remain physically survivable for real Go2 limbs and gearboxes.

**Jump success** *(my call)* means all of these:
- the Dog lands upright,
- no trunk or knee contact with the gap edges,
- the landing is within 15 cm of the planner's landing target,
- the Dog is stable for 2 s afterwards.

**Ambition** *(my call)*: gaps of at least 0.5 m (about the Go2's body length), with drop-down landings onto uneven ground. Step-up landings are out of scope for this milestone, except as the stretch goal in [Goals, non-goals, stretch goals, anti-goals](02-goals.md).
