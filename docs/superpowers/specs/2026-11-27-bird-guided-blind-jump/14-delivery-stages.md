# Delivery stages: demoable at every stage, riskiest first

Part of the [Bird-Guided Blind Jump design](README.md).

The project is built in **stages that each end in a demo you can show**. The riskiest part, the jump itself, comes first, and the whole system is connected early. Each stage maps to one implementation plan, except Stage 0, which has two.

## The method: oracle stand-ins first, then replace

Every component that depends on perception starts as an **oracle stand-in**. It publishes the same message type, on the same topic, that the real component will later publish, but fills it from the simulator's true values. So the full mission runs end to end from Stage 1. Each later stage swaps one stand-in for the real component, and the demo keeps working throughout.

| Stand-in | Replaced by | Replaced in |
| --- | --- | --- |
| `oracle_map`: the true terrain, sampled into a `grid_map_msgs/GridMap` with `elevation`, `variance` (set to a small constant), and `source = oracle` | Fusion of the Dog's and the Bird's perception ([Perception, fusion, and planning](07-perception-fusion-planning.md)) | Stage 2 |
| `oracle_dog_pose`: the Dog's true pose, as `nav_msgs/Odometry` on the topic the pose filter will use | The `robot_localization` filter, corrected by the Bird's AprilTag sightings | Stage 2 |

The Bird's own pose isn't an oracle. It's always ground truth plus drift noise, by design ([Bird flight](08-bird-flight.md)).

**Rules for oracle mode.** These extend the ground-truth quarantine in [Architecture](05-architecture.md):
- **Explicit mode.** A launch argument, `mode:=oracle|real`, chooses which runs. Oracle stand-ins exist only in oracle mode.
- **Only oracle nodes may read ground truth.** The launch-time check allows `/ground_truth/...` subscriptions only in oracle mode, and only from nodes named `oracle_*`. In real mode, any subscription fails the launch.
- **Visibly labelled.** In oracle mode, every recording, log, and video overlay carries an **ORACLE** label.
- **Never used as evidence.** The evaluation harness refuses to run in oracle mode. The showcase video and every number in the evidence come from real mode ([Intent and the scene](01-intent-and-scene.md)).

## The stages

| Stage | Plans | Demo at the end | Main risk it retires |
| --- | --- | --- | --- |
| **0. Jump first** | Plan 1: training foundations. Plan 2: **jump experiment** | A Go2 makes standing jumps onto lower, **flat** platforms in MuJoCo, with the real joint limits and a perfect height map. A first measured jump envelope (maximum gap and drop) | *Can a Go2 make a meaningful standing jump at all?* Answered within days, while switching to the As2 or resizing the scene is still cheap |
| **1. Both robots, wired up** (oracle mode) | Plan 3: simulator node, ROS plumbing, Bird companion flight | Dog and Bird in one scene. The Bird follows the Dog like a companion; the Dog walks and jumps using the oracle map and pose; RViz shows TF, the map, and camera views | Integration: the simulator node, timing, rendering, and the policy runner inside the node, found in weeks, not months |
| **2. Real eyes** | Plan 4: perception and fusion | **The core claim:** a fused map built live, coloured by which robot saw what, and a jump on that real map (flat landings). Side-by-side Dog and Bird views | Whether `elevation_mapping_cupy` works for us (tested first, with the `grid_map` fallback ready), and whether a real fused map is good enough to jump on |
| **3. Rough landings** | Plan 5: full jump policy | Jumps onto uneven rubble the Dog never saw, using the real fused map | Training against the real map's errors (see below), and the measured envelope on rough ground |
| **4. Real decisions** | Plan 6: survey, planner, refusals, routes, mission | The full mission: opening survey, refuse gap A, detour, jump gap B, reach the target | Planner thresholds against the measured envelope |
| **5. Proof** | Plan 7: evaluation and video | Evidence numbers, comparison runs, the LiDAR-only (Go2 X) run, and the polished video, all in real mode | None new. This stage is packaging |

**Plan 2, the jump experiment,** is a deliberately small task: standing jumps onto flat drop-down platforms, real limits, a perfect height map, and no fusion noise. It reuses Plan 1's terrain with `roughness_range = (0, 0)`. Its measured envelope sets the scene sizes for every later stage. Use [`parkour_mjlab`](https://github.com/yhx1203/parkour_mjlab) (Apache-2.0, mjlab-based, with a released Go2 checkpoint) as the structural reference for this task (see [Dog control](06-dog-control.md)).

## Test existing models first, then train our own

At each stage, **first test whatever already exists, against written pass criteria, and only train or build our own if it falls short.** A test that fails still pays off: it gives a measured baseline and evidence for why our own model is needed. Each test is the first task of its plan.

| Stage / plan | Existing candidate | Test | Pass means | If it fails |
| --- | --- | --- | --- | --- |
| 0 / Plan 1 (Task 6) | `parkour_mjlab` Go2 PIE policy (released ONNX; Apache-2.0; same Go2 limits) | Run it in MuJoCo on our gap-and-drop scenes, sweeping gap width and drop | Not pass/fail. **Measures** the largest gap and drop a real-limit Go2 policy clears at ≥90% success, the first evidence of what the Go2 can do | Expected, since it was trained on steps and climbs, not gaps. Its numbers become the baseline Plan 2 must beat |
| 0 / Plan 2 (first task) | Our Plan 1 smoke-trained Go2, and the PIE policy, as warm starts | Fine-tune each briefly on flat drop-down gaps and compare learning curves with training from scratch | Warm start reaches the scratch run's success in noticeably fewer iterations | Train from scratch |
| 0 / Plan 2 (optional) | `Isaaclab_Parkour` Go2 teacher (GPL-3.0; Isaac Lab physics) | Only if cheap: a sim-to-sim run in MuJoCo on our gaps | An upper reference for what a gap-trained Go2 policy reaches | Skip. Use only its terrain and reward ideas, never its code |
| 1 / Plan 3 (first task) | `parkour_mjlab` PIE as the **walking** policy | In MuJoCo: does it walk to a commanded take-off pose within 10 cm and stand stably on our terrain? And can the simulator node feed its depth input at its control rate without breaking the physics timing? | Both hold, **and** integrating it is cheaper than training our own walker, which takes hours on the 3080 from `unitree_rl_mjlab`'s Go2 task | Train our own walking policy from `unitree_rl_mjlab` |
| 2 / Plan 4 (first task) | `elevation_mapping_cupy` | Multi-input variance fusion, a fixed gap-anchored map, and running alongside MuJoCo rendering on the 3080 | All three work | Custom `grid_map` fusion node |
| 3 / Plan 5 (first task) | Plan 2's jump policy and PIE, on uneven landings with the real fused map | Measure each one's envelope on rough landings | Plan 2's policy already meets the rough-landing target, so only real-map fine-tuning is needed | Train the full rough-landing policy, warm-started from Plan 2's |
| 5 / Plan 7 | PIE, as a comparison baseline | Run it through the same evaluation | — | — |

No ready-made Go2 walking or jumping weights exist for MuJoCo apart from PIE. `unitree_rl_mjlab` ships training code only, and Unitree's `unitree_rl_gym` ships humanoid weights only (checked 2026-11-27). `parkour_mjlab` pins mjlab 1.2.0 and MuJoCo 3.5.0, so it runs in **its own environment**, separate from our 1.6.0 / 3.11.0 training environment.

## Risk reduction, in the order the risks hit

1. **Find out the jump distance first** (Stage 0). If the Go2's measured standing envelope is too small to show well:
   - shrink the scene's gaps, since the core claim is about the two robots, not distance; or
   - evaluate the As2 swap through the robot config file.

   Decide before Stage 1 starts.
2. **Connect everything early** (Stage 1). Every interface is exercised end to end with oracle stand-ins before any perception exists.
3. **Test the mapping package first** (start of Stage 2). Before building around `elevation_mapping_cupy`, test:
   - multiple point-cloud inputs, with correct variance fusion;
   - a fixed, gap-anchored map;
   - running alongside MuJoCo rendering on the 3080.

   If any check fails, switch to the custom `grid_map` fusion node straight away.
4. **Train against the real map's errors** (Stages 2–3). From Stage 2 on, record real fused maps at take-off, paired with ground truth. Use them twice:
   - **calibrate** the training-map synthesis ([Dog control](06-dog-control.md)) so its noise, holes, and smoothing match the real maps;
   - **check and fine-tune** the jump policy on the recorded maps. A policy that only works on synthesised maps isn't done.
5. **Always have a fallback scene.** Flatter landings and smaller gaps still demonstrate the core idea. Every stage's demo must work in some form before the next stage starts, so there is always something good to show.

## Deferred: renting GPUs

Training on rented cloud GPUs (e.g. an RTX 4090 or L40S by the hour) could shorten Stages 0 and 3, mainly by running reward-tuning experiments side by side. This is **deferred, to be decided later.** The plan assumes training on the local RTX 3080. The training environment is already self-contained and version-pinned, so moving it to a rented machine later needs no design change.
