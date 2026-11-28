# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current state

Plan 1 (training foundations) is implemented in `training/`, a uv project in Python 3.11, outside ROS. There is no ROS workspace yet. Setup and measured results are in [training/README.md](training/README.md).

```bash
cd training && uv sync                     # create or update training/.venv
uv run pytest -v                           # full suite (25+ tests; the GPU tests need the RTX 3080)
uv run pytest -v -m "not gpu"              # skip tests that need the GPU
uv run pytest tests/test_terrains.py::test_same_seed_same_terrain -v   # single test
```

`parkour_mjlab` (the PIE baseline) has its own environment, `training/third_party/parkour_mjlab/.venv`. Run its scripts with `MUJOCO_GL=egl`.

**The design is the source of truth:** [docs/superpowers/specs/2026-11-27-bird-guided-blind-jump/](docs/superpowers/specs/2026-11-27-bird-guided-blind-jump/README.md). It is split into topic files with an index. [README.md](README.md) holds the project summary and progress table. Update it as plans complete.

## Status and next steps (as of 2026-11-27)

- **Design:** approved and committed on branch `design/bird-guided-blind-jump`. `main` was created from the design branch's tip, and feature branches merge into `main`. The original Gazebo-based project plan was replaced by README.md; the design records why it was superseded.
- **The build is split into seven plans across six demoable stages,** riskiest first. See the spec's [14-delivery-stages.md](docs/superpowers/specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md):
  - Stage 0, jump first: Plan 1 (training foundations), Plan 2 (jump experiment)
  - Stage 1, both robots wired up in oracle mode: Plan 3 (simulator node, ROS, Bird flight)
  - Stage 2, real eyes: Plan 4 (perception and fusion)
  - Stage 3, rough landings: Plan 5 (full jump policy)
  - Stage 4, real decisions: Plan 6 (survey, planner, mission)
  - Stage 5, proof: Plan 7 (evaluation and video)

  Every stage must end with a working demo before the next one starts.
- **Plan 1 is executed** ([plan](docs/superpowers/plans/2026-11-27-plan-1-training-foundations.md)) on branch `plan-1/training-foundations`, which branches from the design branch. It was executed natively (`superpowers:executing-plans`) and has had a whole-branch review. Its results feed Plan 2:
  - `num_envs = 1024` on the gap terrain with **20 cm landing cells** (7.0 GB peak). The plan's 10 cm cells fitted only 512 and crashed MuJoCo Warp's ray-cast sensor intermittently; see `training/experiments/`;
  - PIE baseline: at most a 0.30 m gap, at a 0.40 m drop. Plan 2 must score with the same `is_failure_contact_geom` rule;
  - open items are listed in `training/README.md`;
  - **read [docs/lessons/2026-11-27-plan-1-training-foundations.md](docs/lessons/2026-11-27-plan-1-training-foundations.md) before writing Plan 2**: what we learned, the problems we hit, what to do, and the open questions.
- **Stop points for the user:** model joint ranges wider than the config, or Warp and CPU MuJoCo disagreeing by more than 2 cm. Never loosen limits or tolerances to get past them.
- **Plan 2 is next, not yet written. Plans 2–7** are written one at a time with the `superpowers:writing-plans` skill, from the design and from what earlier plans actually produced, such as the measured `num_envs` and the GPU memory recorded in `training/README.md`.
- **After Plan 2:** decide, from its measured jump envelope, whether the Go2 is enough, whether to shrink the scene, or whether to evaluate the As2. Do this before Stage 1.
- **Renting cloud GPUs** for training is deferred. The user will decide later. Assume the local RTX 3080.
- **Installed but unused:** Gazebo Harmonic (OSRF `gz-harmonic` package). `ros-jazzy-ros-gz` is not installed and isn't needed.

## What the project is

A simulated Unitree Go2 EDU ("Dog") and a low-flying Skydio X2 drone ("Bird") travel to a GPS-style target coordinate.
- **The jump:** on the way, the Dog makes standing jumps across gaps onto uneven, drop-down landings its own sensors cannot see. A learned jump policy reads a height map fused from both robots: the Dog's LiDAR and depth camera cover the near edge, and the Bird's cameras cover the far side.
- **Refusal:** the Bird refuses gaps outside the Dog's measured jump envelope and switches between authored candidate routes.

## Stack

| Area | Choice |
| --- | --- |
| Simulation | MuJoCo, for both robots and the world. Gazebo is installed but not used |
| Training | mjlab (MuJoCo Warp + PyTorch, RSL-RL), starting from Unitree's `unitree_rl_mjlab`. It runs in its **own Python 3.11 environment (uv), outside ROS**. Its only link to ROS is the exported ONNX policy. The off-the-shelf baseline `parkour_mjlab` (mjlab 1.2.0 / MuJoCo 3.5.0) gets its own separate environment |
| Middleware | ROS 2 Jazzy, native, no Docker |
| C++ | The simulator node (physics, rendering, and the ONNX policy runner *inside* the node), perception, and fusion |
| Python | Planner, mission logic, `dog_commander`, Bird flight behaviour, launch, and evaluation |
| Fusion | `elevation_mapping_cupy` first, with a custom `grid_map` node as fallback; `robot_localization` for the Dog pose; `apriltag_ros` on the Bird's camera |
| Messages | Standard types wherever possible (`grid_map_msgs/GridMap`, `nav_msgs/Odometry`, `nav_msgs/Path`, `sensor_msgs/*`). The only custom types are the `Jump` action and the `RouteDecision` message, in `dog_bird_interfaces` |

## Rules that are easy to break

These are anti-goals in the design. Violating them invalidates the results.
- **No ground truth at run time.** True poses and terrain go only under `/ground_truth/...`, for evaluation. No runtime node subscribes to it. The Dog's pose comes only from the fusion filter. Two deliberate exceptions:
  - **The Bird's own pose** is ground truth with drift noise already added, published on `/bird/odom`.
  - **Oracle mode** (`mode:=oracle`), for development only: just the `oracle_*` stand-in nodes may read ground truth, their output is labelled ORACLE everywhere, and evaluation and the showcase video must run in real mode.
- **No hardcoded terrain.** Gap geometry, take-off points, and landing targets must be measured by the robots, never authored. Only the target coordinate and the candidate route waypoints are authored.
- **Actuator realism.** The Go2 model's limits must match the real robot: hip and thigh 23.5 N·m, knee 45 N·m, and the joint ranges from Unitree's go2_description URDF (front and rear thighs differ; the spec-sheet ranges use another convention). All in `config/robots/go2_edu.yaml`. Use Unitree's own model, not MuJoCo Menagerie's.
- **The visibility rule.** From the take-off pose, the Dog's sensors may see the near edge but must not be able to measure the landing. Generated worlds that fail the automatic check are rejected.
- **Test existing models first, then train.** At each stage, test the off-the-shelf candidate against written pass criteria before training or building our own (spec `14-delivery-stages.md`, "Test existing models first"). A failed test still gets recorded as a baseline.
- **The design must not depend on EDU-only extras.** It has to work LiDAR-only, as on a Go2 X.

## Conventions

- **Namespaces and frames:** namespace topics under `/dog/...` and `/bird/...`, and prefix TF frames (`dog/base_link`, `bird/base_link`).
- **Sim time:** `use_sim_time: true` everywhere, with `/clock` from the simulator node.
- **C++ nodes** are written as `rclcpp_components` but run as separate processes. Compose them into one container only if measurements justify it.

## Machine

- **Hardware:** Ryzen 5 7600, 30 GB RAM, RTX 3080 (10 GB), Pop!_OS 24.04.
- **GPU:** never run training and the live demo at the same time; they compete for GPU memory.
- **Large data** (bags, datasets, checkpoints, videos) goes under one data directory, so it can move to the spare `sda2` partition.
- **Exception: review media is kept in git** (user decision). It stands in for CI artifacts until CI/CD exists. Once CI exists, its artifacts become the proof, and this convention should be revisited.
  - **Where:** each feature's photos and short videos go in `docs/media/<date>_<feature>_<commit>/`.
  - **The folder's README is a verification record.** It states the commit the media was rendered from, the full test-suite result at the branch tip (actually run, not assumed), what to look for in each file, and a PASS or FAIL verdict. It also says how to regenerate the files.
  - **Keep files small.** `.gitignore` allows `*.mp4` only under `docs/media/`.
