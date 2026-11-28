# Training

The Go2 training environment for Dog & Bird. It runs in its own Python 3.11 uv environment
(`training/.venv`), outside ROS. Its only link to ROS is the exported ONNX policy.

## Pinned upstream

| Component | Source | Commit |
| --- | --- | --- |
| `unitree_rl_mjlab` | https://github.com/unitreerobotics/unitree_rl_mjlab | `f954f6e28d214153a340e43e475853cbcc16df88` (2026-11-25, "add h2 and h2x robot") |

Its `requirements/runtime.txt` pins mjlab 1.6.0, MuJoCo 3.11.0, MuJoCo Warp 3.11.0,
warp-lang 1.19.0, RSL-RL 5.4.2, and torch 2.9.1 (installs as `2.9.1+cu128`). Never upgrade
these one at a time.

## Setup

System packages (from the submodule's `doc/setup_en.md`):

```bash
sudo apt install -y libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev
```

Environment:

```bash
git submodule update --init training/third_party/unitree_rl_mjlab
cd training && uv python pin 3.11 && UV_HTTP_TIMEOUT=600 uv sync
```

The torch wheel and its CUDA libraries are about 3 GB. The default 30 s HTTP timeout
failed on the first try, so the longer timeout is set.

## Tests

```bash
cd training && uv run pytest -v          # all tests
uv run pytest -v -m "not gpu"            # skip tests that need the GPU
uv run pytest tests/test_environment.py::test_pinned_versions -v   # one test
```

## Data

All training logs and checkpoints go under `$DOGBIRD_DATA` (default `~/dogbird_data`),
never into git. `unitree_rl_mjlab`'s scripts write to `./logs`, so the submodule's `logs`
is a symlink to `$DOGBIRD_DATA/logs` (git ignores untracked files in the submodule).

## Smoke run: Go2 flat walking (Task 1)

```bash
export DOGBIRD_DATA=${DOGBIRD_DATA:-$HOME/dogbird_data}; mkdir -p "$DOGBIRD_DATA/logs"
cd training/third_party/unitree_rl_mjlab && ln -sfn "$DOGBIRD_DATA/logs" logs
uv run --project ../.. python scripts/train.py Unitree-GO2-Flat --env.scene.num-envs=2048 --agent.max-iterations=50
```

Measured 2026-11-27 on the RTX 3080 (10 GB):

| Task | num_envs | Iterations | Mean iteration time | Peak GPU memory (whole card) | Desktop baseline |
| --- | --- | --- | --- | --- | --- |
| `Unitree-GO2-Flat` | 2048 | 50 | 0.421 s (≈2.4 it/s) | 2535 MiB | 1592 MiB |

The training process itself used about 0.95 GB. The checkpoints were written to
`$DOGBIRD_DATA/logs/rsl_rl/go2_velocity/<timestamp>/model_49.pt`. Both CLI flags worked as written.

## Smoke run: Go2 on the gap terrain (Task 4)

```bash
cd training/third_party/unitree_rl_mjlab
uv run --project ../.. python -c "import dogbird_training.tasks, runpy, sys; sys.argv=['train.py','DogBird-GO2-GapSmoke','--env.scene.num-envs=1024','--agent.max-iterations=100']; runpy.run_path('scripts/train.py', run_name='__main__')"
```

**Current default (2026-11-28): 20 cm landing cells, `num_envs = 1024`.** Measured: 100
iterations, 6.8 GB peak for the whole card, 0.65 s per iteration, no crash. The switch from
10 cm cells, and the measurements behind it, are in
[experiments/gpu_memory/README.md](experiments/gpu_memory/README.md).

The first measurement, on the original 10 cm cells (2026-11-27), with a desktop baseline of
about 1.6 GB:

| num_envs | Result | Peak GPU memory (whole card) | Mean iteration time |
| --- | --- | --- | --- |
| 2048 | Warp CUDA out of memory during setup | 9751 MiB at failure | – |
| 1024 | Warp CUDA out of memory (CUDA graph creation) | 9764 MiB at failure | – |
| **512** | **100 iterations completed** | **6779 MiB** | **0.605 s** |

That was 4× fewer environments than the flat task (2048 at 2.5 GB). The follow-up experiment
found two causes:
- **The terrain's geom count:** 10 cm cells gave 11,068 geoms, against 2,848 with 20 cm cells.
- **The rough-terrain task setup itself:** even a flat landing caps at 2048 envs.

The 10 cm terrain also crashed intermittently; see the open items.

Warning seen in the GPU tests (MuJoCo Warp): "MULTICCD is enabled, but the scene contains CCD
pairs without multicontact support: [('CYLINDER', 'BOX')]. At most 1 contact will be generated
for these pairs." The cylinders are the Go2's hip, base and calf collision geoms, against our
terrain boxes. Task 5's parity check covers only a vertical, feet-first drop onto the middle of
a landing, with the rear `calf1` cylinders resting on boxes. It does **not** cover a body or knee
striking the landing's edge with horizontal velocity, which is the contact that defines jump
failure. See the open item below.

## Physics parity: Warp against CPU MuJoCo (Task 5)

`tests/test_physics_parity.py` drops the Go2 from 0.3 m above a gap-terrain landing, holds its
default pose for 1000 steps, and compares the settled base position in both backends. The
robot is built with mjlab's `Entity` (training's actuators, collisions and default pose), and
the model gets the gap task's `MujocoCfg`: 5 ms timestep, implicitfast, Newton, pyramidal cone.

Measured with a 2 cm tolerance:

| Seed | Difficulty | 10 cm cells (2026-11-27): base z, CPU–Warp distance | 20 cm cells (2026-11-28): base z, CPU–Warp distance |
| --- | --- | --- | --- |
| 0 | 0.0 | 0.178 m, 0.005 cm | 0.178 m, 0.001 cm |
| 1 | 0.5 | 0.002 m, 0.016 cm | 0.010 m, 0.107 cm |
| 2 | 1.0 | −0.144 m, 0.003 cm | −0.244 m, 0.189 cm |

On 20 cm cells the two engines differ by up to about 0.2 cm, against 0.02 cm before. That is
still 10× inside the tolerance. A likely reason, not verified: on coarser cells the feet rest on
fewer, larger boxes, so the final pose depends more on exactly which cell edges they touch.

## Off-the-shelf baseline: parkour_mjlab Go2 PIE on our gaps (Task 6)

| Component | Source | Commit |
| --- | --- | --- |
| `parkour_mjlab` | https://github.com/yhx1203/parkour_mjlab | `0e2cb60f4af9645ea9fc0a9645ae752129f80645` (2026-10-21) |

It has its own environment, `training/third_party/parkour_mjlab/.venv`, with mjlab 1.2.0,
MuJoCo 3.5.0 and onnxruntime 1.32.0 (CPU). The two environments exchange only plain MJCF
scenes and a CSV.

```bash
cd training/third_party/parkour_mjlab && uv venv --python 3.11 .venv && uv pip install --python .venv -e .
# Sanity check on PIE's own stairs scene (headless: the policy renders depth through EGL)
MUJOCO_GL=egl .venv/bin/python deploy/pie/sim2sim/go2_pie_sim2sim.py --checkpoint-file logs/rsl_rl/go2_pie/policy.onnx --headless --duration 20
# Export our scenes (main env), then sweep (PIE env). The sweep scenes have roughness 0, so
# their landing is flat whatever the cell size: the 20 cm switch doesn't change these results.
cd training && uv run python -c "from dogbird_training.scene_export import export_sweep; from pathlib import Path; import os; export_sweep(Path(os.environ.get('DOGBIRD_DATA', os.path.expanduser('~/dogbird_data'))) / 'offshelf/scenes')"
MUJOCO_GL=egl third_party/parkour_mjlab/.venv/bin/python offshelf/pie_gap_sweep.py --scenes "$DOGBIRD_DATA/offshelf/scenes"
```

**Sanity check (2026-11-27): it passed.** PIE climbed its stairs scene. The base reached
z ≈ 1.01 m on the 0.72 m landing (0.72 m plus about 0.29 m standing height), and PIE came
back down to x = 8.5 m. PIE's limits are real-robot limits: effort 23.5 / 23.5 / 45 N·m, and
joint ranges inside the URDF's (thigh capped at 2.2 rad).

**Harness control:** on a 0.01 m gap with a 0.05 m drop, PIE succeeded in 5 of 5 trials.
The terrain heights in PIE's model were checked by ray casting.

**Sweep (2026-11-27):** 20 trials per scene, start 1.0 m before the edge (±0.2 m in x and y),
commanded 1.0 m/s. Results in `$DOGBIRD_DATA/offshelf/pie_gap_sweep.csv`.

The failure-contact rule is the spec's ("no trunk or knee contact"). Trunk means the base and
hip collision geoms; knee means the thigh and upper-calf (`calf1`) geoms. It is coded once, in
`is_failure_contact_geom` in `offshelf/pie_gap_sweep.py`, and pinned by
`tests/test_pie_contact_rule.py`. **Plan 2's evaluation must use the same function**, so its
numbers compare like for like. The lower shank (`calf2`) and the feet may touch the terrain:
on PIE's own stairs, `calf2` brushes a stair nosing in runs that still complete the course.

Success rate:

| Gap width (m) | drop 0.05 | drop 0.15 | drop 0.25 | drop 0.40 |
| --- | --- | --- | --- | --- |
| 0.10 | 0.15 | **1.00** | **1.00** | **1.00** |
| 0.20 | 0.00 | 0.15 | 0.80 | **1.00** |
| 0.30 | 0.00 | 0.00 | 0.05 | **0.95** |
| 0.40–0.80 | 0.00 | 0.00 | 0.00 | 0.00 |

The first sweep used a stricter rule, in which any non-foot geom touching the terrain failed a
trial. Its results are kept in `$DOGBIRD_DATA/offshelf/pie_gap_sweep_strict_rule.csv`. Only two
cells differ: 0.10/0.05 was 0.10, and 0.30/0.25 was 0.00. So on these gaps the failures are
real trunk and knee contacts, not an artefact of the rule.

**Largest gap with success rate ≥ 0.9: 0.30 m, at a 0.40 m drop only.** By drop, the largest
such gap is: none at 0.05 m, 0.10 m at 0.15 m, 0.10 m at 0.25 m, and 0.30 m at 0.40 m. Every failure
was a trunk or knee contact; the time-out and fall checks come after the contact check, so they
almost never trigger. PIE walks into the gap rather than jumping. In the videos, deeper drops
help because the body falls clear of the landing's near edge.
This is an upper reference: PIE has a run-up (walking at 1 m/s), while our target is a
standing jump. Nothing PIE achieves here covers the design's 0.4–0.8 m gaps, which is the
evidence that we need to train our own jump policy (Plan 2).

## Open items for later plans

- **Edge-strike parity (before Plan 3 relies on parity):** the final review probed the base
  starting 0.35 m before the landing edge at 2 m/s. CPU and Warp diverged by 25.4 cm
  (difficulty 0.5) and 8.9 cm (difficulty 1.0), with hip, thigh and calf contacts on the edge.
  Both tumble into the pit, so this may be chaotic amplification rather than Warp's
  single-contact CYLINDER-BOX limit; the review couldn't tell which. Add a controlled
  single-strike case that compares a short trajectory window, not only the settled endpoint.
- **Smoke-task terrain layout (Plan 2):** `DogBird-GO2-GapSmoke` has no terrain border, and its
  6 rows sit end to end along x. Each landing runs into the next row's take-off face, a step up
  of up to 0.4 m. Set `border_width` and design the layout before training jumps.

- **Intermittent Warp crash, worked around:** on 10 cm cells, about 1 run in 4 died with "Warp
  CUDA error 700: an illegal memory access", inside the ray-cast sensor's BVH code (`_ray_bvh`,
  or the mesh BVH build). It is not caused by graphs or cuBQL, nor by the known Warp BVH stack
  bugs. On 20 cm cells: 0 crashes in 13 runs. The exact bug is unknown. Diagnosis, reproducer
  and a draft upstream report are in [experiments/warp_crash/](experiments/warp_crash/README.md).
  Plan 2's long training runs should still save checkpoints and be able to resume.
- **Ray probes at cell seams:** a ray straight down an exact seam or corner between landing
  boxes can slip through the floating-point crack and report the pit. Two tests probed exact
  seams after the switch to 20 cm cells, and now probe cell middles. The training height scan
  could rarely hit a seam too. If that ever matters (for the visibility check, say), make
  neighbouring boxes overlap by about 1e-6 m.
- **Constraint reservation (`njmax = 1500`) and the height sensors:** these are the remaining
  untested drivers of the rough-task memory cost. Lowering `njmax` might allow 2048 envs, but
  check for constraint overflow first.

## Resolved: Go2 joint ranges (Task 2 stop point, 2026-11-27)

`test_model_joint_ranges_within_config` failed against the spec-sheet ranges first written in
`config/robots/go2_edu.yaml`. **Decision (user):** use Unitree's go2_description URDF ranges.
The config now has separate `thigh_front` and `thigh_rear` groups, and the test passes. The
spec-sheet ranges were:

| Joint | Config (Unitree spec sheet) | `unitree_rl_mjlab` go2.xml | Unitree `go2_description` URDF | Unitree `unitree_mujoco` go2.xml |
| --- | --- | --- | --- | --- |
| hip (all) | −48° … 48° | −60° … 60° | −60° … 60° | −60° … 60° |
| thigh, front | −200° … 90° | −90° … 200° | −90° … 200° | −90° … 200° |
| thigh, rear | −200° … 90° | −30° … 260° | −30° … 260° | −30° … 260° |
| calf (all) | −156° … −48° | −156° … −48° | −156° … −48° | −156° … −48° |

Notes:
- Unitree's three model files agree with each other. Only the spec sheet differs.
- The thigh spans are all 290°. The front thigh is the spec range mirrored (a sign-convention
  difference). The rear thigh is offset by a further 60°, which points to a different zero
  reference per leg in the URDF.
- The hip difference (±60° against ±48°) is a real widening, not a convention difference.
- Torques: the URDF lists effort 23.7 / 23.7 / 45.43 N·m. `go2_constants.py` uses 23.5 / 23.5 / 45,
  which is ≤ the config, and `test_unitree_actuators_do_not_exceed_config` passes.

Sources: https://raw.githubusercontent.com/unitreerobotics/unitree_ros/master/robots/go2_description/urdf/go2_description.urdf,
https://raw.githubusercontent.com/unitreerobotics/unitree_mujoco/main/unitree_robots/go2/go2.xml
