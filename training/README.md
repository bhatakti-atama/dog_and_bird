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
`is_failure_contact_geom` in `dogbird_training/jump_rules.py`, and pinned by
`tests/test_jump_rules.py`. **Plan 2's evaluation uses the same function**, so its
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

## Stand-jump task: GPU memory (Plan 2, Task 4)

`DogBird-GO2-StandJump` initially defaulted to **`num_envs = 1024`** with Unitree's rough-task
buffer settings (`njmax = 1500`, `ccd_iterations = 500`): 6.1 GB peak for the whole card,
0.39 s per iteration; 2048 ran out of memory. Details:
[experiments/gpu_memory_stand_jump/README.md](experiments/gpu_memory_stand_jump/README.md).

Because Plan 2's terrains use only 1–3 boxes per sub-terrain, switching `stand_jump.py` to
Unitree's flat-task settings (`njmax = 300`, `ccd_iterations = 50`, `contact_sensor_maxmatch = 64`)
reduced memory enough to run **`num_envs = 4096`** on the RTX 3080 (measured 2026-11-28,
`nefc = 8/300`, `nacon = 6651/196608`, 2010 MiB desktop baseline):

| num_envs | njmax | Peak GPU memory (whole card) | Mean iteration time | Throughput |
| --- | --- | --- | --- | --- |
| 1024 | 1500 | 6104 MiB | 0.388 s | ~63k steps/s |
| 2048 | 300 | 4196 MiB | 0.593 s | 82,956 steps/s |
| **4096** | **300** | **5894 MiB** | **0.848 s (0.61 s in `vertical_v5`)** | **115,973–160,384 steps/s** |

Plan 5's 20 cm rough-cell landings must re-check `njmax` and `num_envs`.

With zero actions the Go2 sags from 0.32 m to about 0.23 m and creeps about 13 cm, with
Unitree's position actuators and with our DC motors alike (checked 2026-11-28): Unitree's PD
gains don't hold the default pose on their own. A policy compensates; until it does,
`moved_before_go` and `failure_contact` end most zero-action episodes, as they should.

## Stand-jump rewards: tuning record (Plan 2, Task 5)

Every weight change, with its reason. **mjlab multiplies every reward by the step (0.02 s)**
(`mjlab/managers/reward_manager.py:39`), so a weight `w` on a one-off event is worth
`0.02 w`, and a termination at −200 costs −4. The contact rule and the limits are never
touched to help learning.

| Check (500 iterations, 1024 envs) | Change | Result |
| --- | --- | --- |
| 1 | Plan's starting weights | Stands still all episode: every episode times out, nothing lands. Progress shaping is weak (the Dog stands ~1 m from the target) against −4 for any failure |
| 2 | + `toward_target` (+1.0: base speed toward the target, 0–1.5 m/s, after go, before landing); `is_terminated` −200 → −50; `landed` 20 → 50 | Ends every episode in ~7 steps by `failure_contact`: with per-step penalties, dying early beat living |
| 3 | `is_terminated` back to −200 | Stands still again |
| 4 | `landed` 50 → 1500 (+30 one-off, after finding the dt scaling) | Stands still; no robot ever lands, so the bonus is never seen |
| 5 | Terrain: random drop's ceiling grows with difficulty, 0.10 m at level 0 to 0.40 m at the top (`random_drop_max_by_difficulty`) | Still no landings in 500 iterations; `toward_target` rising slowly (0.057 → 0.091) |
| 6 | 2000 iterations of check 5 | Stopped at 1140: still no landings; `toward_target` flat at ~0.09 |
| 7 | Action scale 0.25 → 0.5 (a jump needs ~0.8 rad of knee extension, an action of ~3 at 0.25); + `flight` (+5: all four feet off the ground after go, before landing) | Every episode ends in ~7 steps by `failure_contact`: per-step penalties again made dying early pay |
| 8 | + `alive` (+2 per second) | Episodes survive (~200 steps) but the policy hops in place to farm `flight`; nothing lands |
| 9 | `flight` weighted by speed toward the target; 1000 iterations | No landings. Video: the Dog leans its body over the edge to raise `target_progress` and never commits: any real attempt risks a knee touch (−4 plus the lost `alive` reward) |

**Outcome (user decision, 2026-11-28):** learning the jump and the gap at once doesn't work: the
edge makes every attempt dangerous, so the policy never practises jumping. Training is now
staged: a vertical jump on flat ground, then a broad jump on flat ground, then the gap, each
stage warm-starting the next (same network inputs and outputs throughout). See Plan 2's
"Revision 1".

## Staged training record (Plan 2 Revision 1, Task 7)

| Run | Stage | Change | Result |
| --- | --- | --- | --- |
| vertical_v1 | Vertical, 1000 iterations | Starting weights (`air_height` +50, fixed `landed` +30 after any flight phase) | Reward hack: `jump_success` 0.85 and `landed` 0.97, but `peak_height` 3 mm. A brief loss of foot contact counted as flight, and the fixed bonus paid for it |
| vertical_v2 | Vertical, 1000 iterations | A landing needs ≥ 5 cm of base rise first (`min_flight_rise`, both flat stages); the vertical landing bonus scales with the peak rise (`landed_height`, 0.30 m → +30) | **Real jumps.** Mean peak base rise 0.15–0.18 m from iteration 400; `landed` 0.92, `jump_success` 0.77 at iteration 999. Checkpoint `go2_jump_vertical/vertical_v2/.../model_999.pt` |
| vertical_v2, measured | 1024 trials, deterministic (media `docs/media/2026-11-28_plan-2-vertical-jump_1af5b02/`) | — | Mean peak rise 14.7 cm, max 20.1 cm, all landed; but it **keeps hopping and turning** after landing. The logged success was wrong: "stable" only checked uprightness |
| vertical_v3 | Vertical, 1000 iterations | Stable = upright throughout, and after 0.5 s to absorb the impact, all four feet down and base < 0.3 m/s (`jump_rules.SETTLE_TIME_S`, `STILL_SPEED_MAX`); + `settle` (−1: base motion after landing) | **Collapsed:** episodes end in ~0.56 s (moving before go, falls, knee touches), nothing lands. The squared-speed penalty after landing made ending the episode cheaper than landing |
| vertical_v4 | Vertical, 1000 iterations, **from vertical_v2** | `settle` becomes bounded and positive: +2 × exp(−(\|v\|² + ¼\|ω\|²)/0.25) after landing | Jumps and lands (`landed` 0.95–0.99, peak rise 0.11–0.15 m) but **`jump_success` exactly 0 for all 1000 iterations**; `settle` earns ~0.1 of its 2.0 per second, so the Dog is still moving after landing |
| vertical_v5 | Vertical, 600 iterations, **from scratch** (4096 envs) | `clip_actions = 6.0`; `hold_still` drops joint-pose penalty; `at_target` requires `feet_down` and `ang_vel < 0.5`; `settle` 2 → 4; `JumpCommand` tracks continuous `stable_since` (no one-step bounce latch); `njmax = 300`, `ccd_iterations = 50`, `num_envs = 4096` | 59M steps in 6m 04s (`160k steps/s`). 1024 trials, deterministic (`docs/media/2026-11-28_plan-2-vertical-jump_ef1be4e/`): `landed` **100%**, **mean peak rise 20.9 cm (max 34.7 cm)**, `jump_success` **1.1%** (`mean_successful` 22.7 cm); most trials still bounce or drift (`entropy_coef = 0.01` pushed `action std` to 1.48 and `settle` saturates near 0) |
| vertical_v6 | Vertical, 600 iterations, **from scratch** (4096 envs) | Stability reward pack (`settle = 6.0` multi-scale, `stand_pose = 2.0`, `post_land_target = 6.0`, `at_target = 4.0`, `success_bonus = 2000.0`, `alive = 0.5`, `upright = −2.0`, `body_ang_vel = −0.05`, `landed_height = 2500.0`) + `entropy_coef = 0.002` | Collapsed to standing still (`Mean action std` 0.02, `peak_height` 0.0000): `entropy_coef = 0.002` decayed exploration before a cold policy cleared `min_flight_rise = 0.05` |
| vertical_v7 | Vertical, 600 iterations, **from vertical_v5** (4096 envs) | Same stability reward pack + `entropy_coef = 0.002`, warm-started via `make_init_checkpoint` from `vertical_v5/model_599.pt` | In 6m 21s: `landed` **100%**, peak 22.7 cm (max 26.8 cm), dead-still landing (`lin` 0.001 m/s, `ang` 0.002 rad/s, `all4` 1.00); `succ` **0.11** only because landing distance (`0.231 m` mean) exceeded `0.15 m` tolerance before `post_land_target` finished converging |
| vertical_v8 | Vertical, 600 iterations, **from vertical_v7** (4096 envs) | Continued 600 iterations with the same stability rewards (`6m 10s`) | **1024 trials, deterministic (`docs/media/2026-11-28_plan-2-vertical-jump_7c78f49/`):** `landed` **100.0%**, `jump_success` **98.6%**, **mean peak rise 31.2 cm (median 31.7 cm, max 34.7 cm)**, mean final distance **4.9 cm** (`p90` 6.4 cm), `lin` 0.004 m/s, `ang` 0.032 rad/s; legs still crooked (`lr_rms ≈ 2.1`) |
| vertical_v9 | Vertical, 600 iterations, **from vertical_v8** (4096 envs) | + `leg_symmetry = 3.5` (L–R mirror sync), `hip_neutral = 2.0`, `stand_pose = 4.0` (multi-scale, `fine_std = 0.28 rad` for rough-cell slack, active pre-`go` and post-land), `body_ang_vel = -0.10`, `action_rate_l2 = -0.08` (`6m 18s`) | `landed` **100%**, peak 28.7 cm; pre-jump `lr_rms` cut `2.1 → 0.59`, landed `2.07 → 1.16`, `hip_neutral` single-scale flat at `0.12` |
| vertical_v10 | Vertical, 1000 iterations, **from vertical_v9** (4096 envs) | Multi-scale `hip_neutral = 2.5`; `stand_pose = 6.0`; `leg_symmetry = 5.0` (`10m 27s`) | **1024 trials, deterministic:** `landed` **100.0%**, `jump_success` **94.73%**, peak **21.7 cm** (max 28.0 cm), pre-jump `lr_rms` **0.41**; inherited rear-leg split persisted because `distribution.std_param` on individual joints had decayed to `0.0072` |
| vertical_v11 | Vertical, 800 iterations, **from scratch** (4096 envs) | `entropy_coef = 0.0045` (`8m 23s`) | Perfect symmetry (`leg_symmetry` 4.93/5.0, `hip_neutral` 2.48/2.5) at `std = 0.23`, but stayed grounded (`peak_height = 0.0001`): never cleared `min_flight_rise = 0.05` |
| vertical_v12 | Vertical, 800 iterations, **from vertical_v10** (4096 envs) | `make_init_checkpoint` clamps `distribution.std_param >= 0.35`; `entropy_coef = 0.003` (`8m 37s`) | **1024 trials, deterministic:** `landed` **100.0%**, `jump_success` **99.5%**, **mean peak rise 25.3 cm (median 25.6 cm, p90 27.1 cm, max 28.9 cm)**, pre-jump/air `lr_rms` **0.287 / 0.303**. Checkpoint `go2_jump_vertical/vertical_v12/2026-11-28_22-41-36_seg0/model_799.pt` |
| distance_v5 | Distance, 1000 iterations, **from vertical_v12** (4096 envs) | Flat-top FOC/PMSM curve (`saturation_effort = 2 * torque_nm`), `soft_joint_pos_limit_factor = 0.98`, RSL-RL left–right mirror symmetry (`use_data_augmentation=True, use_mirror_loss=True`), removed `leg_symmetry`/`hip_neutral` reward bloat, `nconmax=24`, `num_cols=1` (`17m 00s`, 0 crashes) | **1024 trials, deterministic (`docs/media/2026-11-29_plan-2-distance-jump_e639001/`):** `landed` **95.3%**, flat-rule `jump_success` **94.3%**, airborne `lr_rms` **0.060 rad** (~5× cleaner than `v12`), `joint_pos_limits` `-0.037` (43× lower). Bounded across solid virtual gap (`virtual_gap_touch_rate = 80.9%`) |
| gap_v1 / gap_v2 | Gap, 1000 iters each (4096 envs) | `gap_v1` (from `distance_v5`, `action_rate_l2=-0.05`): exposed oscillation hack on positive-only `toward_target`/`flight`. `gap_v2` (from `vertical_v12`): replaced with high-water-mark `best_progress`/`air_progress` | `gap_v2` eliminated oscillation hack, but 57/64 died by 0-N `failure_contact` at `dx = 0.08 m` on takeoff platform (`spawn_before_edge = 0.50 m`) |
| gap_v3 | Gap-Soft, 3000 iterations, **from vertical_v12** (4096 envs) | `0.30 m ± 0.08 m` takeoff spawn; `DogBird-GO2-StandJump-Soft` (`-50.0` contact penalty + `in_pit` termination, strict 0-N `jump_success` & curriculum) (`~58m`, 0 crashes) | **First real-gap breakthrough (`docs/media/2026-11-29_plan-2-gap-jump_792dcd7/`):** strict 0-N eval `0.10 m` **93.8%**, `0.20 m` **78.1%**, `0.30 m` **65.6%**, `0.40 m` **42.2%**, `0.50 m` **26.6%**, `0.60 m` **25.0%**, airborne `lr_rms` **0.081 rad** |
| **gap_v4 (final Plan 2)** | **Strict 0-N Gap**, 4000 iterations, **from gap_v3** (4096 envs) | Hard 0-N `failure_contact` termination, `entropy_coef = 0.001`, `max_init_terrain_level = 5` (`~75m`, 0 crashes) | **640-trial strict 0-N eval (`docs/media/2026-11-29_plan-2-gap-jump_4655dfb/`):** **84.7% overall** across `0.10–1.00 m`, airborne `lr_rms` **0.081 rad**, `0.80 m` & `1.00 m` strict 0-N videos. Policy: `$DOGBIRD_DATA/logs/rsl_rl/go2_stand_jump/gap_v4/2026-11-29_18-23-24_seg0/policy.onnx` |

## Official Plan 2 jump envelope (Task 10: CPU MuJoCo ONNX vs Warp vs PIE)

50 trials per cell (`config/jump_envelope.yaml` generated from CPU MuJoCo ONNX only; bold = ≥90% passing envelope). 35/40 cells agree between CPU and Warp within ≤10 pp; all passing cells agree within 0–4 pp.

| Gap width (m) | drop 0.05 (CPU / Warp / PIE) | drop 0.15 (CPU / Warp / PIE) | drop 0.25 (CPU / Warp / PIE) | drop 0.40 (CPU / Warp / PIE) |
| --- | --- | --- | --- | --- |
| 0.10 | **100%** / 100% / 15% | **100%** / 98% / 100% | 0% / 0% / 100% | 0% / 0% / 100% |
| 0.20 | **98%** / 100% / 0% | **98%** / 98% / 15% | 48% / 60%\* / 80% | 0% / 0% / 100% |
| 0.30 | 76% / 82% / 0% | **90%** / 94% / 0% | 88% / 82% / 5% | 64% / 54% / 95% |
| 0.40 | **100%** / 100% / 0% | **100%** / 100% / 0% | **100%** / 98% / 0% | **92%** / 88% / 0% |
| 0.50 | **100%** / 100% / 0% | **100%** / 98% / 0% | **96%** / 100% / 0% | **94%** / 96% / 0% |
| 0.60 | **100%** / 100% / 0% | **100%** / 100% / 0% | **100%** / 100% / 0% | **100%** / 98% / 0% |
| 0.70 | **94%** / 90% / 0% | 80% / 74% / 0% | 78% / 82% / 0% | 76% / 76% / 0% |
| 0.80 | 78% / 62%\* / 0% | 44% / 60%\* / 0% | 54% / 52% / 0% | 40% / 50% / 0% |
| 0.90 | 12% / 16% / – | 26% / 28% / – | 22% / 38%\* / – | 26% / 14%\* / – |
| 1.00 | 2% / 2% / – | 0% / 6% / – | 2% / 6% / – | 2% / 2% / – |

\* Flagged >10 pp CPU–Warp difference (all 5 are in the transition/failure zone, none in the ≥90% envelope). **Headline result:** **0.70 m** max passing gap (at 0.05 m drop) and **0.60 m at 100%** across all four drops — exceeding Plan 2's ≥0.50 m keep-Go2 threshold.

## Walking policy baseline & `DogBird-GO2-Walk` (Plan 3, Task 1)

Tested `parkour_mjlab` PIE first against the Plan 3 Task 1 gate (walk 1.5 m to a commanded take-off pose within ≤ 0.10 m and hold still at < 0.05 m/s on ≥ 9/10 trials):

| Policy | 10-trial gate | Mean pos error | Mean 2 s hold speed | 6-scenario nav suite | Step time (p50 / p95) |
| --- | --- | --- | --- | --- | --- |
| `parkour_mjlab` PIE | **2/10 FAIL** | 0.101 m | 0.002 m/s | **0/6** (no `vy`, no reverse, low-speed stall) | 0.44 / 0.93 ms |
| **`DogBird-GO2-Walk` (`walk_v1`)** | **10/10 PASS** | **0.062 m** | **0.025 m/s** | **6/6 PASS** (straight, offset, 90° turn, sidestep, backup, L-detour) | **0.15 / 0.17 ms** |

- `walk_v1` trained in **27m 11s** (4096 envs × 3000 iters, `rel_standing_envs=0.15`, real DC-motor limits from `go2_entity_cfg()`). ONNX: `$DOGBIRD_DATA/logs/rsl_rl/go2_walk/walk_v1/2026-11-30_00-51-48_seg0/policy.onnx`. Media: [docs/media/2026-11-30_plan-3-walk-v1/](../docs/media/2026-11-30_plan-3-walk-v1/README.md).
- Rough-terrain spot check (`eval/walk_vs_pie_rough.py`): `walk_v1` (flat-trained) crosses 4 cm rubble (`5.14 s`) and never falls on 8 cm rubble/steps, while PIE crosses 8 cm rubble/steps faster (`3.1 s`). Train a rough-terrain walker in Plan 5 alongside rough-landing jumps.

## Plan 5: Rough-landing jump policy (`rough_v4`), 3D envelope & rough walker (`walk_rough_v2`)

- **Baseline gate (2026-11-30):** Both `gap_v4` (`17.2%` at `0.04 m` rough, `2.2%` at `0.08 m` rough, `83.9%` on Stage 2 real `.npz` maps) and `parkour_mjlab` PIE (`0–5%` at `0.40–0.60 m` rough) failed (`docs/experiments/2026-11-30-plan-5-rough-baseline-gate.md`).
- **GPU benchmark (`10 cm` vs `20 cm`):** `rubble_patch_size = (1.8, 1.8)` (~5.5× fewer geoms) lifted `20 cm` rough training to **`2048` envs** (`5,482 MiB` peak, `45,830 steps/s`, `nefc_max = 24/300`, 0 crashes). `10 cm` fit at `1024`/`2048` envs (`6.8`/`9.6 GB`) but was 2× slower (`20–22k steps/s`). Details: [experiments/gpu_memory_rough_jump/README.md](experiments/gpu_memory_rough_jump/README.md).
- **Training record (`DogBird-GO2-StandJump-Rough`, calibrated `map_synthesis.py`):**
  - `rough_v1` (1500 iters, `keep_normalizer=False`): reset `obs_normalizer` collapsed `terrain_levels` to `1.80` (`8.3%` flat).
  - `rough_v2` (1500 iters, `_sanitize_kept_normalizer`): `terrain_levels = 2.34` still trapped below `0.40 m` (`37.2%` flat, `28.9%` real maps).
  - `rough_v3` (4000 iters, curriculum-free `8 × 4` uniform grid + `feet_planted = +3.0`): `76.1%` flat, `59.4%` at `0.04 m` rough, `59.4–60.6%` real maps; `0.08 m` (`16 cm` peak-to-peak) hit physical knee-clearance limit under strict 0-N.
  - **`rough_v4` (final Plan 5, 2000 iters from `rough_v3`, `0–5 cm` fallback band, `hold_still = -4.0`, 0 crashes):** `86.7%` flat, `60.6%` at `0.04 m` rough (3.5× over `gap_v4`), `72.8%` with `0.06 m` lip, `0/180` `moved_before_go`, **`0.055 cm`** live CPU–Warp rough-landing parity. ONNX: `$DOGBIRD_DATA/logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx`.
- **Official 3D CPU MuJoCo envelope (`config/jump_envelope.yaml`, 105 cells × 50 trials, calibrated map noise, strict 0-N):** `≥ 90%` up to **`0.50 m`** (`0.15/0.25 m` drops) on both `0.00 m` and `0.02 m` rough; closed Plan 2's short-gap/deep-drop OOD cells (`0.10–0.30 m` now `90–100%`).
- **Rough-terrain walker (`DogBird-GO2-Walk-Rough`, `walk_rough_v2`, 1500 iters, 18m 16s, 0 crashes):** **10/10** waypoint gate (`0.051 m` err, `0.0047 m/s` hold, `0.15 ms/step`) and **3/3** rough traversal (`rubble_4cm` `4.68 s`, `rubble_8cm` `6.58 s`, `step_8cm` `8.06 s`, 0 falls). ONNX: `$DOGBIRD_DATA/logs/rsl_rl/go2_walk_rough/walk_rough_v2/2026-12-01_01-41-49_seg0/policy.onnx`.

## Open items for later plans

- **Resolved in Plan 12 (Stage 10 — Active Bird perception, banked/chained parkour, sim-to-real hardening & RunPod teardown, 2026-12-15):**
  - Baseline gate (`docs/experiments/2026-12-14-plan-12-baseline-gate.md`): zero-shot Stage 8a/8b policies dropped to `0%` under `sim2real_dr` (`20 ms` delay + `±10%` torque + `μ=0.40`) and `0%` on `±15°` banked landings.
  - Added analytic `BankedChainedTerrainCfg`, `DelayedJointPositionAction`, `Sim2RealPerturbCfg`, `DogBird-GO2-Sim2Real-Parkour`, and `DogBird-GO2-Sim2Real-StepUp` (verified `< 2.0 cm` CPU–Warp parity under `20 ms` delay + `+15°` banked landing in `tests/test_sim2real_parity.py`, no payload randomization).
  - Trained locally on RTX 3080 (`$0.00` RunPod spend): `sim2real_parkour_v2_s42/s43/s44` (**`95.0%` 3-seed IQM** on `delay_20ms`, `s42` `100%` `20/20`, `70%` on combined `sim2real_dr`, `0/60` body contacts on `±15°` banked landings, `< 2,780 W`) and `sim2real_stepup_v1`. Verified live `mode:=real` `MISSION_COMPLETE` (`sim2real_perturb:=true`, `0-N`, `0` GT subs) on Go2 EDU (`0.477 m`, `2,028 W`) and Go2 X LiDAR-only (`0.404 m`, `2,214 W`), deleted RunPod volume `kxhrf5n251` (`$0.00/mo`). Evidence: `docs/experiments/2026-12-14-milestone2-evidence-report.md`.
- **Resolved in Plan 11 (Stage 9 — Continuous `4 cm` `<hfield>` biomes & offline Blender 4.0.2 replay, 2026-12-14):**
  - Added `ContinuousHfieldBiomeCfg` (`desert_canyon`, `alpine_scree`, `urban_rubble`, $C^1$-smooth spectral relief), native binary float32 `.bin` heightfields (`write_hfield_bin`, `0.0 mm` quantization error), and `DogBird-GO2-HfieldParkour` / `HfieldStandDrop` / `HfieldStepUp` (`0.12 m` Warp grid to prevent 50-triangle overflow).
  - CPU–Warp `<hfield>` drop-settle (`< 2.0 cm` on all 3 biomes) and `mj_ray` (`< 0.01 cm`) passed; live-jump diverged `9.72 cm` (`ccd_hfield_kernel` 3–6 vs CPU 12–17 contacts). Local RTX 3080 (`$0.00`) ablation (`hfield_drop_v1_clean`, 300 iters @ `50.7k steps/s`) confirmed Warp `<hfield>` fine-tuning regresses CPU `4 cm` `<hfield>` (`60.0% → 33.3%`), so Stage 6/8a box-trained specialists remain the active policies.
  - Verified live `mode:=real` `MISSION_COMPLETE` on `desert_edu` (`0.319 m`, `1,913 W`), `desert_go2x` (`0.537 m`, `1,906 W`), and `alpine_edu` (`0.464 m`, `1,852 W`), all `0-N` with `0` GT subs, plus 2-stage headless **Blender 4.0.2 EEVEE** replay (`blender_replay.py`, `3/3` unit tests). Evidence: `docs/experiments/2026-12-10-plan-11-stage9-evidence.md`.
- **Resolved in Plan 10a (Stage 8a — Upright run-up hurdle & rough step-up live `mode:=real` showcase, 2026-12-09):**
  - Added `±10 cm` longitudinal height-map edge-shift DR (`map_synthesis.py`), explicit `spawn_before_edge = 2.2` alignment (`RunUpGapTerrainCfg`), hard anti-crouch termination (`crouch_in_approach`, `base_z < 0.24 m`), `approach_base_height = -120.0`, `approach_flat_orientation = -45.0`, `hip_neutral = 2.0`, and `mirror_loss_coeff = 0.25`.
  - Trained upright rough runner **`run_v5`** (`DogBird-GO2-RunBeam`, local RTX 3080, `z = 0.31–0.34 m`, `fell_over = 0.000`) and two dedicated RunPod RTX 4090 (`4,096` envs) specialists: **`runup_clean_hurdle_v2`** (`DogBird-GO2-RunUpHurdle`, Stage 1 + Stage 2 `entropy_coef = 0.0002` polish → **`10/10` strict 0-N** on `0.90 m + 0.14 m` hurdle, `z = 0.334 m`, pitch `-9.1°`) and **`runup_clean_stepup_v1`** (`DogBird-GO2-RunUpStepUp`, `nconmax = 48` → **`10/10` strict 0-N** on `+0.38 m` rough ledge, `18/20 = 90%` at `+0.40 m`, `z = 0.362 m`, pitch `+3.4°`, `2,250 W`).
  - Added 6th ONNX slot (`runup_stepup_onnx`) + calibrated uncertainty clamp (`[0.01, 0.025]`) in C++ `PolicyRunner` (eliminating `+250 σ` `EmpiricalNormalization` OOD spikes on shadowed pit cells); verified live `mode:=real` `MISSION_COMPLETE` with strict 0-N contact on both Go2 EDU (`0.083 m` err, `2,263.7 W`) and Go2 X LiDAR-only (`0.168 m` err, `2,578.9 W`), plus 8 synchronized `1280×720 @ 30 fps` showcase reels. Evidence: `docs/experiments/2026-12-07-plan-10a-stage8a-evidence.md`.
- **Resolved in Plan 9 (Stage 7 — RunPod burst training, run-up parkour, dynamic running & autonomous fall recovery, 2026-12-07):**
  - Baseline gate (`docs/experiments/2026-12-05-plan-9-baseline-gate.md`): existing policies scored `0/80` across all five Stage 7 regimes.
  - Trained on RunPod RTX 5090 / RTX PRO 4500 Blackwell (`4,096–8,192` envs, `$0` local 3080 pre-flight via `preflight_check.py`, persistent Warp/Inductor caches): **`recover_v2`** (`100%` `30/30` self-righting, `1.30 s` mean, `2,298.5 W < 3,000 W`), **`runup_v2`** (`100%` `30/30` strict 0-N clearance across `0.90 m + 0.14 m` hurdle, `1.00 m` drop, `+0.35 m` step-up; `runup_v1_s42` `90%` at `2,709.7 W`), and **`run_v4`** (`1.44 m/s` rough running, `899.5 W`; narrow-beam traversal deferred to Plan 10 2D CNN+GRU).
  - Wired 5-policy C++ `PolicyRunner` (proprioceptive foot-height `FALL_RECOVERY` hysteresis), `8.0 × 8.0 m` fine fusion map, and coarse-map runway backfill; verified live `mode:=real` on Go2 EDU (`0.155 m` err, `0-N`, `1,738 W`) and Go2 X LiDAR-only (`0.374 m` err, `0-N`, `2,089.6 W`), `145/145` training + `67/67` ROS 2 tests PASS. Evidence: `docs/experiments/2026-12-07-plan-9-stage7-evidence.md`.
- **Cloud GPU training (RunPod RTX 5090, added 2026-12-05):** Automated full-lifecycle launcher in [`scripts/runpod_launch.py`](../scripts/runpod_launch.py), pod worker [`scripts/runpod_worker.sh`](../scripts/runpod_worker.sh), and sequential queue runner [`scripts/runpod_queue.py`](../scripts/runpod_queue.py) (setup guide: [`docs/runpod-training.md`](../docs/runpod-training.md)). Live smoke benchmark on `DogBird-GO2-StandJump-Rough` (`4,096` envs, `1× RTX 5090 32 GB`): **`154,768 steps/s` (`0.64 s/iter`, 100 iterations in 65 s)** — 3.38× local RTX 3080 (`45.8k steps/s` at `2,048` envs).
- **Resolved in Plan 8 (Stage 6 — Step-up ledge finale, all-rough terrain & canyon visuals):**
  - Baseline gate (`docs/experiments/2026-12-04-plan-8-step-up-baseline-gate.md`): `rough_v4` scored `0/160` on step-ups, PIE scored `100%/90%` at `0.15 m` and `30%/50%` at `0.20 m`, and `walk_rough_v2` passed `10/10` on `±0.02 m` all-rough plateaus (`0.082 m` err).
  - Unified-MLP negative result: both `unified_z0_v2` (from scratch, 6,500 iters) and `unified_v3` (warm-started from `rough_v4`, 2,800 iters) regressed drop-down success from `90–100%` to `34–75%` due to opposing motor synergies (pitch-forward drop-down vs pitch-back vertical step-up).
  - User-approved **dual-skill ONNX dispatch** (`PolicyRunner` dispatches `stepup_v2` when `target.z > takeoff_ground_z + 0.05`, keeping `rough_v4` untouched for 0% drop-down regression; identical 596-float ABI, `< 2 cm` CPU–Warp parity on both `drop_down` and `step_up`). `stepup_v2` (2,500 total iters on `DogBird-GO2-StepUp`, `num_envs = 1024`, 0 crashes) achieved **`92–100%` 0-N upright landings** on `+0.15–0.20 m` ledges (`rough ∈ {0.00, 0.02} m`, `max_p = 2575–2696 W < 3000 W` on rough; `30–76%` strict 2.0 s continuous 4-foot contact hold). Evidence: `docs/experiments/2026-12-04-plan-8-stage6-evidence.md`.
- **Resolved in Plan 7a/7b (Stage 5 Milestone 1 proof):** Evaluated `rough_v4` vs `Bird-only`, `Dog-only`, and `parkour_mjlab` PIE on `N = 100` randomized rough drop-down worlds (`81.0%` Fused vs `0.0%` Bird-only / `0.0%` Dog-only / `0.0%` PIE; median GRF `3.67 BW`, max power `2769 W < 3000 W`) and `N = 30` live ROS 2 `mode:=real` episodes (`80.0%` Go2 EDU, `60.0%` Go2 X LiDAR-only, `0/30` GT violations, max `2518 W`); full report in `docs/experiments/2026-12-03-stage5-evidence-report.md`.
- **Resolved in Plan 5:** *Ray probes at cell seams* — added `1e-6 m` cell overlap in `terrains.py` (`0.055 cm` live rough CPU–Warp parity). *Constraint reservation & rough-terrain VRAM* — `rubble_patch_size = (1.8, 1.8)` + `njmax = 300, nconmax = 24` fits `2048` envs at `5.48 GB`. *Rough-terrain walker* — trained `walk_rough_v2`.
- **Resolved in Plan 3 (Task 2):** *Edge-strike parity* — added `test_edge_strike_short_window_parity` (0.25 s controlled horizontal impact window in `tests/test_physics_parity.py`); CPU and Warp agree within `< 2 cm` (`PASS`).
- **Resolved in Plan 2:** *Smoke-task terrain layout* — `StandJump` terrains set `border_width = 2.0` and clean sub-terrain separation.

- **Intermittent Warp crash, worked around:** on 10 cm cells, about 1 run in 4 died with "Warp
  CUDA error 700: an illegal memory access", inside the ray-cast sensor's BVH code (`_ray_bvh`,
  or the mesh BVH build). It is not caused by graphs or cuBQL, nor by the known Warp BVH stack
  bugs. On 20 cm cells: 0 crashes in 13 runs. The exact bug is unknown. Diagnosis, reproducer
  and a draft upstream report are in [experiments/warp_crash/](experiments/warp_crash/README.md).
  Long training runs should still use `train_resumable.py`.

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
