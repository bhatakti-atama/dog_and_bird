# Plan 2 of 7: Jump Experiment Implementation Plan

> **Status: paused 2026-11-28, in Task 7** (user request), on branch `plan-2/jump-experiment` (not pushed), clean tree at `7862ed4` + this note. Executed with the `execute-plan` workflow; the ledger is `.agents/runs/2026-11-28-plan-2-jump-experiment/progress.md` (git-ignored; tasks with a `complete` line are done, and every `Ruling:` line is a decision to report). See "Resume here" below.

> **For Antigravity:** Use the `.agents/skills/execute-plan` skill (with `update_steps`, `invoke_subagent`, and `.agents/runs/`) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Go2 with its real torque, velocity and joint limits makes standing jumps across gaps onto flat, lower platforms, using a perfect height map, and we measure its jump envelope (largest gap × drop cleared with at least 90% success) in CPU MuJoCo, scored exactly as the PIE baseline was.

**Architecture:** Everything stays in `training/` (Python 3.11 uv environment, outside ROS):
- a new mjlab task, `DogBird-GO2-StandJump`, built on Unitree's Go2 entity and Plan 1's gap terrain, with a hold-then-go jump command and a landing target;
- one shared rules module that defines jump failure and success, used by training, by our evaluator, and by the PIE sweep;
- a CPU MuJoCo runner that plays the exported ONNX policy on the same exported scenes as PIE. Plan 3's C++ runner will copy its observation and torque code.

**Tech Stack:** Python 3.11 (uv), mjlab 1.6.0, MuJoCo 3.11.0, MuJoCo Warp 3.11.0, RSL-RL 5.4.2, PyTorch 2.9.1, onnxruntime, pytest.

**Spec:** [docs/specs/2026-11-27-bird-guided-blind-jump/](../specs/2026-11-27-bird-guided-blind-jump/README.md). The tasks argue mainly from `14-delivery-stages.md` (Plan 2's scope and the warm-start test), `06-dog-control.md` (policy inputs, envelope), `01-intent-and-scene.md` (jump success), and `10-constraints-and-go2.md` (actuator realism, targets). Read [the Plan 1 lessons](../lessons/2026-11-27-plan-1-training-foundations.md) and [training/README.md](../../training/README.md) first.

**Plan series:** Stage 0 is Plan 1 (done) and **Plan 2 (this plan)**. Plans 3–7 follow; see the spec's `14-delivery-stages.md`.

**Demo at the end of this plan:** a video of the Go2 holding still at the edge, getting "go", and jumping onto a lower platform it lands on and stands on. Next to it, the measured envelope table, in PIE's shape, with PIE's re-run numbers beside ours.

## Decisions in this plan

User decision (2026-11-28): **standing jumps only.** No running-jump measurement in this plan.

The rest are **agent-proposed defaults**, settling questions the spec leaves open. Each can be overruled before execution:

1. **Velocity limits get modelled (Task 1).** The spec's actuator-realism rule includes velocity limits, and Plan 1 modelled only torque and range. Unitree's go2_description URDF gives 30.1 rad/s for hip and thigh and 15.70 rad/s for the calf (checked 2026-11-28). The Go2's actuators become mjlab DC motors: full torque at standstill, falling linearly to zero at the velocity limit. No published Go2 torque-speed curve was found, so this is a **conservative** model, and the measured envelope is a lower bound with respect to it.
2. **Training and scoring use the same contact rule.** Any contact between a trunk or knee geom and the terrain, at any force, ends a training episode and fails a scored trial. The lower shank (`calf2`) and the feet may touch. This replaces Unitree's "non-foot contact above 10 N" for this task, so the policy never learns behaviour the scorer fails. It may slow early learning; the gap curriculum starting at 0.10 m covers that. Never loosen the rule to get learning going.
3. **The policy's inputs are Plan 5's inputs now.** The actor sees the height grid, a per-cell uncertainty channel (all zeros on a perfect map), and the landing target. This keeps the ONNX interface stable from Plan 2 through Plan 5, so Plan 5 fine-tunes rather than retrains.
4. **The jump waits for "go".** Each episode holds for 0.2–1.0 s with the go flag at 0, then sets it to 1. Moving off the spot before "go" ends the episode. This matches the mission, where the `Jump` action triggers the jump after the map freezes.
5. **Success means landing and standing.** These are the spec's four jump-success conditions (upright, no trunk or knee contact, within 15 cm of the landing target, stable for 2 s). The jump policy ends standing still. Walking stays a separate policy (Plan 3), so walking and jumping are two policies.
6. **Exit thresholds for the decision after Plan 2.** The headline number is the largest gap cleared at ≥90% at any swept drop:
   - **≥ 0.50 m:** keep the Go2 and the scene as designed;
   - **0.30–0.49 m:** keep the Go2 and shrink the scene's gaps;
   - **< 0.30 m** (no better than PIE): evaluate the As2 (`unitree_rl_mjlab` has an As2 config).

   The decision is the user's. This plan ends by presenting the data with a recommendation, then stops.
7. **The optional `Isaaclab_Parkour` test is skipped.** The spec says "only if cheap". It needs an Isaac Lab install and different physics, and its licence is GPL. It isn't cheap.
8. **PIE can't be warm-started.** Its actor is a depth CNN plus a GRU with a different input layout, so no weights map onto our MLP. Task 7 records this with the layer list as evidence and tests only our Plan 1 smoke checkpoint.
9. **Flat landings are one box.** With roughness 0 and no lip, the landing is a single box instead of a grid of 20 cm cells. Plan 1 showed that geom count drives GPU memory, so this should allow more robots. Rough landings (Plan 5) keep the cells.
10. **The CPU MuJoCo sweep decides the envelope.** PIE was scored in CPU MuJoCo, and Plan 3's demo will run in it. The same sweep also runs in Warp on the GPU, as a fast preview and a cell-by-cell cross-check of the two engines (user request, 2026-11-28).

## Resume here (paused 2026-11-28)

**Done** (each with a ledger `complete` line and a green full suite; 78 tests at the pause):
- Task 1: velocity limits, DC motors.
- Task 2: one-box flat landings, random drop, far-edge marker, lip guard.
- Task 3: the shared jump rules.
- Task 4: the `StandJump` env; 1024 envs fit (2048 runs out of memory).
- Task 5, as revised: the three stage tasks.
- Task 6: resumable training with `--init-checkpoint`.

**Task 7, in progress: the vertical stage isn't finished.** History, in `training/README.md` ("Staged training record"):
- **vertical_v1:** farmed a fixed landing bonus with 3 mm hops. Fixed with a 5 cm minimum rise and a height-scaled bonus.
- **vertical_v2:** real jumps, mean peak rise 14.7 cm, max 20.1 cm, over 1024 trials. But the Dog keeps hopping and turning after landing. Media: `docs/media/2026-11-28_plan-2-vertical-jump_1af5b02/` (verdict FAIL against the stage goal). The success check was also wrong: it only tested uprightness. Fixed: stable now means upright, and after 0.5 s all four feet down with the base below 0.3 m/s (`jump_rules.SETTLE_TIME_S`, `STILL_SPEED_MAX`).
- **vertical_v3:** a squared-speed `settle` penalty made dying early pay, and training collapsed. Fixed: `settle` is now a bounded positive reward.
- **vertical_v4** (from v2): lands 95–99% of the time, but `jump_success` is **exactly 0** for all 1000 iterations, and `settle` earns ~0.1 of its 2.0 per second.

**Next steps:**
1. **Check that success is reachable.** In `DogBird-GO2-JumpVertical`, with terminations off and the hold time set to 0, drop a Dog 10 cm after go with zero actions and watch `landed`, `failed` and `succeeded`, plus speed and distance to the target, over 3 s. A diagnostic script for this was written but stopped before it reported. Exactly zero successes suggests a bug or an unreachable condition, not only a weak reward; zero-action sag and creep are suspects. Make it a test.
2. Fix, then retrain the vertical stage (warm-start from v2 or v4). Expected result: one height spike, then a flat line.
3. Render its media folder with the same script (`render_vertical.py` in the v2 media folder; copy it and update the checkpoint).
4. Then the distance stage from the vertical result. `distance_v1` was started once and stopped at the user's request; nothing kept.
5. Then the rest of revised Task 7 (warm-start test for the gap stage), and Tasks 8–11.

**Checkpoints** (under `$DOGBIRD_DATA/logs/rsl_rl/go2_jump_vertical/`): `vertical_v2/2026-11-28_19-14-51_seg0/model_999.pt` (jumps, hops) and `vertical_v4/2026-11-28_19-41-45_seg0/model_999.pt`. Training logs are in the ledger directory (`t7_vertical*.log`).

**Training command pattern:**
`cd training && MUJOCO_GL=egl uv run python scripts/train_resumable.py <task> --total-iterations N --num-envs 1024 --run-name <name> [--init-checkpoint <model.pt>]`.
Never run two trainings at once.

## Revision 1 (2026-11-28, user decision): staged training

**Why.** Task 5's first form trained the jump and the gap at once. After 9 tuning checks
(recorded in `training/README.md`) no robot ever landed: the edge makes every attempt
dangerous (any trunk or knee touch ends the episode), so the policy learned to lean over the
edge for the progress reward and never practised jumping. The user's fix: learn the jump on
flat ground first, then add the gap.

**The stages.** All three share the stand-jump observation (596 values), action (12 joint
targets, scale 0.5) and network, so each stage starts from the previous one's weights. All use
the strict contact rule; there is nothing to clip on flat ground.

| Stage | Task id | Ground | Goal | Measured |
| --- | --- | --- | --- | --- |
| 1. Vertical | `DogBird-GO2-JumpVertical` | Flat | After go: get the base as high as possible, land upright near the start, stand for 2 s | Max base rise (m) |
| 2. Distance | `DogBird-GO2-JumpDistance` | Flat, with a *virtual* gap 0.0–1.5 m (curriculum rows) | Land all four feet past the virtual far edge, base within 15 cm of the target, stand for 2 s | Largest virtual gap at ≥ 90% success: an upper bound on any real gap |
| 3. Gap | `DogBird-GO2-StandJump` | The gap terrain, as in Task 4 | Unchanged | The envelope (Tasks 9–10) |

Stage 2's flat result is reported next to the gap envelope. If it falls short of 0.5 m, the
exit decision (keep the Go2, shrink the scene, or evaluate the As2) can already be previewed.

**Revised tasks (these replace the original Task 5, and change Tasks 6 and 7 as noted):**
- **Task 5: flat jump stages.**
  - `FlatJumpTerrainCfg`: one flat box, with the same origin and `far_edge` marker as the gap
    terrain, placed at a virtual gap of `virtual_gap_range` (interpolated by difficulty).
  - `JumpCommandCfg.target_mode`: `"far_edge"` (stages 2 and 3, as before) or `"spawn"` (stage
    1: the target is the start point).
  - Landing in `"spawn"` mode needs a flight phase first (all four feet off the ground). A
    `peak_height` metric records the base's highest rise above the start during each episode.
  - Rewards per stage. Every stage keeps `alive`, `hold_still`, `landed` (+30 once), `at_target`,
    `is_terminated` and the small penalties. Stage 1 adds `air_height` (base rise while airborne
    after go). Stages 2 and 3 add `toward_target` and forward-weighted `flight`.
    `target_progress` (the lean exploit) is removed.
  - Curricula: stage 1 none; stage 2 the virtual-gap rows; stage 3 the gap rows (Task 4).
- **Task 6:** unchanged, plus `--init-checkpoint` (moved here from Task 7), since every stage
  after the first warm-starts.
- **Task 7: train the stages, then test the warm start.**
  - Stage 1, then stage 2 from stage 1. Record max height and max flat distance in
    `training/README.md`.
  - Then the spec's warm-start test, redefined: stage 3 from scratch against stage 3 from stage
    2, 3 seeds × 1000 iterations, with the same pass rule (≤ 75% of scratch's iterations). PIE
    stays not applicable. The Plan 1 smoke checkpoint is dropped: it learned 100 iterations of
    walking under Unitree's actuators, and its first layer doesn't match.
- **Task 8:** the full stage 3 run, from Task 7's winner.

## Global Constraints

- The training environment is **Python 3.11 via uv**, in `training/.venv`. `parkour_mjlab` keeps its own environment (`training/third_party/parkour_mjlab/.venv`); the two exchange only MJCF scenes, CSVs and the pure-Python rules module.
- Pins are never upgraded silently: `mjlab==1.6.0`, `mujoco==3.11.0`, `mujoco-warp==3.11.0`, `rsl-rl-lib==5.4.2`, `torch==2.9.1`. `onnxruntime` is the only new dependency.
- **Go2 EDU torque limits:** hip **23.5 N·m**, thigh **23.5 N·m**, calf **45 N·m**.
- **Go2 EDU velocity limits** (go2_description URDF): hip **30.1 rad/s**, thigh **30.1 rad/s**, calf **15.70 rad/s**.
- **Go2 EDU joint ranges** (go2_description URDF): hip −60° to 60°, front thigh −90° to 200°, rear thigh −30° to 260°, calf −156° to −48°.
- **All of the robot's limits come from `config/robots/go2_edu.yaml`.** Code reads them from there and never repeats the numbers.
- **The simulated Go2 must never be stronger or faster than the real one.** A model that exceeds the config fails loudly.
- **Stop points (tell the user; never loosen a limit or tolerance to get past them):**
  - model joint ranges wider than the config;
  - Warp and CPU MuJoCo disagreeing by more than 2 cm.
- **All landings are flat drop-downs** (`roughness_range = (0, 0)`), with the landing top strictly below the take-off top.
- **Jump success** (spec `01-intent-and-scene.md`): lands upright (body z-axis · world z > 0.8), no trunk or knee contact at any physics step, base within 0.15 m (horizontal) of the landing target, stable for 2 s afterwards.
- **Envelope:** cells with **≥ 90% success**, at 50 trials per cell.
- **Large outputs** (logs, checkpoints, sweep CSVs, raw videos) go under `$DOGBIRD_DATA` (default `~/dogbird_data`). Review media goes in `docs/media/<date>_<feature>_<commit>/` with a verification-record README (AGENTS.md).
- **Training and the live demo never share the GPU.** Never run two trainings at once either.

## Review Focus

1. **The training and scoring physics disagree.** A policy that succeeds in Warp but fails in CPU MuJoCo would make the envelope a training artefact. Pinned by `test_cpu_trajectory_matches_warp` (Task 9). Task 10 also sweeps every cell in both engines and flags cells where they disagree.
2. **The velocity limit is configured but never binds.** A DC-motor config whose torque doesn't actually fall with joint speed would quietly break the actuator-realism rule. Pinned by `test_torque_falls_to_zero_at_velocity_limit` (Task 1), on the built entity rather than on constants.
3. **The policy jumps before "go".** A policy that launches during the hold would be useless once the map freeze triggers the jump. Pinned by `test_moving_before_go_terminates` (Task 4).
4. **A landing target that can't be reached or lies over the gap.** Pinned by `test_landing_target_on_landing` (Task 4).
5. **A crash in a long run losing hours of training** (the intermittent Warp crash is only worked around). Pinned by `test_resume_continues_iteration_count` (Task 6).

---

### Task 1: Velocity limits and a motor-limit check on the built robot

Spec `10-constraints-and-go2.md` requires velocity limits; Plan 1 left them out. This also closes Plan 1 open issue #10 (the motor-limit test read Python constants, not the built robot).

**Files:**
- Modify: `config/robots/go2_edu.yaml` (add `velocity_rad_s` per joint group)
- Modify: `training/dogbird_training/robot_config.py`
- Create: `training/dogbird_training/robot.py`
- Test: `training/tests/test_robot_config.py`, `training/tests/test_robot.py`

**Interfaces:**
- Produces: `JointLimits.velocity_rad_s: float`; `go2_entity_cfg(config: RobotConfig | None = None) -> EntityCfg`. This is Unitree's `get_go2_robot_cfg()` with every actuator replaced by `DcMotorActuatorCfg`, built from the YAML: `effort_limit = saturation_effort = torque_nm`, `velocity_limit = velocity_rad_s`, and Unitree's stiffness, damping and armature unchanged (20 / 1 / 0.01 for hip and thigh, 40 / 2 / 0.02 for the calf).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_robot_config.py
def test_velocity_limits_match_urdf():
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    assert cfg.joints["hip"].velocity_rad_s == 30.1
    assert cfg.joints["thigh_front"].velocity_rad_s == 30.1
    assert cfg.joints["thigh_rear"].velocity_rad_s == 30.1
    assert cfg.joints["calf"].velocity_rad_s == 15.70

def test_missing_velocity_limit_rejected(tmp_path): ...  # ValueError naming the group

# tests/test_robot.py
def test_built_actuators_within_config():       # compile Entity(go2_entity_cfg()); per joint, effort and velocity limit <= config
def test_built_joint_ranges_within_config():   # compiled jnt_range <= config range, per group (stop point if it fails)
@pytest.mark.gpu
def test_torque_falls_to_zero_at_velocity_limit():
    # A 1-env StandJump env (Task 4 not needed: use a minimal scene with go2_entity_cfg()).
    # For each joint group, command a large position error and set the joint's velocity to
    # 0, 0.5*v_lim and v_lim in the drive direction. The applied torque must be
    # torque_nm, <= 0.5*torque_nm + 1e-3, and <= 1e-3.
```

- [ ] **Step 2: Run the tests and check that they fail** (`uv run pytest tests/test_robot_config.py tests/test_robot.py -v`: FAIL, no `velocity_rad_s`, no `dogbird_training.robot`)
- [ ] **Step 3: Add `velocity_rad_s` to the YAML and `JointLimits`, with the URDF line numbers in a comment.** `_joint_limits` raises `ValueError` if the value is missing or not positive.
- [ ] **Step 4: Implement `go2_entity_cfg`** in `training/dogbird_training/robot.py`. Group joints with `group_for_joint`, and read the actuator fields from `mjlab.actuator.dc_actuator.DcMotorActuatorCfg`.
- [ ] **Step 5: Run the tests and check that they pass.** If `test_built_joint_ranges_within_config` fails, that's a stop point: report it to the user.
- [ ] **Step 6: Commit** — `feat(training): model Go2 joint velocity limits as DC motors; check the built robot`

---

### Task 2: Flat-landing terrain for the jump task

**Files:**
- Modify: `training/dogbird_training/terrains.py`
- Modify: `training/dogbird_training/scene_export.py`
- Test: `training/tests/test_terrains.py`, `training/tests/test_scene_export.py`

**Interfaces:**
- Produces on `GapDropTerrainCfg`:
  - `drop_mode: Literal["difficulty", "random"] = "difficulty"`. In `"random"`, the drop is drawn from `drop_range` with `rng`, independent of difficulty, so the curriculum can raise gap width alone;
  - `min_landing_length: float = 3.0`. `function` raises `ValueError` if less landing than this is left past the far edge.
- Produces from `function`: `TerrainOutput.flat_patches["far_edge"]`, shape `(1, 3)`: the point `(x_land, size_y / 2, -drop)` in the sub-terrain frame. mjlab's generator converts flat patches to world positions per sub-terrain. Task 4 reads them as `env.scene.terrain.flat_patches["far_edge"]`. Check the indexing in mjlab's `terrain_generator.py` and note it in the docstring.
- Flat landings: when `r == 0` and `far_lip_height == 0`, the landing is **one** box. The pre-Plan-2 cell grid is kept for `r > 0`.
- `SWEEP_GAP_WIDTHS` becomes 0.10 … 1.00 m in 0.10 m steps (10 widths), so the sweep isn't capped below what training covers. `SWEEP_DROPS` stays `(0.05, 0.15, 0.25, 0.40)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_flat_landing_is_one_box(): ...            # r=0, no lip: exactly 3 geoms (take-off, pit floor, landing)
def test_random_drop_independent_of_difficulty():  # drop_mode="random": same difficulty, different seeds -> >1 distinct drop, all within drop_range
def test_far_edge_patch_matches_geometry():        # height_at just past far_edge.x == -drop; just before == pit floor
def test_far_lip_must_stay_below_takeoff():        # far_lip_height >= drop - r raises ValueError (Plan 1 issue #9)
def test_landing_long_enough_at_max_gap():         # gap_width_range=(1.0, 1.0): landing length >= min_landing_length
def test_export_sweep_grid():                      # 10 widths x 4 drops = 40 files, names gap_w{w:.2f}_d{d:.2f}.xml
```

- [ ] **Step 2: Run the tests and check that they fail**
- [ ] **Step 3: Implement the four changes** (flat box, `drop_mode`, `far_edge` patch, guards) and the wider sweep.
- [ ] **Step 4: Run the full non-GPU suite** (`uv run pytest -v -m "not gpu"`). Plan 1's terrain tests must still pass; they use `r > 0`.
- [ ] **Step 5: Commit** — `feat(training): one-box flat landings, random drop, far-edge marker, lip guard`

---

### Task 3: One rules module for jump failure and success

**Files:**
- Create: `training/dogbird_training/jump_rules.py` (standard library only, so PIE's environment can import it)
- Modify: `training/offshelf/pie_gap_sweep.py` (import the rules; add a `reasons` CSV column, Plan 1 issue: failure reasons missing from the results file)
- Test: `training/tests/test_pie_contact_rule.py` → rename to `training/tests/test_jump_rules.py`

**Interfaces:**
- Produces:
  - `FAILURE_GEOM_PATTERN: str`, one regex matching exactly the trunk and knee collision geoms: `^((base\d+|[FR][LR]_hip)|[FR][LR]_(thigh|calf1))_collision$`;
  - `is_failure_contact_geom(name: str) -> bool`;
  - constants `UPRIGHT_MIN = 0.8`, `TARGET_TOLERANCE_M = 0.15`, `STABLE_TIME_S = 2.0`, `SUCCESS_RATE_MIN = 0.90`;
  - `format_reasons(reasons: dict[str, int]) -> str`, sorted `key:count` pairs joined by `;`.

- [ ] **Step 1: Move Plan 1's three contact-rule tests into `test_jump_rules.py`** unchanged, importing from `dogbird_training.jump_rules`. Add `test_pattern_and_function_agree` (the same verdict for every geom name in the compiled Go2) and `test_format_reasons` (`{"success": 17, "body_contact": 3}` → `"body_contact:3;success:17"`).
- [ ] **Step 2: Run the tests and check that they fail**
- [ ] **Step 3: Create `jump_rules.py` and make `pie_gap_sweep.py` import it** by putting `training/` on `sys.path` (it has no third-party imports). Delete the duplicate regexes from the PIE script and write `reasons` into the CSV.
- [ ] **Step 4: Run the tests and check that they pass.** Also run `third_party/parkour_mjlab/.venv/bin/python -c "import sys; sys.path.insert(0, 'offshelf'); import pie_gap_sweep"` from `training/` to prove the PIE environment still imports it.
- [ ] **Step 5: Commit** — `refactor(training): one jump-rules module shared by training, evaluation and PIE`

---

### Task 4: The `DogBird-GO2-StandJump` environment

Observations, actions, command and terminations, with no rewards yet beyond a placeholder. Task 5 adds the rewards.

**Files:**
- Create: `training/dogbird_training/tasks/jump_mdp.py` (command term, observation, termination and metric functions)
- Create: `training/dogbird_training/tasks/stand_jump.py` (`stand_jump_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg`, task registration)
- Modify: `training/dogbird_training/tasks/__init__.py`
- Test: `training/tests/test_stand_jump_env.py`

**Interfaces:**
- Consumes: `go2_entity_cfg()` (Task 1); `GapDropTerrainCfg(drop_mode="random", roughness_range=(0, 0))` and `flat_patches["far_edge"]` (Task 2); `FAILURE_GEOM_PATTERN` and the success constants (Task 3).
- Produces:
  - `TASK_ID = "DogBird-GO2-StandJump"`;
  - `JumpCommandCfg` (command name `"jump"`). On reset it samples a hold time U(0.2, 1.0) s and a world landing target `far_edge + (U(0.35, 0.55), U(-0.10, 0.10), 0)`, with target yaw U(−0.1, 0.1) rad. Its command vector is `[go, target_x_b, target_y_b, target_yaw_b]`: go is 0 or 1, and the rest is the target in the base yaw frame, recomputed every step from the base pose;
  - actor observation terms, **in this order**: `base_ang_vel` (3), `projected_gravity` (3), `jump_command` (4), `joint_pos` (12), `joint_vel` (12), `actions` (12), `height_grid` (275), `height_uncertainty` (275), 596 values in total. `height_grid` is a `RayCastSensorCfg` named `"jump_scan"`, `GridPatternCfg(size=(2.4, 1.0), resolution=0.1)`, `ray_alignment="yaw"`. It is centred 0.7 m ahead of `base_link` (a site `scan_center` added to the base), so it covers 0.5 m behind the base to 1.9 m ahead. Heights are frame z minus hit z, scaled by 1 / `max_distance`, as Unitree's `height_scan`. `height_uncertainty` is zeros. Keep the noise settings of Unitree's matching terms;
  - critic: the actor terms without noise, plus `base_lin_vel`, foot contacts, and the true `[gap_width, drop]` of the env's sub-terrain;
  - terminations: `time_out` (episode 6.0 s), `failure_contact` (contact sensor `"failure_contact"`, primary pattern `FAILURE_GEOM_PATTERN`, secondary `terrain`; terminates on any `found`), `moved_before_go` (base more than 0.10 m from its reset position while go = 0), `fell_over` (Unitree's 70° limit), `out_of_bounds` (base leaves its sub-terrain);
  - metric `jump_success`: at episode end, 1 if the spec success conditions held. Warp-side training curve only.
- Spawn: the terrain origin (base 0.5 m before the near edge) plus x, y ~ U(−0.15, 0.15) m and yaw ~ U(−0.17, 0.17) rad, in the default standing pose. The terrain generator gets `num_rows=10` (gap levels), `num_cols=10`, `border_width=2.0`, `curriculum=True`, `gap_width_range=(0.10, 1.00)`, `drop_range=(0.05, 0.40)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_task_registered(): ...
def test_actor_obs_layout():            # term names in the order above; total dim 596
def test_failure_sensor_geoms_match_rule():  # resolved primary geoms == {g : is_failure_contact_geom(name(g))}
@pytest.mark.gpu
def test_env_steps_without_nan(): ...   # 16 envs, 50 zero-action steps
@pytest.mark.gpu
def test_go_flag_follows_hold_time():   # go == 0 before each env's hold time, 1 after
@pytest.mark.gpu
def test_landing_target_on_landing():   # every env: target x >= far_edge.x + 0.35, target over landing (height_at == -drop)
@pytest.mark.gpu
def test_moving_before_go_terminates(): # push base 0.2 m forward while go == 0 -> terminated, reason moved_before_go
@pytest.mark.gpu
def test_belly_contact_terminates():    # reset base 0.12 m above take-off top -> failure_contact within 10 steps
@pytest.mark.gpu
def test_height_grid_sees_both_edges(): # at spawn, grid has cells at take-off height, pit depth, and -drop
@pytest.mark.gpu
def test_uncertainty_is_zero(): ...
```

- [ ] **Step 2: Run the tests and check that they fail**
- [ ] **Step 3: Implement `jump_mdp.py` and `stand_jump.py`.** Start from `unitree_go2_rough_env_cfg()` and replace its terrain, entity (`go2_entity_cfg()`), commands, observations, terminations, events (drop `push_robot`), curriculum (empty for now) and rewards (keep only `is_terminated`, so the env runs). Use `VelocityOnPolicyRunner` for its ONNX export on save. Reuse Unitree and mjlab terms wherever they exist.
- [ ] **Step 4: Run the tests and check that they pass**
- [ ] **Step 5: Measure memory.** Train 50 iterations at `num_envs` 1024, 2048 and 4096 (or until out of memory), recording whole-card peak memory and seconds per iteration. Pick the largest that leaves ≥ 1 GB free and set it as the task default. Record the table in `training/README.md`. This settles the lessons doc's "is 1024 enough?" question.
- [ ] **Step 6: Commit** — `feat(training): DogBird-GO2-StandJump env: hold-then-go command, landing target, failure contact`

---

### Task 5: Rewards and the gap curriculum (superseded by Revision 1)

Reward design is left to the builder (spec `12-left-to-builder.md`). This task fixes the terms and the starting weights; tuning them is expected. Every weight change gets a line in `training/README.md` with its reason.

**Files:**
- Modify: `training/dogbird_training/tasks/jump_mdp.py`, `training/dogbird_training/tasks/stand_jump.py`
- Test: `training/tests/test_stand_jump_rewards.py`

**Interfaces:**
- Produces reward terms (starting weights):

| Term | Phase | Weight |
| --- | --- | --- |
| `hold_still`: base lin and ang speed, joint deviation from default | go = 0 | −1.0 |
| `target_progress`: exp(−‖base_xy − target_xy‖ / 0.5) | go = 1 | +2.0 |
| `landed`: one-off bonus when all four feet touch the landing with the base over it | go = 1 | +20.0 |
| `at_target`: base within `TARGET_TOLERANCE_M`, upright, low speed | after landing | +2.0 |
| `upright`: `body_orientation_l2` | all | −1.0 |
| `is_terminated` | all | −200.0 |
| `action_rate_l2`, `joint_acc_l2`, `joint_pos_limits`, `torque_l2` | all | Unitree's values; `torque_l2` −1e-5 |

- Curriculum `terrain_levels_jump`: move up a level after a `jump_success`, down after a failure or timeout without success. Start at level 0 (`max_init_terrain_level=0`).

- [ ] **Step 1: Write the failing tests:** `test_rewards_finite` (GPU, 16 envs, 50 random-action steps), `test_progress_reward_increases_toward_target` (pure function on synthetic positions), and `test_curriculum_moves_up_on_success_down_on_failure` (pure function on synthetic outcomes).
- [ ] **Step 2: Run the tests and check that they fail**
- [ ] **Step 3: Implement the terms and the curriculum**
- [ ] **Step 4: Run the tests and check that they pass**
- [ ] **Step 5: Run a 500-iteration training check** at the Task 4 `num_envs`. Expected: the `jump_success` metric rises and the mean terrain level leaves 0. If success stays below 0.5 on level 0–1 gaps, tune the weights (and record why) before Task 7. Do not touch the contact rule or the limits.
- [ ] **Step 6: Commit** — `feat(training): stand-jump rewards and gap curriculum`

---

### Task 6: Resumable training runs

**Files:**
- Create: `training/scripts/train_resumable.py`
- Test: `training/tests/test_train_resumable.py`

**Interfaces:**
- Produces the CLI `uv run python scripts/train_resumable.py <task_id> --total-iterations N --num-envs E [--seed S] [--max-crashes 5]`. It runs Unitree's `scripts/train.py` in a child process with `save_interval=50`. If the child exits non-zero, it relaunches with `--agent.resume=True` from the newest checkpoint and the remaining iterations, until the total is reached or `--max-crashes` consecutive crashes happen. Each crash is appended to `<run_dir>/crashes.log` with the exit code and the last 20 lines of stderr.
- Produces `remaining_iterations(run_dir: Path, total: int) -> int` (from the newest `model_<i>.pt`).

- [ ] **Step 1: Write the failing tests:** `test_remaining_iterations_from_checkpoints` (fake files `model_0.pt`, `model_50.pt`, `model_100.pt` → `total − 100`), and GPU `test_resume_continues_iteration_count` (a 120-iteration run with 16 envs whose child is killed after the 50-iteration checkpoint ends with a `model_*.pt` ≥ 100 and one line in `crashes.log`).
- [ ] **Step 2: Run the tests and check that they fail**
- [ ] **Step 3: Implement `train_resumable.py`.** Check how RSL-RL 5.4.2 counts iterations after `load` (it continues from the loaded iteration) and pass the remainder accordingly.
- [ ] **Step 4: Run the tests and check that they pass**
- [ ] **Step 5: Commit** — `feat(training): resumable training wrapper for the intermittent Warp crash`

---

### Task 7: Test existing models first: warm start against training from scratch (redefined by Revision 1)

The spec's first test for Plan 2 (`14-delivery-stages.md`). It runs only now because it needs the jump task.

**Files:**
- Create: `training/dogbird_training/warm_start.py`
- Modify: `training/scripts/train_resumable.py` (add `--init-checkpoint PATH`: loads weights through `load_matching`, for the first segment only)
- Create: `training/experiments/warm_start/README.md` (results)
- Test: `training/tests/test_warm_start.py`

**Interfaces:**
- Produces `load_matching(runner, checkpoint: Path) -> list[str]`. It copies every actor and critic tensor whose name and shape match, skips the rest (the first layers and the observation normalizers differ), and returns the copied names.

- [ ] **Step 1: Write the failing test:** `test_load_matching_copies_hidden_layers` (a runner built for StandJump plus a Plan 1 `go2_velocity` checkpoint → the copied names include the actor and critic hidden layers, not the first layer).
- [ ] **Step 2: Run the test and check that it fails**
- [ ] **Step 3: Implement `load_matching`**
- [ ] **Step 4: Run the test and check that it passes**
- [ ] **Step 5: Run the comparison** with `train_resumable.py`: 3 seeds × {scratch, warm start from the newest Plan 1 `DogBird-GO2-GapSmoke` checkpoint}, 1000 iterations each, same `num_envs`. **Pass** (proposed rule for "noticeably fewer"): averaged over seeds, the warm start reaches scratch's final `jump_success` in ≤ 75% of the iterations. Record PIE as not applicable, with its layer list (`PIEActorModel`: depth encoder, GRU) as evidence. Write the curves and the verdict to `training/experiments/warm_start/README.md`.
- [ ] **Step 6: Commit** — `exp(training): warm start vs scratch for the stand jump`

---

### Task 8: The full training run

**Files:**
- Modify: `training/README.md` (the run's command, duration, final metrics, reward changes)

- [ ] **Step 1: Train** with `train_resumable.py DogBird-GO2-StandJump --total-iterations 10000` at the Task 4 `num_envs`, from the Task 7 winner (scratch or warm start). Budget (proposed): one run of at most about 3 hours on the 3080. Nothing else on the GPU meanwhile.
- [ ] **Step 2: Check the result.** Expected: the mean terrain level reaches the top rows (gaps ≥ 0.5 m) with `jump_success` holding. If it plateaus, record where, and continue to Task 9 anyway. The envelope is whatever is measured.
- [ ] **Step 3: Record** the run directory, iterations, wall time, crashes, peak GPU memory and final curves in `training/README.md`. Copy the chosen `policy.onnx` path into the README.
- [ ] **Step 4: Commit** — `exp(training): full stand-jump training run`

---

### Task 9: A CPU MuJoCo runner for the ONNX policy, checked against Warp

This is the evaluator's engine and the reference Plan 3's C++ policy runner will copy.

**Files:**
- Create: `training/dogbird_training/sim2sim.py`
- Test: `training/tests/test_sim2sim.py`
- Modify: `training/pyproject.toml` (add `onnxruntime`)

**Interfaces:**
- Consumes: the Task 4 env cfg (for the decimation, timestep, action scale, default pose and observation scales, all read from the cfg, never copied); `go2_entity_cfg()`; a `policy.onnx`.
- Produces:
  - `dc_motor_torque(q, qd, q_target, kp, kd, effort_limit, velocity_limit) -> np.ndarray`, the same law as mjlab's `DcMotorActuator`;
  - `class CpuJumpRunner(scene_xml: Path, onnx_path: Path)`, with `reset(base_xy_offset, yaw, hold_time, target_world)`, `step() -> None` (one control step: build the observation, run the policy, apply torques for `decimation` physics steps), `observation() -> np.ndarray` (596 values, the Task 4 order), and the attributes `model` and `data`. Ray casts use `mujoco.mj_multiRay`.

- [ ] **Step 1: Write the failing tests**

```python
def test_dc_torque_matches_mjlab():        # 1000 random (q, qd, target) per group: max abs diff < 1e-5 N·m vs mjlab's function
def test_onnx_matches_torch_policy():       # same obs batch: max abs diff < 1e-5
@pytest.mark.gpu
def test_cpu_obs_matches_warp_at_reset():   # same scene, same state: every obs term max abs diff < 1e-3
@pytest.mark.gpu
def test_cpu_trajectory_matches_warp():
    # Same start, same policy, 1 s after "go" (the jump itself) at w=0.30, d=0.15:
    # base position diff < 0.02 m at every control step (the 2 cm stop point).
```

- [ ] **Step 2: Run the tests and check that they fail**
- [ ] **Step 3: Implement `sim2sim.py`.** Apply the task's `MujocoCfg` to the CPU model as `physics_parity.py` does. Implement the torque law from `mjlab/actuator/dc_actuator.py`.
- [ ] **Step 4: Run the tests and check that they pass.** If `test_cpu_trajectory_matches_warp` fails, that's a **stop point**: report the divergence and where it starts (before or after an edge contact) to the user. Never raise the 2 cm tolerance. This is the edge-strike question from the Plan 1 lessons, now with a real jump.
- [ ] **Step 5: Commit** — `feat(training): CPU MuJoCo ONNX runner for the stand jump, checked against Warp`

---

### Task 10: The envelope sweep in CPU MuJoCo and Warp, with PIE re-run on the same scenes

**Files:**
- Create: `training/eval/jump_sweep.py` (CPU MuJoCo; the deciding numbers)
- Create: `training/eval/jump_sweep_warp.py` (Warp on the GPU; the same cells, as a cross-check)
- Create: `config/jump_envelope.yaml` (generated; the planner reads it from Plan 6 on)
- Test: `training/tests/test_jump_sweep.py`, `training/tests/test_jump_sweep_warp.py`

**Interfaces:**
- Consumes: `export_sweep` and `SWEEP_GAP_WIDTHS` / `SWEEP_DROPS` (Task 2), `CpuJumpRunner` (Task 9), `jump_rules` (Task 3), the Task 4 env cfg and the Task 8 checkpoint.
- Produces:
  - the CLI `uv run python eval/jump_sweep.py --onnx PATH --scenes DIR --trials 50 --seed 0 --workers 5 --out $DOGBIRD_DATA/eval/stand_jump_sweep.csv`;
  - CSV columns `gap_width, drop, trials, successes, success_rate, successes_pie_rule, reasons`. `successes_pie_rule` scores PIE's criteria (no target condition) for a like-for-like comparison;
  - `envelope_from_rows(rows) -> dict`, with keys `robot`, `policy`, `date`, `min_success_rate`, `trials_per_cell`, `cells` (list of passing `{gap_width, drop}`), `max_gap_by_drop` (`{drop: largest passing width}`);
  - `trial_start(rng) -> (dx, dy, yaw)`: dx, dy ~ U(−0.10, 0.10) m, yaw ~ U(−0.087, 0.087) rad (±5°, the walker's take-off pose tolerance from Plan 3's test). The hold time is U(0.2, 1.0) s and the target is sampled as in training.
  - `warp_sweep(checkpoint: Path, trials: int = 50, seed: int = 0) -> list[dict]` in `jump_sweep_warp.py`, with the CLI `uv run python eval/jump_sweep_warp.py --checkpoint PATH --trials 50 --seed 0 --out $DOGBIRD_DATA/eval/stand_jump_sweep_warp.csv`. It builds one play-mode StandJump env whose terrain holds every sweep cell exactly: one sub-terrain type per drop, filling the columns, and gap width set per row so the rows hit `SWEEP_GAP_WIDTHS` exactly (check how mjlab's generator maps rows to difficulty, and set `difficulty_range` to match). `trials` envs are pinned to each cell, all cells run in one batch (10 × 4 × 50 = 2000 envs), and each env runs one episode with `trial_start`, the same hold time and target sampling, and the same rules module. If 2000 envs don't fit in memory, run the cells in batches; record which. It writes the same CSV columns as the CPU sweep (`reasons` included). The policy is the checkpoint the ONNX was exported from;
- Failure reasons: `body_contact`, `moved_before_go`, `did_not_reach`, `fell_in_gap`, `missed_target`, `unstable_after_landing`.

- [ ] **Step 1: Write the failing tests:** `test_trial_start_within_take_off_tolerance` (10,000 draws inside the bounds), `test_envelope_from_rows` (synthetic rows → the expected `cells` and `max_gap_by_drop`, with 45/50 passing and 44/50 not), and `test_sweep_smoke` (GPU not needed: 1 scene, 2 trials, with a dummy ONNX that outputs zeros → 2 rows of valid CSV, outcome `did_not_reach` or `fell_in_gap`). In `test_jump_sweep_warp.py`, GPU: `test_warp_sweep_cells_have_exact_geometry` (every env's `far_edge` x − near edge x equals its cell's gap width, and the landing height equals −drop, within 1e-6 m; each cell holds exactly `trials` envs) and `test_warp_sweep_smoke` (2 trials per cell with a freshly initialised policy → 40 valid rows).
- [ ] **Step 2: Run the tests and check that they fail**
- [ ] **Step 3: Implement `jump_sweep.py`**
- [ ] **Step 4: Run the tests and check that they pass**
- [ ] **Step 5: Run the Warp sweep first** on the Task 8 checkpoint. It takes minutes and previews the envelope.
- [ ] **Step 6: Run the CPU sweep** on the Task 8 ONNX (40 scenes × 50 trials). Write `config/jump_envelope.yaml` **from the CPU sweep only**. The CPU numbers decide; Warp is the cross-check.
- [ ] **Step 7: Re-run PIE** on the same exported scenes in its own environment (`MUJOCO_GL=egl third_party/parkour_mjlab/.venv/bin/python offshelf/pie_gap_sweep.py --scenes ... --trials 50`), so both policies are scored on identical geometry with the same rules module.
- [ ] **Step 8: Add the tables to `training/README.md`.** Show success rate, in PIE's gap-width × drop shape, for ours in CPU (full spec), ours in CPU (PIE rule), ours in Warp (full spec), and PIE. Flag every cell where CPU and Warp success differ by more than 10 points, and list its failure reasons from both engines. Many flagged cells near the envelope's edge point to the physics mismatch from the Plan 1 lessons; record it there for Plan 3. Commit `config/jump_envelope.yaml` and the README; the CSVs stay under `$DOGBIRD_DATA`, with small copies in the media folder (Task 11).
- [ ] **Step 9: Commit** — `exp(training): stand-jump envelope sweep in CPU and Warp, PIE re-run on the same scenes`

---

### Task 11: Demo media, verification record, docs, and the exit decision

**Files:**
- Create: `docs/media/<date>_plan-2-jump-experiment_<commit>/` (README + media)
- Create: `docs/lessons/<date>-plan-2-jump-experiment.md`
- Modify: `README.md` (progress table), `AGENTS.md` (status), `training/README.md` (open items)

- [ ] **Step 1: Render the media** with `CpuJumpRunner` and MuJoCo's offscreen renderer (`MUJOCO_GL=egl`): one short video each at roughly 0.30 m, the largest passing gap, and the first failing gap, at a 0.15 m drop; plus the envelope table as a PNG. Each video under about 1 MB.
- [ ] **Step 2: Run the full test suite at the branch tip** (`uv run pytest -v`) and record the real result.
- [ ] **Step 3: Write the media README as a verification record:** the commit, the test result, what to look for in each file, the verdict (PASS or FAIL against this plan's demo), and how to regenerate.
- [ ] **Step 4: Write the lessons doc** in Plan 1's shape: what we learned, the problems we hit, what to do, and the open questions for Plan 3.
- [ ] **Step 5: Update `README.md` and `AGENTS.md`.** Mark Plan 2 done, and record the measured envelope and `num_envs`.
- [ ] **Step 6: Commit** — `docs: Plan 2 media, verification record, lessons, and status`
- [ ] **Step 7: Stop and present the exit decision to the user:** the envelope, the PIE comparison, and a recommendation by this plan's thresholds (keep the Go2 / shrink the scene / evaluate the As2). Do not start Plan 3 or any As2 work until the user decides.
