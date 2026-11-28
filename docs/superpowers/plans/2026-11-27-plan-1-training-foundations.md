# Plan 1 of 7: Training Foundations Implementation Plan

> **Status: executed** (2026-11-27 to 2026-11-28), natively with `superpowers:executing-plans`, on branch `plan-1/training-foundations`, merged into `main`. This file is the plan as written; deviations are marked "As executed" inline. Results, rulings and lessons: [training/README.md](../../../training/README.md) and [the lessons doc](../../lessons/2026-11-27-plan-1-training-foundations.md).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A working, isolated training environment where a Go2 trains in mjlab on our own gap-and-drop terrain, with the robot's real-world limits enforced from a single config file.

**Architecture:** This adds a `training/` directory outside any ROS workspace:
- a Python 3.11 uv environment, with Unitree's `unitree_rl_mjlab` pinned as a git submodule;
- a small package, `dogbird_training`, holding the robot config loader, a custom mjlab sub-terrain for gaps, and a smoke-test task registration.

The robot's limits live in one YAML file at the repo root (`config/robots/go2_edu.yaml`). Later plans' C++ simulator reads the same file.

**Tech Stack:** Python 3.11 (uv), mjlab 1.6.0, MuJoCo 3.11.0, MuJoCo Warp 3.11.0, RSL-RL 5.4.2, PyTorch 2.9.1, pytest, PyYAML.

**Spec:** [docs/superpowers/specs/2026-11-27-bird-guided-blind-jump/](../specs/2026-11-27-bird-guided-blind-jump/README.md). The tasks argue mainly from `10-constraints-and-go2.md`, `06-dog-control.md`, `09-world-and-knowledge.md`, and `11-hardware-and-running.md`.

**Plan series** (by delivery stage; see the spec's `14-delivery-stages.md`):

| Stage | Plan |
| --- | --- |
| 0. Jump first | **1. Training foundations (this plan)**, 2. Jump experiment |
| 1. Both robots, wired up (oracle mode) | 3. Simulator node, ROS plumbing, Bird companion flight |
| 2. Real eyes | 4. Perception and fusion |
| 3. Rough landings | 5. Full jump policy |
| 4. Real decisions | 6. Survey, planner, and mission |
| 5. Proof | 7. Evaluation and video |

**Demo at the end of this plan:** the Go2 training on our own gap terrain in mjlab's viewer, with the real joint limits enforced, plus a measured baseline of what a released Go2 parkour policy (PIE) clears on our gaps. Plan 2 then turns this into real standing jumps.

## Global Constraints

- The training environment is **Python 3.11 via uv**, in `training/.venv`. Never install PyTorch, Warp, or mjlab into ROS's system Python, and never install ROS packages into the training environment.
- Pins, inherited from `unitree_rl_mjlab`, are never upgraded silently: `mjlab==1.6.0`, `mujoco==3.11.0`, `mujoco-warp==3.11.0`, `rsl-rl-lib==5.4.2`, `torch==2.9.1`.
- **Go2 EDU per-joint torque limits:** hip **23.5 N·m**, thigh **23.5 N·m**, calf **45 N·m**.
- **Go2 EDU joint ranges** (Unitree's go2_description URDF; chosen during execution, see the spec's `10-constraints-and-go2.md`): hip −60° to 60°, front thigh −90° to 200°, rear thigh −30° to 260°, calf −156° to −48°.
- **The simulated Go2 must never be stronger than the real one.** Any model whose limits exceed the config fails loudly.
- **All gap landings are drop-downs** (landing top lower than the take-off top). Step-ups are a stretch goal, not in this plan.
- **`parkour_mjlab` gets its own environment** (`training/third_party/parkour_mjlab/.venv`, mjlab 1.2.0, MuJoCo 3.5.0). It never shares the main training environment. The two exchange only plain MJCF scene files and CSV results.
- **Large outputs** (training logs, checkpoints) go under `$DOGBIRD_DATA`, default `~/dogbird_data`, never into git.
- **Training and the live demo never share the GPU.** Nothing in this plan launches the simulator stack.

## Review Focus

1. **Degenerate terrain parameters.** Difficulty 0 and 1 must both produce a valid, compilable terrain, with gap width at least `gap_width_range[0]` and greater than 0. Pinned by `test_gap_width_at_difficulty_extremes` (Task 3).
2. **Uneven landing roughness making the landing a pit or a wall.** Every landing cell's top must stay within `drop ± roughness`, and never rise to the take-off height. Pinned by `test_landing_heights_within_roughness_band` (Task 3).
3. **Non-reproducible terrain.** The same seed must give an identical terrain, or evaluation numbers can't be compared. Pinned by `test_same_seed_same_terrain` (Task 3).
4. **A model silently stronger than the config.** Unitree updating `go2_constants.py` upstream must be caught. Pinned by `test_unitree_actuators_do_not_exceed_config` (Task 2).
5. **GPU out of memory at the default environment count on a 10 GB card.** The smoke run must use a stated `num_envs` that fits. Pinned by the smoke-run step in Task 4, which records peak GPU memory.

---

### Task 1: Training environment and framework smoke test

This is the design's required first build step: there is no fallback framework.

**Files:**
- Create: `training/pyproject.toml`
- Create: `training/README.md`
- Create: `training/tests/test_environment.py`
- Create: `.gitignore`
- Add submodule: `training/third_party/unitree_rl_mjlab`

**Interfaces:**
- Produces: a uv environment at `training/.venv`, where `import mjlab`, `import mujoco_warp`, `import torch`, and `import src.assets.robots` (unitree_rl_mjlab's top-level package) all work.
- Produces: the `training/` directory as a uv project. Run tests with `cd training && uv run pytest`.

- [ ] **Step 1: Install uv** (it isn't on this machine)

Run: `curl -LsSf https://astral.sh/uv/install.sh | sh && uv --version`
Expected: a version line, e.g. `uv 0.x.y`.

- [ ] **Step 2: Add the submodule, pinned to the current commit**

```bash
git submodule add https://github.com/unitreerobotics/unitree_rl_mjlab.git training/third_party/unitree_rl_mjlab
git -C training/third_party/unitree_rl_mjlab rev-parse HEAD   # record this hash in training/README.md
```

- [ ] **Step 3: Install the system packages the submodule's setup needs**

Run: `sudo apt install -y libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev`
Expected: exit code 0. These come from the submodule's `doc/setup_en.md`.

- [ ] **Step 4: Create `training/pyproject.toml`**

Project name `dogbird-training`, version `0.1.0`, `requires-python = "==3.11.*"`. Package `dogbird_training` lives in `training/dogbird_training/`. Dependencies: `pyyaml`, `pytest`, and the submodule as an editable path dependency (`unitree-rl-mjlab @ {root:uri}/third_party/unitree_rl_mjlab`, editable via `[tool.uv.sources]`). Register a pytest marker, `gpu`: "needs a CUDA GPU".

- [ ] **Step 5: Create the environment**

Run: `cd training && uv python pin 3.11 && uv sync`
Expected: completes. `uv run python -c "import mjlab, mujoco, mujoco_warp, torch; print(mjlab.__version__, mujoco.__version__, torch.__version__)"` prints `1.6.0 3.11.0 2.9.1` (a `+cuXXX` suffix on torch is fine).

- [ ] **Step 6: Write `training/tests/test_environment.py`**

```python
import importlib.metadata as md
import pytest

PINS = {"mjlab": "1.6.0", "mujoco": "3.11.0", "mujoco-warp": "3.11.0",
        "rsl-rl-lib": "5.4.2"}

def test_pinned_versions():
    for pkg, ver in PINS.items():
        assert md.version(pkg) == ver, pkg
    assert md.version("torch").split("+")[0] == "2.9.1"

def test_unitree_go2_task_registered():
    import mjlab.tasks  # noqa: F401  populates registry
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks
    assert "Unitree-GO2-Flat" in list_tasks()
    assert "Unitree-GO2-Rough" in list_tasks()

@pytest.mark.gpu
def test_cuda_visible():
    import torch
    assert torch.cuda.is_available()
    assert "3080" in torch.cuda.get_device_name(0)
```

- [ ] **Step 7: Run the tests**

Run: `cd training && uv run pytest tests/test_environment.py -v`
Expected: 3 passed. If `test_unitree_go2_task_registered` fails on the import path, check how the submodule's `scripts/train.py` populates the registry, and import the same modules.

- [ ] **Step 8: Run a short Go2 walking training from the submodule**

Do this in a terminal with the simulator stack closed.

```bash
export DOGBIRD_DATA=${DOGBIRD_DATA:-$HOME/dogbird_data}; mkdir -p "$DOGBIRD_DATA/logs"
cd training/third_party/unitree_rl_mjlab && ln -sfn "$DOGBIRD_DATA/logs" logs
uv run --project ../.. python scripts/train.py Unitree-GO2-Flat --env.scene.num-envs=2048 --agent.max-iterations=50
```

Expected: 50 iterations complete with no CUDA or driver errors, and a checkpoint appears under `$DOGBIRD_DATA/logs/rsl_rl/`. Record the iterations/second and peak `nvidia-smi` memory in `training/README.md`. If the CLI rejects `--agent.max-iterations`, use the flag name `train.py --help` shows, and note it in the README.

- [ ] **Step 9: Write `.gitignore` and `training/README.md`**

`.gitignore` covers `training/.venv/`, `**/logs/`, `__pycache__/`, and `*.pt`. The README records:
- the submodule commit;
- the commands from Steps 5, 7, and 8;
- the measured iterations/second and GPU memory;
- that `$DOGBIRD_DATA` holds all logs.

- [ ] **Step 10: Commit**

```bash
git add .gitignore .gitmodules training/pyproject.toml training/uv.lock training/README.md training/tests training/third_party/unitree_rl_mjlab
git commit -m "feat(training): isolated mjlab environment with Unitree Go2 smoke test"
```

---

### Task 2: Robot config file with an actuator-realism check

**Files:**
- Create: `config/robots/go2_edu.yaml`
- Create: `training/dogbird_training/__init__.py`
- Create: `training/dogbird_training/robot_config.py`
- Test: `training/tests/test_robot_config.py`

**Interfaces:**
- Produces: `config/robots/go2_edu.yaml`, the single source of the robot's limits, also read by the C++ simulator in Plan 3.
- Produces, in `dogbird_training.robot_config`:
  - `@dataclass(frozen=True) class JointLimits: torque_nm: float; range_deg: tuple[float, float]`
  - `@dataclass(frozen=True) class RobotConfig: name: str; model_xml: str; mass_kg: float; joints: dict[str, JointLimits]; sensor_mounts: dict[str, dict]`. `joints` keys are `"hip"`, `"thigh_front"`, `"thigh_rear"`, and `"calf"`.
  - `group_for_joint(joint_name: str) -> str | None`, mapping e.g. `"RL_thigh_joint"` to `"thigh_rear"`.
  - `load_robot_config(path: str | Path) -> RobotConfig`. It raises `ValueError` on a missing joint group, a non-positive torque, or an empty range (`low >= high`).
  - `REPO_ROOT: Path` and `DEFAULT_ROBOT_CONFIG: Path` (= `REPO_ROOT / "config/robots/go2_edu.yaml"`).

- [ ] **Step 1: Write `config/robots/go2_edu.yaml`**

Fields:
- `name: go2_edu`
- `model_xml: training/third_party/unitree_rl_mjlab/src/assets/robots/unitree_go2/xmls/go2.xml`
- `mass_kg: 15.0`
- `joints`:
  - hip: `torque_nm: 23.5`, `range_deg: [-60.0002, 60.0002]`
  - thigh_front: `torque_nm: 23.5`, `range_deg: [-90.0003, 200.0024]`
  - thigh_rear: `torque_nm: 23.5`, `range_deg: [-30.0001, 260.0026]`
  - calf: `torque_nm: 45.0`, `range_deg: [-156, -48]`

  (URDF radians converted to degrees, rounded outward at 4 decimals. As executed: the spec-sheet ranges first written here failed the range check, and the user chose the URDF. The test code below is the original; see `training/tests/test_robot_config.py` for the executed version, with 5 tests.)
- `sensor_mounts`: entries for `lidar_l1`, `depth_d435i`, and `front_rgb`, each with `parent_body: base_link`, `pos: null`, and `quat: null`, plus the comment "fill from Unitree's Go2 description in Plan 3. Never guess."
- `variants: {go2_x: {disable_sensors: [depth_d435i, foot_force]}}`, for the LiDAR-only ablation.

- [ ] **Step 2: Write `training/tests/test_robot_config.py`**

```python
import math, pytest
from dogbird_training.robot_config import load_robot_config, DEFAULT_ROBOT_CONFIG

def test_loads_spec_values():
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    assert cfg.joints["hip"].torque_nm == 23.5
    assert cfg.joints["thigh"].torque_nm == 23.5
    assert cfg.joints["calf"].torque_nm == 45.0
    assert cfg.joints["thigh"].range_deg == (-200.0, 90.0)
    assert cfg.joints["calf"].range_deg == (-156.0, -48.0)

def test_rejects_empty_range(tmp_path):
    bad = DEFAULT_ROBOT_CONFIG.read_text().replace("[-48, 48]", "[48, -48]")
    p = tmp_path / "bad.yaml"; p.write_text(bad)
    with pytest.raises(ValueError, match="hip"):
        load_robot_config(p)

def test_unitree_actuators_do_not_exceed_config():
    from src.assets.robots.unitree_go2 import go2_constants as gc
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    for group in ("hip", "thigh", "calf"):
        actuator = getattr(gc, f"GO2_ACTUATOR_{group.upper()}")
        assert actuator.effort_limit <= cfg.joints[group].torque_nm, group

def test_model_joint_ranges_within_config():
    import mujoco
    from dogbird_training.robot_config import REPO_ROOT
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    m = mujoco.MjModel.from_xml_path(str(REPO_ROOT / cfg.model_xml))
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        group = next((g for g in ("hip", "thigh", "calf") if g in name), None)
        if group is None: continue
        lo, hi = (math.radians(v) for v in cfg.joints[group].range_deg)
        assert m.jnt_range[j][0] >= lo - 1e-6 and m.jnt_range[j][1] <= hi + 1e-6, name
```

Note on `test_unitree_actuators_do_not_exceed_config`: if the constant names in `go2_constants.py` differ from `GO2_ACTUATOR_<GROUP>`, read the module and match its real names. The assertion itself stays exactly as written.

- [ ] **Step 3: Run the tests to verify they fail**

Run: `cd training && uv run pytest tests/test_robot_config.py -v`
Expected: FAIL with `ModuleNotFoundError: dogbird_training.robot_config`.

- [ ] **Step 4: Implement `load_robot_config` in `training/dogbird_training/robot_config.py`**

Use `yaml.safe_load`. Convert `range_deg` lists to tuples of floats. Error messages name the offending joint group. `REPO_ROOT` is found by walking up from this file to the directory containing `.git`.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `cd training && uv run pytest tests/test_robot_config.py -v`
Expected: 4 passed. If `test_model_joint_ranges_within_config` fails, the model's joint ranges are wider than the official spec. **Do not loosen the config.** Record the discrepancy in `training/README.md` and stop for a decision.

- [ ] **Step 6: Commit**

```bash
git add config/robots/go2_edu.yaml training/dogbird_training training/tests/test_robot_config.py
git commit -m "feat(training): Go2 EDU robot config with actuator-realism checks"
```

---

### Task 3: Gap-and-drop sub-terrain with an uneven landing

**Files:**
- Create: `training/dogbird_training/terrains.py`
- Test: `training/tests/test_terrains.py`

**Interfaces:**
- Consumes: mjlab 1.6.0's `SubTerrainCfg`, `TerrainGeometry`, and `TerrainOutput` from `mjlab.terrains.terrain_generator`. A sub-terrain implements `function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput` and adds geoms to `spec.body("terrain")`.
- Produces: `@dataclass(kw_only=True) class GapDropTerrainCfg(SubTerrainCfg)` with these fields (all lengths in metres; each `*_range` is interpolated by `difficulty` from index 0 to index 1):
  - `size: tuple[float, float] = (8.0, 4.0)`: x along the jump direction.
  - `takeoff_length: float = 3.0`
  - `gap_width_range: tuple[float, float] = (0.10, 0.80)`
  - `drop_range: tuple[float, float] = (0.05, 0.40)`: how far the landing top sits below the take-off top.
  - `roughness_range: tuple[float, float] = (0.0, 0.08)`: maximum ± deviation of landing cells.
  - `foothold_cell: float = 0.10`: edge length of the square landing cells. (As executed: changed to 0.20 on 2026-11-28 by user decision, after a GPU-memory experiment and an intermittent MuJoCo Warp crash on 10 cm cells. See `training/experiments/`.)
  - `pit_depth: float = 2.0`: depth of the gap floor below the take-off top.
  - `far_lip_height: float = 0.0`: height of an optional lip at the landing's near edge, above the nominal landing top. Plan 5 uses it for occlusion.
- Produces: the terrain's `TerrainOutput.origin` is on the take-off platform at `(takeoff_length - 0.5, size[1] / 2, 0.0)`, facing +x.
- Produces: the geometry contract that later plans rely on:
  - take-off top at z = 0 for x in [0, takeoff_length];
  - gap for x in (takeoff_length, takeoff_length + w), with the floor at z = −pit_depth;
  - landing from x = takeoff_length + w to size[0], made of `foothold_cell` boxes whose tops lie in [−drop − r, −drop + r].

- [ ] **Step 1: Write `training/tests/test_terrains.py`**

```python
import mujoco, numpy as np, pytest
from dogbird_training.terrains import GapDropTerrainCfg

def build(cfg, difficulty, seed=0):
    spec = mujoco.MjSpec(); spec.worldbody.add_body(name="terrain")
    out = cfg.function(difficulty, spec, np.random.default_rng(seed))
    return out, spec.compile()

def height_at(model, x, y):
    data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    geomid = np.array([-1], dtype=np.int32)
    d = mujoco.mj_ray(model, data, np.array([x, y, 5.0]), np.array([0, 0, -1.0]),
                      None, 1, -1, geomid)
    return 5.0 - d

def test_gap_width_at_difficulty_extremes():
    cfg = GapDropTerrainCfg()
    for diff, w in ((0.0, 0.10), (1.0, 0.80)):
        _, m = build(cfg, diff)
        y = cfg.size[1] / 2
        assert height_at(m, cfg.takeoff_length - 0.01, y) == pytest.approx(0.0, abs=1e-6)
        assert height_at(m, cfg.takeoff_length + w / 2, y) == pytest.approx(-cfg.pit_depth, abs=1e-6)
        assert height_at(m, cfg.takeoff_length + w + 0.05, y) < 0.0

def test_landing_heights_within_roughness_band():
    cfg = GapDropTerrainCfg()
    _, m = build(cfg, 1.0, seed=3)
    drop, r = cfg.drop_range[1], cfg.roughness_range[1]
    start = cfg.takeoff_length + cfg.gap_width_range[1]
    for x in np.arange(start + 0.05, cfg.size[0] - 0.05, cfg.foothold_cell):
        for y in np.arange(0.05, cfg.size[1] - 0.05, cfg.foothold_cell):
            z = height_at(m, x, y)
            assert -drop - r - 1e-6 <= z <= -drop + r + 1e-6

def test_flat_landing_at_zero_roughness():
    cfg = GapDropTerrainCfg(roughness_range=(0.0, 0.0))
    _, m = build(cfg, 0.5)
    drop = float(np.interp(0.5, [0, 1], cfg.drop_range))
    x = cfg.takeoff_length + float(np.interp(0.5, [0, 1], cfg.gap_width_range)) + 1.0
    assert height_at(m, x, cfg.size[1] / 2) == pytest.approx(-drop, abs=1e-6)

def test_same_seed_same_terrain():
    cfg = GapDropTerrainCfg()
    _, a = build(cfg, 0.7, seed=11); _, b = build(cfg, 0.7, seed=11)
    np.testing.assert_array_equal(a.geom_pos, b.geom_pos)
    np.testing.assert_array_equal(a.geom_size, b.geom_size)

def test_origin_on_takeoff_platform():
    cfg = GapDropTerrainCfg()
    out, _ = build(cfg, 0.3)
    np.testing.assert_allclose(out.origin, [cfg.takeoff_length - 0.5, cfg.size[1] / 2, 0.0])

def test_far_lip_raises_landing_near_edge():
    cfg = GapDropTerrainCfg(far_lip_height=0.10, roughness_range=(0.0, 0.0))
    _, m = build(cfg, 0.0)
    x = cfg.takeoff_length + cfg.gap_width_range[0] + 0.02
    assert height_at(m, x, cfg.size[1] / 2) == pytest.approx(-cfg.drop_range[0] + 0.10, abs=1e-6)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd training && uv run pytest tests/test_terrains.py -v`
Expected: FAIL with `ImportError: cannot import name 'GapDropTerrainCfg'`.

- [ ] **Step 3: Implement `GapDropTerrainCfg.function(...)` in `training/dogbird_training/terrains.py`**

All geometry is box geoms added to `spec.body("terrain")`, so they behave identically in MuJoCo Warp and CPU MuJoCo:
- **Take-off platform:** one box, top at z = 0.
- **Pit floor:** one box under the gap, top at z = −`pit_depth`.
- **Landing:** a grid of `foothold_cell` boxes. Each top is −drop + `rng.uniform(-r, r)`, and each extends down to −`pit_depth`, so there are no holes underneath.
- **Optional far lip:** one box spanning y, one `foothold_cell` deep, at the landing's near edge.

Interpolate `w`, `drop`, and `r` with `lo + difficulty * (hi - lo)`. Return a `TerrainGeometry` per geom, coloured with mjlab's height colouring or a fixed grey. Draw all randomness from `rng` only.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd training && uv run pytest tests/test_terrains.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add training/dogbird_training/terrains.py training/tests/test_terrains.py
git commit -m "feat(training): gap-and-drop sub-terrain with uneven foothold landing"
```

---

### Task 4: Gap smoke task: a Go2 training on our terrain in mjlab

**Files:**
- Create: `training/dogbird_training/tasks/__init__.py`
- Create: `training/dogbird_training/tasks/gap_smoke.py`
- Test: `training/tests/test_gap_smoke_task.py`

**Interfaces:**
- Consumes: from `unitree_rl_mjlab`, `src.tasks.velocity.config.go2.env_cfgs.unitree_go2_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg`, `unitree_go2_ppo_runner_cfg()`, and `VelocityOnPolicyRunner`. From mjlab, `register_mjlab_task(task_id, env_cfg, play_env_cfg, rl_cfg, runner_cls)` and `TerrainGeneratorCfg`. `GapDropTerrainCfg` from Task 3.
- Produces: `gap_smoke_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg`. This is the Go2 rough config with `cfg.scene.terrain.terrain_generator` replaced by `TerrainGeneratorCfg(size=(8.0, 4.0), num_rows=6, curriculum=True, sub_terrains={"gap_drop": GapDropTerrainCfg()})`.
- Produces: the registered task id **`DogBird-GO2-GapSmoke`**. Importing `dogbird_training.tasks` registers it.
- This is a pipeline smoke test, **not** the jump policy. The reward stays Unitree's velocity reward. Plan 2 builds the first real jump task (flat drop-downs). Plan 5 builds the full one.

- [ ] **Step 1: Write `training/tests/test_gap_smoke_task.py`**

```python
import pytest, torch

def test_task_registered():
    import mjlab.tasks, src.tasks, dogbird_training.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks
    assert "DogBird-GO2-GapSmoke" in list_tasks()

def test_env_cfg_uses_gap_terrain():
    from dogbird_training.tasks.gap_smoke import gap_smoke_env_cfg
    from dogbird_training.terrains import GapDropTerrainCfg
    cfg = gap_smoke_env_cfg()
    subs = cfg.scene.terrain.terrain_generator.sub_terrains
    assert list(subs) == ["gap_drop"] and isinstance(subs["gap_drop"], GapDropTerrainCfg)

@pytest.mark.gpu
def test_env_steps_without_nan():
    from dogbird_training.tasks.gap_smoke import gap_smoke_env_cfg
    from mjlab.envs import ManagerBasedRlEnv
    cfg = gap_smoke_env_cfg(); cfg.scene.num_envs = 16
    env = ManagerBasedRlEnv(cfg, device="cuda")
    obs, _ = env.reset()
    for _ in range(20):
        obs, rew, term, trunc, _ = env.step(torch.zeros(env.action_space.shape, device="cuda"))
    assert torch.isfinite(rew).all()
    env.close()

@pytest.mark.gpu
def test_terrain_scan_sees_gap():
    from dogbird_training.tasks.gap_smoke import gap_smoke_env_cfg
    from mjlab.envs import ManagerBasedRlEnv
    cfg = gap_smoke_env_cfg(); cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cuda"); env.reset()
    scan = env.scene.sensors["terrain_scan"].data
    assert (scan.distances.max(dim=-1).values - scan.distances.min(dim=-1).values > 0.05).any()
    env.close()
```

Note on the GPU tests: the env class, the `action_space` attribute, and the scan data fields are mjlab 1.6.0 names as best known. If any differ, look them up in mjlab's `envs` and `sensor/raycast_sensor.py` and adapt the access. Keep each assertion's meaning: finite rewards, and a scan whose spread exceeds 0.05 m over the gap.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd training && uv run pytest tests/test_gap_smoke_task.py -v`
Expected: FAIL with `ModuleNotFoundError: dogbird_training.tasks`.

- [ ] **Step 3: Implement `gap_smoke_env_cfg` and the registration** in `training/dogbird_training/tasks/gap_smoke.py`, with `tasks/__init__.py` importing it.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd training && uv run pytest tests/test_gap_smoke_task.py -v`
Expected: 4 passed.

- [ ] **Step 5: Run a short training on the gap terrain, recording GPU memory**

```bash
cd training/third_party/unitree_rl_mjlab
uv run --project ../.. python -c "import dogbird_training.tasks, runpy, sys; sys.argv=['train.py','DogBird-GO2-GapSmoke','--env.scene.num-envs=2048','--agent.max-iterations=100']; runpy.run_path('scripts/train.py', run_name='__main__')"
```

While it runs: `nvidia-smi --query-gpu=memory.used --format=csv -l 5`.
Expected: 100 iterations complete. Peak memory stays below 9 GB at 2048 environments; if it doesn't, halve `num-envs` until it does. Record the working `num_envs` and the peak memory in `training/README.md`. That number is the stated default for later plans.

- [ ] **Step 6: Commit**

```bash
git add training/dogbird_training/tasks training/tests/test_gap_smoke_task.py training/README.md
git commit -m "feat(training): register Go2 gap smoke task on custom terrain"
```

---

### Task 5: Warp and CPU MuJoCo agree on landing contacts

The design's constraint is that training (MuJoCo Warp) and the demo (CPU MuJoCo) must collide the same way on landing primitives.

**Files:**
- Create: `training/dogbird_training/physics_parity.py`
- Test: `training/tests/test_physics_parity.py`

**Interfaces:**
- Consumes: `GapDropTerrainCfg` (Task 3), `load_robot_config` and `REPO_ROOT` (Task 2), and `mujoco_warp` 3.11.0.
- Produces: `drop_settle(model_xml_string: str, backend: Literal["cpu", "warp"], steps: int) -> np.ndarray`. It drops the Go2 from 0.3 m above a landing patch, holds joints at the model's default pose, steps `steps` times, and returns the final base position, shape `(3,)`.
- Produces: `scene_with_landing(seed: int, difficulty: float) -> str`, the MJCF XML of the Go2 model plus one `GapDropTerrainCfg` patch, with the robot placed above the landing.

- [ ] **Step 1: Write `training/tests/test_physics_parity.py`**

```python
import numpy as np, pytest
from dogbird_training.physics_parity import drop_settle, scene_with_landing

@pytest.mark.gpu
@pytest.mark.parametrize("seed,difficulty", [(0, 0.0), (1, 0.5), (2, 1.0)])
def test_warp_matches_cpu_on_landing(seed, difficulty):
    xml = scene_with_landing(seed, difficulty)
    cpu = drop_settle(xml, "cpu", steps=1000)
    warp = drop_settle(xml, "warp", steps=1000)
    assert np.linalg.norm(cpu - warp) < 0.02   # settled base within 2 cm
    assert cpu[2] > -0.5                        # landed on the patch, not in the pit
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd training && uv run pytest tests/test_physics_parity.py -v`
Expected: FAIL with `ModuleNotFoundError: dogbird_training.physics_parity`.

- [ ] **Step 3: Implement `scene_with_landing` and `drop_settle`** in `training/dogbird_training/physics_parity.py`

Build the scene with `mujoco.MjSpec`: attach the Go2 from the config's `model_xml`, and add a `terrain` body filled by `GapDropTerrainCfg.function`. For the `"warp"` backend, use `mujoco_warp.put_model` / `put_data` / `step`, with one world, and read `qpos[:3]` back. Use the same timestep and the same initial `qpos` in both backends.

- [ ] **Step 4: Run the test to verify it passes**

Run: `cd training && uv run pytest tests/test_physics_parity.py -v`
Expected: 3 passed. **If a case fails, don't widen the 2 cm tolerance.** Record which difficulty diverges in `training/README.md` and stop for a decision. Divergence means the landing primitives aren't safe to train on.

- [ ] **Step 5: Run the full suite, then commit**

Run: `cd training && uv run pytest -v`
Expected: all tests pass (20 at this point, including the GPU tests: 3 environment + 4 config + 6 terrain + 4 smoke + 3 parity). Task 6 adds 2 more.

```bash
git add training/dogbird_training/physics_parity.py training/tests/test_physics_parity.py training/README.md
git commit -m "test(training): Warp and CPU MuJoCo agree on landing contacts"
```

---

### Task 6: Off-the-shelf check: the `parkour_mjlab` Go2 PIE policy on our gaps

This is the design's "test existing models first" step for Stage 0 (spec: `14-delivery-stages.md`). It **measures** a released, real-limit Go2 parkour policy on our terrain. It's a baseline, not pass/fail. PIE was trained on steps and climbs, so poor gap performance is expected, and that is itself the evidence that we need to train our own policy.

**Files:**
- Add submodule: `training/third_party/parkour_mjlab`
- Create: `training/dogbird_training/scene_export.py`
- Create: `training/offshelf/pie_gap_sweep.py` (runs in parkour_mjlab's own environment)
- Test: `training/tests/test_scene_export.py`

**Interfaces:**
- Consumes: `GapDropTerrainCfg` (Task 3) and `height_at` (the test helper in `tests/test_terrains.py`; move it to `training/tests/helpers.py` so both test files share it).
- Produces, in `dogbird_training.scene_export`:
  - `export_gap_scene(gap_width: float, drop: float, roughness: float, seed: int, path: Path) -> Path`. It writes a standalone MJCF of one `GapDropTerrainCfg` patch, with the requested values set by making each range a single value (e.g. `gap_width_range = (w, w)`), and a body named `terrain`. No robot.
  - `export_sweep(out_dir: Path) -> list[Path]`. It exports the grid: gap widths 0.10–0.80 m in steps of 0.10 m, drops (0.05, 0.15, 0.25, 0.40) m, and roughness 0. That's 32 scenes, named `gap_w{w:.2f}_d{d:.2f}.xml`.
- This isolates the version mismatch. Our environment (mjlab 1.6.0, MuJoCo 3.11.0) writes plain MJCF. `parkour_mjlab` (mjlab 1.2.0, MuJoCo 3.5.0) only reads it.

- [ ] **Step 1: Write `training/tests/test_scene_export.py`**

```python
import mujoco, pytest
from dogbird_training.scene_export import export_gap_scene, export_sweep
from helpers import height_at

def test_exported_scene_has_gap_where_expected(tmp_path):
    p = export_gap_scene(0.50, 0.25, 0.0, seed=0, path=tmp_path / "s.xml")
    m = mujoco.MjModel.from_xml_path(str(p))
    takeoff = 3.0  # GapDropTerrainCfg default takeoff_length
    assert height_at(m, takeoff - 0.01, 2.0) == pytest.approx(0.0, abs=1e-6)
    assert height_at(m, takeoff + 0.25, 2.0) == pytest.approx(-2.0, abs=1e-6)
    assert height_at(m, takeoff + 0.60, 2.0) == pytest.approx(-0.25, abs=1e-6)

def test_sweep_grid(tmp_path):
    paths = export_sweep(tmp_path)
    assert len(paths) == 32
    assert (tmp_path / "gap_w0.80_d0.40.xml") in paths
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd training && uv run pytest tests/test_scene_export.py -v`
Expected: FAIL with `ModuleNotFoundError: dogbird_training.scene_export`.

- [ ] **Step 3: Implement `export_gap_scene` and `export_sweep`** in `training/dogbird_training/scene_export.py`, using `mujoco.MjSpec` and `spec.to_xml()`. Then move `height_at` into `training/tests/helpers.py` and import it in `test_terrains.py` as well.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd training && uv run pytest tests/test_scene_export.py tests/test_terrains.py -v`
Expected: 8 passed.

- [ ] **Step 5: Give parkour_mjlab its own environment, and run its own demo first as a sanity check**

```bash
git submodule add https://github.com/yhx1203/parkour_mjlab.git training/third_party/parkour_mjlab
cd training/third_party/parkour_mjlab && uv venv --python 3.11 .venv && uv pip install --python .venv -e .
.venv/bin/python deploy/pie/sim2sim/go2_pie_sim2sim.py --checkpoint-file logs/rsl_rl/go2_pie/policy.onnx
```

Expected: the Go2 walks and climbs the stairs scene in the viewer. Record the submodule commit in `training/README.md`. If the released checkpoint fails on its own scene, record that and **stop this task there**: the baseline is "not usable", which is a valid outcome.

- [ ] **Step 6: Write `training/offshelf/pie_gap_sweep.py`**

Adapt the scene setup and policy loop from `deploy/pie/sim2sim/go2_pie_sim2sim.py`. Load each exported scene, attach parkour_mjlab's Go2 (its `src/assets/robots/unitree_go2/xmls/go2.xml`) 1.0 m before the take-off edge, facing +x, and command a forward velocity of 1.0 m/s. Per scene, run 20 trials, each with the start position offset randomly by ±0.2 m (seeded). Score each trial with the design's jump success criteria:
- the Dog lands upright on the landing (base z > −drop − 0.5);
- no trunk or knee contact with the edges;
- it stays stable for 2 s.

The "within 15 cm of the landing target" criterion doesn't apply, because PIE takes no target. Write `$DOGBIRD_DATA/offshelf/pie_gap_sweep.csv` with columns `gap_width, drop, trials, successes, success_rate`.

- [ ] **Step 7: Run the sweep**

```bash
cd training && uv run python -c "from dogbird_training.scene_export import export_sweep; from pathlib import Path; import os; export_sweep(Path(os.environ.get('DOGBIRD_DATA', os.path.expanduser('~/dogbird_data'))) / 'offshelf/scenes')"
third_party/parkour_mjlab/.venv/bin/python offshelf/pie_gap_sweep.py --scenes "$DOGBIRD_DATA/offshelf/scenes"
```

Expected: a CSV with 32 rows. Record in `training/README.md` the largest gap and drop with `success_rate >= 0.9`, or "none". Note that PIE jumps **with a run-up**, while our target is a standing jump, so this is an upper reference.

- [ ] **Step 8: Commit**

```bash
git add .gitmodules training/third_party/parkour_mjlab training/dogbird_training/scene_export.py training/offshelf training/tests/test_scene_export.py training/tests/helpers.py training/tests/test_terrains.py training/README.md
git commit -m "test(training): measure off-the-shelf Go2 PIE policy on our gap terrain"
```

---

## Out of scope here (later plans)

- **Plan 2:** the first jump task. Standing jumps onto flat drop-down platforms (this plan's terrain with `roughness_range = (0, 0)`), real limits, a perfect height map, and a first measured envelope. It decides whether the Go2 is enough, or the scene shrinks or the As2 is evaluated, before Stage 1.
- **Plan 3:** the LiDAR, camera, and depth sensor mount poses (filled from Unitree's description), the C++ simulator, and the oracle stand-ins.
- **Plan 5:** the full jump task: uneven landings, the training-map synthesis calibrated on real recorded maps, the visibility rule, and the envelope measurement.
