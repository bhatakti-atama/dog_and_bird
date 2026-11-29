---
name: training-workflow
description: Run, resume, evaluate, and render media for Go2 mjlab training and parkour_mjlab baselines in training/. Use when running pytest, train_resumable.py, CPU/Warp sweeps, or generating verification media.
---

# Dog & Bird Training & Evaluation Workflow

Use this skill for all operations in `training/` and `docs/media/`.

## 1. Environments & data directory

- **Main training env (`training/.venv`):** Python 3.11 via `uv`. Install/sync with `cd training && UV_HTTP_TIMEOUT=600 uv sync` (long timeout needed for ~3 GB torch/CUDA wheels).
- **PIE baseline env (`training/third_party/parkour_mjlab/.venv`):** Separate env with mjlab 1.2.0 / MuJoCo 3.5.0. Always prefix headless runs with `MUJOCO_GL=egl`.
- **Data directory (`$DOGBIRD_DATA`):** Defaults to `~/dogbird_data`. Ensure `$DOGBIRD_DATA/logs` exists and `training/third_party/unitree_rl_mjlab/logs` symlinks to it before training. Never store checkpoints, logs, or raw sweep CSVs in git.

## 2. Running tests

```bash
cd training
uv run pytest -v                           # full suite (includes GPU tests on RTX 3080)
uv run pytest -v -m "not gpu"              # CPU-only tests
```

## 3. Resumable training & warm starts

Because 10 cm terrain cells showed intermittent Warp ray-cast crashes (worked around with 20 cm cells / flat boxes), always run multi-hundred-iteration training via `scripts/train_resumable.py`:

```bash
cd training && MUJOCO_GL=egl uv run python scripts/train_resumable.py <task_id> \
  --total-iterations <N> --num-envs 1024 --run-name <name> [--init-checkpoint <model.pt>]
```

- Check `nvidia-smi` / active background processes first: **never run two GPU trainings at once** or alongside a live simulator demo.
- Record every reward-weight or curriculum change and its reason in `training/README.md`.
- Save run logs in `.agents/runs/<plan-slug>/` when executing a plan.

## 4. Evaluation & verification media

- Score jump policies with `dogbird_training.jump_rules.is_failure_contact_geom` and `jump_rules` constants so results match the PIE baseline table (gap width × drop).
- Render review media (< 1 MB per video) with `MUJOCO_GL=egl` into `docs/media/<date>_<feature>_<commit>/`, and include a `README.md` verification record stating commit SHA, actual test-suite output at branch tip, what to inspect in each file, PASS/FAIL verdict, and regeneration commands.
