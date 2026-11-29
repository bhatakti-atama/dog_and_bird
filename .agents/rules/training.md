---
trigger: glob
globs: "**/training/**, **/config/robots/**"
---

# Training & Robot Config Rules

- **Environment isolation:** `training/` uses Python 3.11 via `uv` (`training/.venv`), completely separate from ROS 2 Jazzy. `training/third_party/parkour_mjlab/` has its own `.venv` (mjlab 1.2.0 / MuJoCo 3.5.0); exchange only MJCF scenes, CSVs, and stdlib-only `dogbird_training/jump_rules.py`.
- **Pinned versions:** Never upgrade `mjlab==1.6.0`, `mujoco==3.11.0`, `mujoco-warp==3.11.0`, `rsl-rl-lib==5.4.2`, or `torch==2.9.1` silently.
- **Single source of truth for Go2 limits:** All torque, velocity, and joint range limits live in `config/robots/go2_edu.yaml`. Code must read them from there and never hardcode or exceed them.
- **Shared scoring rule:** Any jump evaluation or sweep must use `dogbird_training.jump_rules.is_failure_contact_geom` and the constants in `jump_rules.py`. Never loosen the contact rule or limits to help training.
- **GPU discipline:** Never run two trainings simultaneously, and never run training alongside the live simulator/demo on the RTX 3080 (10 GB).
- **Outputs & logs:** Keep checkpoints, logs, and raw sweeps under `$DOGBIRD_DATA` (default `~/dogbird_data`), never in git.
- **Test commands (from `training/`):** `uv run pytest -v` (full suite) or `uv run pytest -v -m "not gpu"` (CPU-only). Use `MUJOCO_GL=egl` for headless rendering or `parkour_mjlab`.
