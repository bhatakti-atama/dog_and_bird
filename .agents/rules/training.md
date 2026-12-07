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

- **RunPod RTX 5090 (32 GB) sizing:** `num_envs = 4096` uses ~10 GiB VRAM (~88% peak SM utilization, ~122–155k steps/s). For future multi-job cloud bursts (Plans 10–12), consider `num_envs = 8192` (~18–20 GiB VRAM) with proportionally fewer iterations to maximize environment-step throughput per billed GPU-hour.
- **Mandatory $0 Local RTX 3080 Pre-Flight Gate:** Before launching any new or modified RL task on RunPod, run `uv run python scripts/preflight_check.py <TASK_ID> --iterations 150 --num-envs 1024` locally on the RTX 3080. The environment fidelity (terrain, roughness, rewards, observations, DR, Go2 limits) MUST be 100% identical to the 5090 run — only `num_envs` and `iterations` differ. Require **0 NaNs (`--max-crashes 0`)** and a strictly positive learning curve before spending cloud GPU dollars.
- **RunPod Cost Hygiene:** Persist `WARP_CACHE_PATH=/workspace/.cache/warp` and `TORCHINDUCTOR_CACHE_DIR=/workspace/.cache/torch` on the Network Volume (compile Warp kernels once across Plans 9–12), use `--max-crashes 2` (fail fast on physics bugs), and validate 1 seed through strict `cloud_gate.py` PASS before launching additional seeds for multi-seed IQM.
