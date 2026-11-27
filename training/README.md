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
