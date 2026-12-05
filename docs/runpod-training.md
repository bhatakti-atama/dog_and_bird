# RunPod Automated Cloud Training Guide

Run high-environment Go2 RL training bursts (4,096–8,192 envs on `1× RTX 5090 32 GB`) from your local machine, automatically pull exported `policy.onnx` and checkpoints back into `$DOGBIRD_DATA`, and terminate the pod so you pay **$0** for idle GPU time.

## Files

- [`scripts/runpod_launch.py`](../scripts/runpod_launch.py) — Local orchestrator (`setup`, `gpus`, `run`, `attach`, `pull`, `stop`, `terminate`, `status`). Uses Python 3 stdlib + `runpodctl` + `ssh` + `rsync` (no extra Python packages).
- [`scripts/runpod_worker.sh`](../scripts/runpod_worker.sh) — Pod-side bootstrapper and runner (persists `uv` cache & `$DOGBIRD_DATA` on `/workspace`, runs `train_resumable.py`, writes `manifest.json` + `STATUS`, and auto-stops the pod as a fallback if your local machine disconnects).
- [`scripts/runpod_queue.py`](../scripts/runpod_queue.py) — Sequential multi-job queue runner with `.done` resume markers and `from_job` warm-start chaining.
- [`config/runpod_jobs.example.yaml`](../config/runpod_jobs.example.yaml) — Example multi-job overnight burst manifest.

---

## One-Time Local Setup (5 minutes)

### 1. Install `runpodctl` (v3.1.1+)

```bash
curl -sSL https://raw.githubusercontent.com/runpod/runpodctl/main/install.sh | sudo bash
runpodctl update && runpodctl version
```

If `install.sh` returns a 404 (happens briefly when a brand-new GitHub tag is published before its binary assets upload), install the pinned `v3.1.1` Linux binary directly into `~/.local/bin` (no `sudo` needed):

```bash
mkdir -p ~/.local/bin
curl -fSL https://github.com/runpod/runpodctl/releases/download/v3.1.1/runpodctl-linux-amd64 -o ~/.local/bin/runpodctl
chmod +x ~/.local/bin/runpodctl
runpodctl version
```

### 2. Add your RunPod API key (git-ignored)

Create a key at <https://console.runpod.io/user/settings> and save it to `.env.runpod` in the repo root (`.env.*` is already in `.gitignore`):

```bash
echo 'RUNPOD_API_KEY=rpa_YOUR_KEY_HERE' > .env.runpod
chmod 600 .env.runpod
```

### 3. Generate and register an SSH key (must be done *before* creating a pod)

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ''
set -a && source .env.runpod && set +a
runpodctl ssh add-key --key-file ~/.ssh/id_ed25519.pub
```

### 4. Verify everything is ready

```bash
python3 scripts/runpod_launch.py setup
python3 scripts/runpod_launch.py gpus --filter 5090
```

---

## Usage

### Dry-run first (always free, creates nothing)

```bash
python3 scripts/runpod_launch.py run \
  --task DogBird-GO2-StandJump-Rough \
  --iterations 3000 \
  --num-envs 4096 \
  --run-name rough_5090_v1 \
  --dry-run
```

### Single training run (auto-download + auto-terminate)

```bash
python3 scripts/runpod_launch.py run \
  --task DogBird-GO2-StandJump-Rough \
  --iterations 3000 \
  --num-envs 4096 \
  --run-name rough_5090_v1
```

* Press `Ctrl+C` anytime to **detach** safely — training keeps running on the pod, and the pod will auto-stop after finishing so it never burns idle GPU credits.
* Re-attach later to finish downloading and terminate:
  ```bash
  python3 scripts/runpod_launch.py attach <POD_ID>
  ```

### Multi-job overnight burst

Copy and edit `config/runpod_jobs.example.yaml`, then launch:

```bash
python3 scripts/runpod_launch.py run --queue my_overnight_jobs.yaml
```

### Optional: Persistent RunPod Network Volume (skips ~3 GB PyTorch download on future pods)

If you create a RunPod Network Volume (e.g. 50 GB in a data center with RTX 5090 stock), pass its ID:

```bash
python3 scripts/runpod_launch.py run \
  --network-volume-id <VOL_ID> \
  --data-center-id <DC_ID> \
  --queue my_overnight_jobs.yaml
```

`training/.venv`, `UV_CACHE_DIR`, and `/workspace/dogbird_data` all persist on `/workspace`.

### Lifecycle & Cost-Safety Controls

| Flag / Command | Behavior |
| --- | --- |
| `--on-finish terminate` *(default)* | Verifies download into `$DOGBIRD_DATA`, then deletes the pod (**\$0** ongoing cost). On training failure, automatically downgrades to `stop` so you can inspect logs. |
| `--on-finish stop` | Stops GPU billing after download but keeps the pod volume disk. |
| `--on-finish keep` | Keeps the pod running for interactive SSH inspection. |
| `--onnx-only` | Downloads only `policy.onnx`, `manifest.json`, and logs (skips `*.pt` checkpoints for fast transfers). |
| `--pod-auto-stop-delay 180` | Pod-side fallback: stops the pod 180 s after training ends if your local machine went offline/asleep. |
| `python3 scripts/runpod_launch.py status` | Lists all pods on your RunPod account. |
| `python3 scripts/runpod_launch.py terminate <POD_ID>` | Immediately terminates a pod. |
