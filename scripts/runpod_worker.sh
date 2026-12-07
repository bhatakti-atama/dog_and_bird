#!/usr/bin/env bash
# Dog & Bird — RunPod Pod-Side Bootstrap & Resumable Training Worker
#
# Runs inside a RunPod GPU pod (either launched by scripts/runpod_launch.py over SSH
# or run directly via RunPod Container Start Command / interactive SSH).
#
# Features:
#   - Persists uv cache, training/.venv, and $DOGBIRD_DATA under /workspace (survives restarts
#     and reuses caches across pods when a RunPod Network Volume is attached).
#   - Bootstraps uv, unitree_rl_mjlab submodule, Python 3.11 venv (UV_HTTP_TIMEOUT=600),
#     and logs symlink -> $DOGBIRD_DATA/logs.
#   - Runs either a single training job (--task ...) or a sequential job queue (--queue jobs.yaml)
#     via training/scripts/train_resumable.py, skipping already-completed jobs on restart.
#   - Writes a machine-readable manifest.json and STATUS sentinel for scripts/runpod_launch.py.
#   - Optional cost-safety auto-stop (--auto-stop / --auto-stop-delay-sec N) so idle GPUs
#     stop billing automatically even if your local machine disconnects or sleeps.

set -euo pipefail

# ---------------------------------------------------------------------------
# Helpers & logging
# ---------------------------------------------------------------------------
ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
log() { echo "[runpod-worker $(ts)] $*" >&2; }
die() { log "ERROR: $*"; exit 1; }

# Load RunPod PID-1 environment variables when invoked over SSH (SSH shells don't inherit --env)
if [[ -f /etc/rp_environment ]]; then
  # shellcheck disable=SC1091
  set -a
  source /etc/rp_environment
  set +a
fi

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
WORKSPACE_ROOT="${RUNPOD_WORKSPACE:-/workspace}"
REPO_DIR="${WORKSPACE_ROOT}/dog_and_bird"
DOGBIRD_DATA="${DOGBIRD_DATA:-${WORKSPACE_ROOT}/dogbird_data}"
BATCH_ID="$(date -u +%Y%m%d_%H%M%S)"

TASK_ID=""
TOTAL_ITERATIONS=""
NUM_ENVS="4096"
RUN_NAME=""
SEED="42"
INIT_CHECKPOINT=""
KEEP_NORMALIZER="false"
MIN_STD="0.35"
INIT_LR="1e-3"
MAX_CRASHES="2"
POST_CMD=""

QUEUE_FILE=""
REPO_URL=""
REPO_BRANCH="main"
SKIP_ENV_TEST="false"
AUTO_STOP="false"
AUTO_STOP_DELAY_SEC="0"

usage() {
  cat <<'EOF'
Usage: runpod_worker.sh [OPTIONS]

Single-job mode:
  --task <TASK_ID>              mjlab task ID (e.g. DogBird-GO2-StandJump-Rough)
  --iterations <N>              Total training iterations
  --num-envs <E>                Number of parallel Warp envs (default: 4096)
  --run-name <NAME>             Run name under $DOGBIRD_DATA/logs/rsl_rl/<exp>/
  --seed <S>                    RNG seed (default: 42)
  --init-checkpoint <PATH>      Optional warm-start .pt checkpoint path
  --keep-normalizer             Preserve obs_normalizer stats on warm start
  --min-std <VAL>               Minimum action std clamp on warm start (default: 0.35)
  --init-lr <VAL>               Initial learning rate on warm start (default: 1e-3)
  --max-crashes <N>             Consecutive Warp crashes before failing (default: 5)
  --post-cmd <CMD>              Optional shell command to run inside training/ after training

Queue mode (sequential multi-job burst):
  --queue <PATH>                YAML/JSON job queue manifest (see config/runpod_jobs.example.yaml)

Bootstrap & lifecycle options:
  --repo-dir <DIR>              Repo path on pod (default: /workspace/dog_and_bird)
  --repo-url <URL>              If repo-dir is missing, git clone from this URL
  --repo-branch <BRANCH>        Git branch when cloning (default: main)
  --data-dir <DIR>              DOGBIRD_DATA path (default: /workspace/dogbird_data)
  --batch-id <ID>               Batch identifier for status/manifest directory
  --skip-env-test               Skip pytest pinned-versions check after uv sync
  --auto-stop                   Stop the pod via runpodctl on script exit (success or failure)
  --auto-stop-delay-sec <SEC>   Wait N seconds before auto-stopping (lets local rsync finish)
  -h, --help                    Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --task) TASK_ID="$2"; shift 2 ;;
    --iterations) TOTAL_ITERATIONS="$2"; shift 2 ;;
    --num-envs) NUM_ENVS="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --init-checkpoint) INIT_CHECKPOINT="$2"; shift 2 ;;
    --keep-normalizer) KEEP_NORMALIZER="true"; shift ;;
    --min-std) MIN_STD="$2"; shift 2 ;;
    --init-lr) INIT_LR="$2"; shift 2 ;;
    --max-crashes) MAX_CRASHES="$2"; shift 2 ;;
    --post-cmd) POST_CMD="$2"; shift 2 ;;
    --queue) QUEUE_FILE="$2"; shift 2 ;;
    --repo-dir) REPO_DIR="$2"; shift 2 ;;
    --repo-url) REPO_URL="$2"; shift 2 ;;
    --repo-branch) REPO_BRANCH="$2"; shift 2 ;;
    --data-dir) DOGBIRD_DATA="$2"; shift 2 ;;
    --batch-id) BATCH_ID="$2"; shift 2 ;;
    --skip-env-test) SKIP_ENV_TEST="true"; shift ;;
    --auto-stop) AUTO_STOP="true"; shift ;;
    --auto-stop-delay-sec) AUTO_STOP_DELAY_SEC="$2"; AUTO_STOP="true"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

if [[ -z "${QUEUE_FILE}" && -z "${TASK_ID}" ]]; then
  usage
  die "Must provide either --task <TASK_ID> or --queue <PATH>."
fi
if [[ -n "${TASK_ID}" && -z "${TOTAL_ITERATIONS}" ]]; then
  die "--iterations is required in single-job mode."
fi

export DOGBIRD_DATA
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONUNBUFFERED=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-${WORKSPACE_ROOT}/.cache/uv}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-${WORKSPACE_ROOT}/.cache/warp}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${WORKSPACE_ROOT}/.cache/torch}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export PATH="${HOME}/.local/bin:${PATH}"

RESULTS_DIR="${DOGBIRD_DATA}/runpod_results/${BATCH_ID}"
mkdir -p "${RESULTS_DIR}" "${DOGBIRD_DATA}/logs" "${UV_CACHE_DIR}" "${WARP_CACHE_PATH}" "${TORCHINDUCTOR_CACHE_DIR}"

STATUS_FILE="${RESULTS_DIR}/STATUS"
MANIFEST_FILE="${RESULTS_DIR}/manifest.json"
ACTIVE_BATCH_FILE="${DOGBIRD_DATA}/runpod_results/ACTIVE_BATCH"
echo "${BATCH_ID}" > "${ACTIVE_BATCH_FILE}"
echo "RUNNING" > "${STATUS_FILE}"

# ---------------------------------------------------------------------------
# Exit trap: record final status + optional cost-safety auto-stop
# ---------------------------------------------------------------------------
cleanup_and_maybe_stop() {
  local exit_code=$?
  if [[ "${exit_code}" -eq 0 ]]; then
    echo "SUCCESS" > "${STATUS_FILE}"
    log "Batch ${BATCH_ID} completed successfully. Manifest: ${MANIFEST_FILE}"
  else
    echo "FAILED:${exit_code}" > "${STATUS_FILE}"
    log "Batch ${BATCH_ID} FAILED with exit code ${exit_code}."
  fi

  if [[ "${AUTO_STOP}" == "true" ]]; then
    if [[ "${AUTO_STOP_DELAY_SEC}" -gt 0 ]]; then
      log "Auto-stop enabled: waiting ${AUTO_STOP_DELAY_SEC}s for local artifact download..."
      sleep "${AUTO_STOP_DELAY_SEC}"
    fi
    if [[ -f "${ACTIVE_BATCH_FILE}" ]] && [[ "$(cat "${ACTIVE_BATCH_FILE}")" != "${BATCH_ID}" ]]; then
      log "Skipping auto-stop: a newer batch ($(cat "${ACTIVE_BATCH_FILE}")) is now active on this pod."
      return 0
    fi
    if [[ -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
      log "Auto-stopping RunPod pod ${RUNPOD_POD_ID} to prevent idle GPU billing..."
      runpodctl pod stop "${RUNPOD_POD_ID}" 2>/dev/null \
        || runpodctl stop pod "${RUNPOD_POD_ID}" \
        || log "WARNING: runpodctl pod stop failed (exit $?)."
    else
      log "WARNING: --auto-stop requested, but RUNPOD_POD_ID or runpodctl is unavailable."
    fi
  fi
}
trap cleanup_and_maybe_stop EXIT

# ---------------------------------------------------------------------------
# 1. System & tool bootstrap (idempotent)
# ---------------------------------------------------------------------------
log "Starting Dog & Bird RunPod worker (batch=${BATCH_ID}, repo=${REPO_DIR}, data=${DOGBIRD_DATA})"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | while read -r line; do
    log "GPU: ${line}"
  done
else
  log "WARNING: nvidia-smi not found!"
fi

if ! command -v uv >/dev/null 2>&1; then
  log "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi
log "uv version: $(uv --version)"

# Install minimal headless rendering / build libraries if missing (Debian/Ubuntu pods)
if command -v apt-get >/dev/null 2>&1; then
  missing_pkgs=()
  for pkg in git rsync libegl1 libgl1 libglib2.0-0; do
    if ! dpkg -s "${pkg}" >/dev/null 2>&1; then
      missing_pkgs+=("${pkg}")
    fi
  done
  if [[ ${#missing_pkgs[@]} -gt 0 ]]; then
    log "Installing missing system packages: ${missing_pkgs[*]}"
    DEBIAN_FRONTEND=noninteractive apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${missing_pkgs[@]}"
  fi
fi

# ---------------------------------------------------------------------------
# 2. Repo & submodule bootstrap
# ---------------------------------------------------------------------------
if [[ ! -d "${REPO_DIR}/training" ]]; then
  if [[ -n "${REPO_URL}" ]]; then
    log "Cloning ${REPO_URL} (branch=${REPO_BRANCH}) into ${REPO_DIR}..."
    git clone --branch "${REPO_BRANCH}" --depth 1 "${REPO_URL}" "${REPO_DIR}"
  else
    die "Repo not found at ${REPO_DIR}/training and --repo-url was not provided."
  fi
fi

# Ensure .git marker exists at REPO_DIR (dogbird_training.robot_config walks up to .git)
if [[ ! -e "${REPO_DIR}/.git" ]]; then
  mkdir -p "${REPO_DIR}/.git"
  log "Created repo root marker ${REPO_DIR}/.git"
fi

UNITREE_DIR="${REPO_DIR}/training/third_party/unitree_rl_mjlab"
if [[ ! -f "${UNITREE_DIR}/scripts/train.py" ]]; then
  log "Initializing unitree_rl_mjlab submodule..."
  if [[ -f "${REPO_DIR}/.git/HEAD" ]]; then
    git -C "${REPO_DIR}" submodule update --init training/third_party/unitree_rl_mjlab
  else
    # Fallback when repo was rsynced without .git metadata
    mkdir -p "${REPO_DIR}/training/third_party"
    git clone https://github.com/unitreerobotics/unitree_rl_mjlab.git "${UNITREE_DIR}"
    git -C "${UNITREE_DIR}" checkout f954f6e28d214153a340e43e475853cbcc16df88
  fi
fi

# Symlink unitree_rl_mjlab/logs -> $DOGBIRD_DATA/logs
ln -sfn "${DOGBIRD_DATA}/logs" "${UNITREE_DIR}/logs"
log "Symlinked ${UNITREE_DIR}/logs -> ${DOGBIRD_DATA}/logs"

# ---------------------------------------------------------------------------
# 3. Python 3.11 uv sync (cached on /workspace)
# ---------------------------------------------------------------------------
cd "${REPO_DIR}/training"
log "Syncing Python 3.11 environment in ${REPO_DIR}/training (UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT})..."
uv sync

if [[ "${SKIP_ENV_TEST}" != "true" ]]; then
  log "Running environment version check..."
  uv run pytest tests/test_environment.py::test_pinned_versions -q
fi

# ---------------------------------------------------------------------------
# 4. Run single job or sequential queue
# ---------------------------------------------------------------------------
export RESULTS_DIR MANIFEST_FILE REPO_DIR DOGBIRD_DATA BATCH_ID

if [[ -n "${QUEUE_FILE}" ]]; then
  [[ -f "${QUEUE_FILE}" ]] || die "Queue file not found: ${QUEUE_FILE}"
  log "Running sequential job queue: ${QUEUE_FILE}"
  uv run python "${REPO_DIR}/scripts/runpod_queue.py" \
    --queue "${QUEUE_FILE}" \
    --results-dir "${RESULTS_DIR}" \
    --manifest "${MANIFEST_FILE}"
else
  RUN_NAME="${RUN_NAME:-runpod_${BATCH_ID}}"
  log "Running single job: task=${TASK_ID} iters=${TOTAL_ITERATIONS} envs=${NUM_ENVS} run=${RUN_NAME}"
  TMP_QUEUE="${RESULTS_DIR}/single_job.json"
  uv run python - "${TMP_QUEUE}" "${TASK_ID}" "${TOTAL_ITERATIONS}" "${NUM_ENVS}" \
    "${RUN_NAME}" "${SEED}" "${INIT_CHECKPOINT}" "${KEEP_NORMALIZER}" \
    "${MIN_STD}" "${INIT_LR}" "${MAX_CRASHES}" "${POST_CMD}" <<'PY'
import json, sys
out_path, task, iters, envs, run_name, seed, init_ckpt, keep_norm, min_std, init_lr, max_crashes, post_cmd = sys.argv[1:]
job = {
    "task": task,
    "iterations": int(iters),
    "num_envs": int(envs),
    "run_name": run_name,
    "seed": int(seed),
    "keep_normalizer": keep_norm.lower() == "true",
    "min_std": float(min_std),
    "init_lr": float(init_lr),
    "max_crashes": int(max_crashes),
}
if init_ckpt:
    job["init_checkpoint"] = init_ckpt
if post_cmd:
    job["post_cmd"] = post_cmd
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"jobs": [job]}, f, indent=2)
PY
  uv run python "${REPO_DIR}/scripts/runpod_queue.py" \
    --queue "${TMP_QUEUE}" \
    --results-dir "${RESULTS_DIR}" \
    --manifest "${MANIFEST_FILE}"
fi
