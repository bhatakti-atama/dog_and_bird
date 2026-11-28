#!/usr/bin/env bash
# Live view of the GPU-memory experiment. Ctrl+C to close.
D="$HOME/dogbird_data/experiments/gpu_memory"
while true; do
  clear
  echo "=== GPU-memory experiment — $(date +%H:%M:%S)   (Ctrl+C to close) ==="
  echo
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
  echo
  echo "--- Results so far (one line per finished run) ---"
  grep -E '^\{|^DogBird|^Unitree|wrote' "$D/run.log" 2>/dev/null \
    | sed -E 's/.*"task": "([^"]*)", "num_envs": ([0-9]+).*"outcome": "([^"]*)", "peak_card_mib": ([0-9]+).*"mean_iter_s": ([0-9.]*).*/\1  envs=\2  \3  peak=\4 MiB  iter=\5 s/' \
    | tail -n 30
  echo
  LATEST=$(ls -t "$D"/logs_gpu_memory/*.log 2>/dev/null | head -1)
  echo "--- Current run: $(basename "${LATEST:-none}") ---"
  [ -n "$LATEST" ] && grep -aE "Learning iteration|Iteration time|out of memory|Error" "$LATEST" | tail -n 4
  if ! pgrep -f "experiments/gpu_memory/run.py" >/dev/null; then echo; echo ">>> Experiment finished. Results: $D/results.csv"; fi
  sleep 2
done
