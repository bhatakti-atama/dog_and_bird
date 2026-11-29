#!/usr/bin/env bash
# Peak whole-card GPU memory and seconds per iteration for DogBird-GO2-StandJump, 50 iterations.
# Usage: experiments/gpu_memory_stand_jump/measure.sh 1024 2048 4096
set -u
OUT="$(cd "$(dirname "$0")" && pwd)"
cd "$OUT/../../third_party/unitree_rl_mjlab"
for n in "$@"; do
  log="$OUT/run_${n}.log"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$OUT/mem_${n}.txt" &
  smi=$!
  start=$(date +%s)
  MUJOCO_GL=egl uv run --project ../.. python -c "import dogbird_training.tasks, runpy, sys; sys.argv=['train.py','DogBird-GO2-StandJump','--env.scene.num-envs=$n','--agent.max-iterations=50']; runpy.run_path('scripts/train.py', run_name='__main__')" > "$log" 2>&1
  rc=$?
  kill $smi
  peak=$(sort -n "$OUT/mem_${n}.txt" | tail -1)
  it=$(grep -oP 'Iteration time:\s*\K[0-9.]+' "$log" | tail -40 | awk '{s+=$1} END {if (NR) printf "%.3f", s/NR}')
  echo "num_envs=$n exit=$rc peak_MiB=$peak mean_iter_s=${it:-NA} wall_s=$(( $(date +%s) - start ))"
done
