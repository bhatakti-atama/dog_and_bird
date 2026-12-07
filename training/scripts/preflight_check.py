#!/usr/bin/env python3
"""Mandatory $0 local RTX 3080 pre-flight gate before launching any task on RunPod RTX 5090.

Runs the EXACT registered mjlab task (identical terrain geometry, roughness, rewards,
observations, domain randomization, and real Go2 actuator limits) via ``train_resumable.py`` —
changing ONLY ``--num-envs`` (local 10 GB VRAM capacity) and ``--total-iterations`` (short run).

Verifies:
  1. Zero physics NaNs / zero crashes (``--max-crashes 0``).
  2. Positive learning signal (final mean reward strictly higher than initial mean reward).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parents[1]
TRAIN_RESUMABLE = TRAINING_ROOT / "scripts" / "train_resumable.py"

_ITER_RE = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
_REW_RE = re.compile(r"Mean reward:\s+([+-]?\d+(?:\.\d+)?)")
_LEN_RE = re.compile(r"Mean episode length:\s+([+-]?\d+(?:\.\d+)?)")
_SPS_RE = re.compile(r"Steps per second:\s+(\d+)")


def parse_training_log(text: str) -> dict:
    iters: list[int] = []
    rewards: list[float] = []
    ep_lens: list[float] = []
    sps_list: list[int] = []

    for line in text.splitlines():
        if m := _ITER_RE.search(line):
            iters.append(int(m[1]))
        elif m := _REW_RE.search(line):
            rewards.append(float(m[1]))
        elif m := _LEN_RE.search(line):
            ep_lens.append(float(m[1]))
        elif m := _SPS_RE.search(line):
            sps_list.append(int(m[1]))

    init_window = rewards[: min(10, len(rewards))]
    final_window = rewards[-min(10, len(rewards)) :]
    init_rew = sum(init_window) / len(init_window) if init_window else float("nan")
    final_rew = sum(final_window) / len(final_window) if final_window else float("nan")
    mean_sps = int(sum(sps_list) / len(sps_list)) if sps_list else 0

    return {
        "iterations_logged": len(iters),
        "last_iter": iters[-1] if iters else -1,
        "init_mean_reward": round(init_rew, 3) if init_window else None,
        "final_mean_reward": round(final_rew, 3) if final_window else None,
        "reward_delta": round(final_rew - init_rew, 3) if (init_window and final_window) else None,
        "final_ep_len": round(ep_lens[-1], 1) if ep_lens else None,
        "mean_steps_per_sec": mean_sps,
        "has_nan": "contains NaN values" in text or "NaN" in text,
    }


def run_preflight(
    task: str,
    *,
    iterations: int = 150,
    num_envs: int = 1024,
    run_name: str | None = None,
    seed: int = 42,
    min_reward_delta: float = 0.5,
) -> dict:
    rname = run_name or f"preflight_{task.lower().replace('-', '_')}"
    cmd = [
        sys.executable,
        str(TRAIN_RESUMABLE),
        task,
        "--total-iterations",
        str(iterations),
        "--num-envs",
        str(num_envs),
        "--run-name",
        rname,
        "--seed",
        str(seed),
        "--max-crashes",
        "0",
    ]
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    print(f"[preflight] Running $0 local 3080 check: {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=TRAINING_ROOT, env=env, capture_output=True, text=True)
    elapsed_s = round(time.monotonic() - t0, 1)

    combined = proc.stdout + "\n" + proc.stderr
    stats = parse_training_log(combined)
    reasons: list[str] = []
    if proc.returncode != 0:
        reasons.append(f"non-zero exit code {proc.returncode}")
    if stats["has_nan"]:
        reasons.append("physics/observation NaN detected")
    if stats["reward_delta"] is None:
        reasons.append("no reward curve parsed")
    elif stats["reward_delta"] < min_reward_delta:
        reasons.append(
            f"reward_delta {stats['reward_delta']:+.3f} < min_reward_delta {min_reward_delta:+.3f} "
            f"(init={stats['init_mean_reward']}, final={stats['final_mean_reward']})"
        )

    result = {
        "task": task,
        "num_envs": num_envs,
        "iterations": iterations,
        "elapsed_sec": elapsed_s,
        "exit_code": proc.returncode,
        "passed": len(reasons) == 0,
        "reasons": reasons,
        **stats,
    }
    if proc.returncode != 0:
        result["stderr_tail"] = "\n".join(combined.splitlines()[-25:])
    return result


def main() -> int:
    p = argparse.ArgumentParser(description="Local RTX 3080 pre-flight check before RunPod GPU launch.")
    p.add_argument("tasks", nargs="+", help="One or more registered mjlab task IDs")
    p.add_argument("--iterations", type=int, default=150)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-reward-delta", type=float, default=0.5)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    results = []
    all_passed = True
    for task in args.tasks:
        res = run_preflight(
            task,
            iterations=args.iterations,
            num_envs=args.num_envs,
            seed=args.seed,
            min_reward_delta=args.min_reward_delta,
        )
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        print(
            f"[preflight] {status} {task}: "
            f"rew {res['init_mean_reward']} -> {res['final_mean_reward']} "
            f"(delta={res['reward_delta']}), ep_len={res['final_ep_len']}, "
            f"sps={res['mean_steps_per_sec']}, time={res['elapsed_sec']}s"
            + (f" | reasons={res['reasons']}" if res["reasons"] else ""),
            flush=True,
        )
        if not res["passed"]:
            all_passed = False

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
