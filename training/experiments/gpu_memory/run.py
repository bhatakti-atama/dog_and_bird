"""GPU-memory experiment: what limits num_envs on the gap terrain?

For each task variant: describe the compiled model (geom count, Warp broadphase, contact and
constraint buffer sizes), then run short trainings at increasing num_envs until one runs out
of memory, recording the card's peak memory and the mean iteration time.

Run from training/third_party/unitree_rl_mjlab (train.py writes ./logs there):

    uv run --project ../.. python ../../experiments/gpu_memory/run.py --out <results.csv>

Nothing else may use the GPU while it runs: memory is read for the whole card.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = [f"DogBird-GO2-Mem-{n}" for n in (
    "cell10_rows6", "cell20_rows6", "cell40_rows6", "flatland_rows6",
    "cell10_rows3", "cell10_rows6_maxmatch64")] + ["Unitree-GO2-Rough"]
NUM_ENVS = (512, 1024, 2048, 4096)

DESCRIBE = r"""
import json, sys
sys.path.insert(0, {here!r})
import mjlab.tasks, src.tasks, variants  # noqa: F401  register tasks
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
cfg = load_env_cfg({task!r}); cfg.scene.num_envs = 4
env = ManagerBasedRlEnv(cfg, device="cuda")
m, wm = env.sim.mj_model, env.sim.wp_model
d = env.sim._wp_data
print("DESCRIBE " + json.dumps({{
  "ngeom": int(m.ngeom),
  "broadphase": __import__("mujoco_warp")._src.types.BroadphaseType(int(wm.opt.broadphase)).name,
  "nconmax_per_world": int(d.naconmax // 4),
  "njmax": int(d.njmax),
  "contact_sensor_maxmatch": int(cfg.sim.contact_sensor_maxmatch),
}}))
env.close()
"""

TRAIN = r"""
import runpy, sys
sys.path.insert(0, {here!r})
import variants  # noqa: F401  register tasks
sys.argv = ["train.py", {task!r}, "--env.scene.num-envs={n}", "--agent.max-iterations={iters}"]
runpy.run_path("scripts/train.py", run_name="__main__")
"""


def gpu_used_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(out.strip().splitlines()[0])


def run_with_peak(code: str, log: Path) -> tuple[int, int, str]:
    """Run python code in a fresh process; return (returncode, peak card MiB, output)."""
    peak = 0
    with log.open("w") as f:
        proc = subprocess.Popen([sys.executable, "-c", code], stdout=f, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            peak = max(peak, gpu_used_mib())
            time.sleep(0.5)
    return proc.returncode, peak, log.read_text()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--tasks", nargs="*", default=TASKS, help="subset of task ids")
    parser.add_argument("--repeats", type=int, default=1,
                        help="runs per num_envs; with >1, only out-of-memory stops the sweep")
    args = parser.parse_args()
    logdir = args.out.parent / "logs_gpu_memory"
    logdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for task in args.tasks:
        rc, _, out = run_with_peak(DESCRIBE.format(here=str(HERE), task=task),
                                   logdir / f"{task}_describe.log")
        desc = {}
        for line in out.splitlines():
            if line.startswith("DESCRIBE "):
                desc = json.loads(line[len("DESCRIBE "):])
        print(task, desc if desc else f"describe failed rc={rc}", flush=True)

        for n in NUM_ENVS:
          oom_seen = False
          for rep in range(args.repeats):
            time.sleep(3)
            baseline = gpu_used_mib()
            suffix = f"_r{rep}" if args.repeats > 1 else ""
            rc, peak, out = run_with_peak(
                TRAIN.format(here=str(HERE), task=task, n=n, iters=args.iters),
                logdir / f"{task}_{n}{suffix}.log")
            iter_times = [float(x) for x in re.findall(r"Iteration time:\s*([0-9.]+)s", out)]
            steady = iter_times[3:] or iter_times
            oom = "out of memory" in out.lower()
            crash = "illegal memory access" in out.lower()
            row = {
                "task": task, "num_envs": n, **desc,
                "repeat": rep,
                "outcome": "ok" if rc == 0 else ("oom" if oom else
                           ("crash_illegal_memory_access" if crash else f"error rc={rc}")),
                "peak_card_mib": peak, "baseline_mib": baseline, "delta_mib": peak - baseline,
                "iterations": len(iter_times),
                "mean_iter_s": round(sum(steady) / len(steady), 3) if steady else "",
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            if rc != 0 and (args.repeats == 1 or oom):
                oom_seen = True
                break
          if oom_seen:
            break

    fields = ["task", "num_envs", "repeat", "ngeom", "broadphase", "nconmax_per_world", "njmax",
              "contact_sensor_maxmatch", "outcome", "peak_card_mib", "baseline_mib",
              "delta_mib", "iterations", "mean_iter_s"]
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
