"""Run an mjlab training to a total iteration count, resuming after crashes.

MuJoCo Warp crashes intermittently (training/experiments/warp_crash/), so long runs must
survive a dead process. This runs Unitree's scripts/train.py in a child process, saving every
50 iterations. When the child exits non-zero it relaunches with --agent.resume from the newest
checkpoint and the remaining iterations, until the total is reached or --max-crashes
consecutive crashes happen.

Each run's segments live under one directory,
    $DOGBIRD_DATA/logs/rsl_rl/<experiment>/<run-name>/<timestamp>_seg<k>/,
because train.py makes a fresh timestamped directory on every launch. RSL-RL saves model_<i>
after iteration i (0-based) and continues its numbering from a loaded checkpoint, re-running
iteration i; a finished N-iteration run ends at model_<N-1>. Crashes are appended to
<run-name>/crashes.log.

    uv run python scripts/train_resumable.py DogBird-GO2-StandJump \
        --total-iterations 10000 --num-envs 1024 --run-name full
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parents[1]
UNITREE_ROOT = TRAINING_ROOT / "third_party" / "unitree_rl_mjlab"
SAVE_INTERVAL = 50
_CKPT = re.compile(r"^model_(\d+)\.pt$")

_CHILD = (
    "import sys, runpy, dogbird_training.tasks; "
    "sys.argv = ['train.py'] + sys.argv[1:]; "
    "runpy.run_path('scripts/train.py', run_name='__main__')"
)


def experiment_name(task_id: str) -> str:
    import dogbird_training.tasks  # noqa: F401  (registers the tasks)
    from mjlab.tasks.registry import load_rl_cfg

    return load_rl_cfg(task_id).experiment_name


def run_dir_for(task_id: str, run_name: str) -> Path:
    """Where this run's segments live (through the submodule's logs -> $DOGBIRD_DATA link)."""
    return (UNITREE_ROOT / "logs" / "rsl_rl" / experiment_name(task_id) / run_name).resolve()


def newest_checkpoint(run_dir: Path) -> Path | None:
    """The highest-numbered model_<i>.pt in any segment of the run, or None."""
    best: tuple[int, Path] | None = None
    for p in Path(run_dir).glob("*/model_*.pt"):
        m = _CKPT.match(p.name)
        if m and (best is None or int(m[1]) > best[0]):
            best = (int(m[1]), p)
    return best[1] if best else None


def _newest_index(run_dir: Path) -> int | None:
    ckpt = newest_checkpoint(run_dir)
    return int(_CKPT.match(ckpt.name)[1]) if ckpt else None


def remaining_iterations(run_dir: Path, total: int) -> int:
    """Iterations still to run: model_<i> means iterations 0..i are done."""
    i = _newest_index(run_dir)
    return total if i is None else max(total - (i + 1), 0)


def child_max_iterations(run_dir: Path, total: int) -> int:
    """--agent.max-iterations for the next segment: resuming from model_<i> runs range(i, total)."""
    i = _newest_index(run_dir)
    return total if i is None else total - i


def prepare_init(
    run_dir: Path,
    init_checkpoint: Path,
    lr: float = 1.0e-3,
    min_std: float = 0.35,
    keep_normalizer: bool = False,
) -> None:
    """Seed a new run with another stage's weights: <run_dir>/0000_init/model_0.pt.

    Does nothing once the run has a checkpoint, so a resumed run is never re-seeded.
    """
    from dogbird_training.warm_start import make_init_checkpoint

    if newest_checkpoint(run_dir) is None:
        make_init_checkpoint(
            init_checkpoint,
            Path(run_dir) / "0000_init" / "model_0.pt",
            lr=lr,
            min_std=min_std,
            keep_normalizer=keep_normalizer,
        )


def _child_args(task_id: str, args, run_dir: Path, segment: int) -> list[str]:
    exp = f"{experiment_name(task_id)}/{args.run_name}"
    argv = [
        task_id,
        f"--env.scene.num-envs={args.num_envs}",
        f"--agent.max-iterations={child_max_iterations(run_dir, args.total_iterations)}",
        f"--agent.save-interval={args.save_interval}",
        f"--agent.seed={args.seed}",
        f"--agent.experiment-name={exp}",
        f"--agent.run-name=seg{segment}",
    ]
    ckpt = newest_checkpoint(run_dir)
    if ckpt is not None:
        argv += [
            "--agent.resume=True",
            f"--agent.load-run={re.escape(ckpt.parent.name)}",
            f"--agent.load-checkpoint={re.escape(ckpt.name)}",
        ]
    return argv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("task_id")
    parser.add_argument("--total-iterations", type=int, required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default=datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    parser.add_argument("--max-crashes", type=int, default=5)
    parser.add_argument("--save-interval", type=int, default=SAVE_INTERVAL)
    parser.add_argument("--init-checkpoint", type=Path, default=None,
                        help="start from another stage's checkpoint (weights only; counters reset)")
    parser.add_argument("--keep-normalizer", action="store_true",
                        help="preserve obs_normalizer statistics for same-stage fine-tuning")
    parser.add_argument("--min-std", type=float, default=0.35,
                        help="minimum action std clamp on init checkpoint")
    parser.add_argument("--init-lr", type=float, default=1.0e-3,
                        help="initial learning rate on init checkpoint")
    args = parser.parse_args(argv)

    run_dir = run_dir_for(args.task_id, args.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.init_checkpoint is not None:
        prepare_init(
            run_dir,
            args.init_checkpoint.expanduser().resolve(),
            lr=args.init_lr,
            min_std=args.min_std,
            keep_normalizer=args.keep_normalizer,
        )
    crash_log = run_dir / "crashes.log"
    consecutive, segment = 0, 0
    while (remaining := remaining_iterations(run_dir, args.total_iterations)) > 0:
        cmd = [sys.executable, "-c", _CHILD, *_child_args(args.task_id, args, run_dir, segment)]
        print(f"[train_resumable] segment {segment}: {remaining} iterations left", flush=True)
        tail: deque[str] = deque(maxlen=20)
        proc = subprocess.Popen(cmd, cwd=UNITREE_ROOT, stderr=subprocess.PIPE, text=True)
        assert proc.stderr is not None
        for line in proc.stderr:
            sys.stderr.write(line)
            tail.append(line.rstrip("\n"))
        rc = proc.wait()
        segment += 1
        if rc == 0:
            consecutive = 0
            if remaining_iterations(run_dir, args.total_iterations) >= remaining:
                print("[train_resumable] clean exit without progress; giving up", flush=True)
                return 1
            continue
        consecutive += 1
        with crash_log.open("a") as f:
            f.write(f"crash {datetime.now().isoformat(timespec='seconds')} exit={rc} "
                    f"newest={newest_checkpoint(run_dir)}\n")
            f.writelines(f"  {l}\n" for l in tail)
        if consecutive >= args.max_crashes:
            print(f"[train_resumable] {consecutive} consecutive crashes; giving up", flush=True)
            return 1
    print(f"[train_resumable] done: {newest_checkpoint(run_dir)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
