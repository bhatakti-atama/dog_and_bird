#!/usr/bin/env python3
"""Sequential resumable job-queue runner executed inside a RunPod worker pod.

Reads a YAML or JSON manifest of training jobs, runs each job through
``training/scripts/train_resumable.py``, skips already-completed jobs (via
``.done`` markers) if a pod restarts mid-batch, supports chaining warm starts
between jobs via ``from_job: <prev_run_name>``, runs optional ``post_cmd``
evaluation hooks, and writes a structured ``manifest.json`` listing every
exported ``policy.onnx`` and final checkpoint path for download.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_ROOT = REPO_ROOT / "training"
TRAIN_RESUMABLE = TRAINING_ROOT / "scripts" / "train_resumable.py"
_CKPT_RE = re.compile(r"^model_(\d+)\.pt$")


def load_queue(path: Path) -> list[dict[str, Any]]:
    """Load jobs list from a YAML or JSON queue manifest."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required to read YAML queue files; run inside training/.venv"
            ) from exc
        data = yaml.safe_load(text)

    if isinstance(data, list):
        jobs = data
    elif isinstance(data, dict) and isinstance(data.get("jobs"), list):
        jobs = data["jobs"]
    else:
        raise ValueError(f"Queue file {path} must be a list or a mapping with a 'jobs' list.")

    if not jobs:
        raise ValueError(f"Queue file {path} contains no jobs.")

    for idx, job in enumerate(jobs):
        if not isinstance(job, dict):
            raise ValueError(f"Job #{idx} must be a mapping.")
        for req in ("task", "iterations", "run_name"):
            if req not in job or job[req] in (None, ""):
                raise ValueError(f"Job #{idx} is missing required field '{req}'.")
    return jobs


def newest_checkpoint_in(run_dir: Path) -> Path | None:
    """Return the highest-numbered model_<i>.pt under any segment of run_dir."""
    best: tuple[int, Path] | None = None
    if not run_dir.exists():
        return None
    for p in run_dir.glob("*/model_*.pt"):
        m = _CKPT_RE.match(p.name)
        if m and (best is None or int(m[1]) > best[0]):
            best = (int(m[1]), p)
    return best[1] if best else None


def newest_onnx_in(run_dir: Path) -> Path | None:
    """Return the most recently modified policy.onnx under run_dir, if any."""
    if not run_dir.exists():
        return None
    candidates = sorted(
        run_dir.glob("*/policy.onnx"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def resolve_run_dir(task_id: str, run_name: str) -> Path:
    """Resolve the exact run directory using train_resumable.run_dir_for."""
    sys.path.insert(0, str(TRAINING_ROOT / "scripts"))
    import train_resumable  # type: ignore

    return train_resumable.run_dir_for(task_id, run_name)


def build_train_cmd(job: dict[str, Any], init_ckpt: Path | None) -> list[str]:
    """Build the train_resumable.py command line for one job."""
    cmd = [
        sys.executable,
        str(TRAIN_RESUMABLE),
        str(job["task"]),
        "--total-iterations",
        str(int(job["iterations"])),
        "--num-envs",
        str(int(job.get("num_envs", 4096))),
        "--run-name",
        str(job["run_name"]),
        "--seed",
        str(int(job.get("seed", 42))),
        "--max-crashes",
        str(int(job.get("max_crashes", 5))),
    ]
    if init_ckpt is not None:
        cmd += ["--init-checkpoint", str(init_ckpt)]
        if job.get("keep_normalizer", False):
            cmd.append("--keep-normalizer")
        if "min_std" in job and job["min_std"] is not None:
            cmd += ["--min-std", str(job["min_std"])]
        if "init_lr" in job and job["init_lr"] is not None:
            cmd += ["--init-lr", str(job["init_lr"])]
    return cmd


def _write_manifest(manifest_path: Path, records: list[dict[str, Any]]) -> None:
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dogbird_data": os.environ.get("DOGBIRD_DATA", ""),
        "jobs": records,
    }
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)


def run_queue(
    queue_path: Path,
    results_dir: Path,
    manifest_path: Path,
    dry_run: bool = False,
) -> int:
    jobs = load_queue(queue_path)
    results_dir.mkdir(parents=True, exist_ok=True)
    completed_ckpts: dict[str, Path] = {}
    records: list[dict[str, Any]] = []

    for idx, job in enumerate(jobs):
        run_name = str(job["run_name"])
        task_id = str(job["task"])
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", run_name).strip("_") or f"job{idx}"
        done_marker = results_dir / f"job_{idx:02d}_{safe_name}.done"

        init_ckpt: Path | None = None
        if job.get("from_job"):
            prev_name = str(job["from_job"])
            if prev_name in completed_ckpts:
                init_ckpt = completed_ckpts[prev_name]
            elif not dry_run:
                raise RuntimeError(
                    f"Job '{run_name}' requested from_job='{prev_name}', "
                    f"but no checkpoint was recorded for '{prev_name}'."
                )
        elif job.get("init_checkpoint"):
            init_ckpt = Path(str(job["init_checkpoint"])).expanduser()
            if not dry_run and not init_ckpt.is_file():
                raise FileNotFoundError(
                    f"Job '{run_name}' init_checkpoint not found: {init_ckpt}"
                )

        cmd = build_train_cmd(job, init_ckpt)
        if dry_run:
            print(f"[runpod-queue DRY-RUN] job {idx} ({run_name}): {' '.join(cmd)}", flush=True)
            records.append({"run_name": run_name, "task": task_id, "status": "dry_run", "cmd": cmd})
            continue

        run_dir = resolve_run_dir(task_id, run_name)
        if done_marker.exists():
            ckpt = newest_checkpoint_in(run_dir)
            onnx = newest_onnx_in(run_dir)
            print(f"[runpod-queue] Skipping already-completed job '{run_name}' ({done_marker.name})", flush=True)
            if ckpt is not None:
                completed_ckpts[run_name] = ckpt
            records.append(
                {
                    "run_name": run_name,
                    "task": task_id,
                    "status": "skipped_done",
                    "run_dir": str(run_dir),
                    "checkpoint": str(ckpt) if ckpt else None,
                    "onnx": str(onnx) if onnx else None,
                }
            )
            _write_manifest(manifest_path, records)
            continue

        print(f"[runpod-queue] === Job {idx + 1}/{len(jobs)}: {run_name} ({task_id}) ===", flush=True)
        print(f"[runpod-queue] CMD: {' '.join(cmd)}", flush=True)
        t0 = time.monotonic()
        env = os.environ.copy()
        env.setdefault("MUJOCO_GL", "egl")
        rc = subprocess.call(cmd, cwd=TRAINING_ROOT, env=env)
        elapsed_s = round(time.monotonic() - t0, 1)

        ckpt = newest_checkpoint_in(run_dir)
        onnx = newest_onnx_in(run_dir)
        record: dict[str, Any] = {
            "run_name": run_name,
            "task": task_id,
            "iterations": int(job["iterations"]),
            "num_envs": int(job.get("num_envs", 4096)),
            "elapsed_sec": elapsed_s,
            "exit_code": rc,
            "run_dir": str(run_dir),
            "checkpoint": str(ckpt) if ckpt else None,
            "onnx": str(onnx) if onnx else None,
            "status": "success" if rc == 0 else "failed",
        }

        if rc != 0:
            records.append(record)
            _write_manifest(manifest_path, records)
            print(f"[runpod-queue] Job '{run_name}' failed (exit={rc}). Stopping queue.", flush=True)
            return rc

        if ckpt is not None:
            completed_ckpts[run_name] = ckpt

        post_cmd = job.get("post_cmd")
        if post_cmd:
            post_env = env.copy()
            if ckpt is not None:
                post_env["JOB_CHECKPOINT"] = str(ckpt)
            if onnx is not None:
                post_env["JOB_ONNX"] = str(onnx)
            post_env["JOB_RUN_DIR"] = str(run_dir)
            print(f"[runpod-queue] Running post_cmd for '{run_name}': {post_cmd}", flush=True)
            post_rc = subprocess.call(post_cmd, shell=True, cwd=TRAINING_ROOT, env=post_env)
            record["post_cmd_exit_code"] = post_rc
            if post_rc != 0:
                record["status"] = "post_cmd_failed"
                records.append(record)
                _write_manifest(manifest_path, records)
                return post_rc

        done_marker.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        records.append(record)
        _write_manifest(manifest_path, records)
        print(
            f"[runpod-queue] Finished '{run_name}' in {elapsed_s}s "
            f"(ckpt={ckpt}, onnx={onnx})",
            flush=True,
        )

    if dry_run:
        _write_manifest(manifest_path, records)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queue", type=Path, required=True, help="YAML or JSON queue manifest")
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory for .done markers")
    parser.add_argument("--manifest", type=Path, required=True, help="Output manifest.json path")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = parser.parse_args(argv)
    return run_queue(args.queue, args.results_dir, args.manifest, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
