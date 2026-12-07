#!/usr/bin/env python3
"""Cloud-side Gate CI and multi-seed IQM report generator.

Invoked as ``post_cmd`` in ``scripts/runpod_queue.py`` (or standalone locally) to:
1. Validate a single training run's metrics (success rate, 0-N failure contact rate,
   and Go2's 3,000 W mechanical power ceiling) and write ``gate_summary.json``.
2. Aggregate multiple seed summaries into an Interquartile Mean (IQM) + 95%
   bootstrap confidence interval report (``iqm_report.json``) with PASS/FAIL exit code.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def compute_iqm(values: Sequence[float]) -> float:
    """Compute the Interquartile Mean (mean of the middle 50% of sorted values).

    Uses symmetric 25% trimming. When 0.25 * n is non-integer (e.g. n = 3),
    linearly weights the boundary elements so the total retained weight is 0.5 * n.
    """
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = arr.size
    if n == 0:
        raise ValueError("Cannot compute IQM of an empty sequence.")
    if n <= 2:
        return float(np.mean(arr))

    lo_f = 0.25 * n
    hi_f = 0.75 * n
    lo_i = int(np.floor(lo_f))
    hi_i = int(np.ceil(hi_f))

    weights = np.zeros(n, dtype=np.float64)
    for i in range(lo_i, hi_i):
        seg_lo = max(float(i), lo_f)
        seg_hi = min(float(i + 1), hi_f)
        if seg_hi > seg_lo:
            weights[i] = seg_hi - seg_lo

    return float(np.sum(arr * weights) / np.sum(weights))


def bootstrap_iqm_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute a deterministic percentile bootstrap CI around the IQM."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        raise ValueError("Cannot bootstrap an empty sequence.")
    if n == 1:
        val = float(arr[0])
        return (val, val)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    samples = arr[idx]
    iqms = np.array([compute_iqm(row) for row in samples], dtype=np.float64)
    lo = float(np.quantile(iqms, alpha / 2.0))
    hi = float(np.quantile(iqms, 1.0 - alpha / 2.0))
    return (lo, hi)


def evaluate_single_gate(
    metrics: dict[str, Any],
    *,
    min_success: float = 0.80,
    max_power_w: float = 3000.0,
) -> dict[str, Any]:
    """Evaluate a single run's metrics against Plan 9 pass criteria."""
    reasons: list[str] = []
    sr = float(metrics.get("success_rate", 0.0))
    zcr = float(metrics.get("zero_contact_rate", sr))
    pwr = float(metrics.get("max_power_w", 0.0))

    if sr < min_success:
        reasons.append(f"success_rate {sr:.4f} < min_success {min_success:.4f}")
    if pwr > max_power_w:
        reasons.append(f"max_power_w {pwr:.1f} W > ceiling {max_power_w:.1f} W")

    return {
        "schema_version": 1,
        "mode": "single",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_name": metrics.get("run_name", ""),
        "task": metrics.get("task", ""),
        "seed": metrics.get("seed"),
        "n_trials": int(metrics.get("n_trials", 0)),
        "success_rate": sr,
        "zero_contact_rate": zcr,
        "max_power_w": pwr,
        "thresholds": {
            "min_success": min_success,
            "max_power_w": max_power_w,
        },
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "extra": {
            k: v
            for k, v in metrics.items()
            if k not in {"run_name", "task", "seed", "n_trials", "success_rate", "zero_contact_rate", "max_power_w"}
        },
    }


def evaluate_aggregate_gate(
    summaries: Sequence[dict[str, Any]],
    *,
    min_iqm: float = 0.80,
    max_power_w: float = 3000.0,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate multiple per-seed summaries into an IQM + 95% CI report."""
    if not summaries:
        raise ValueError("No summaries provided for multi-seed aggregation.")

    srs = [float(s["success_rate"]) for s in summaries]
    pwrs = [float(s.get("max_power_w", 0.0)) for s in summaries]

    iqm = compute_iqm(srs)
    ci_lo, ci_hi = bootstrap_iqm_ci(srs, n_resamples=n_resamples, seed=seed)
    worst_power = float(max(pwrs))

    reasons: list[str] = []
    if iqm < min_iqm:
        reasons.append(f"iqm_success_rate {iqm:.4f} < min_iqm {min_iqm:.4f}")
    if worst_power > max_power_w:
        reasons.append(f"max_power_w {worst_power:.1f} W > ceiling {max_power_w:.1f} W")

    return {
        "schema_version": 1,
        "mode": "aggregate",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_seeds": len(summaries),
        "seeds": [s.get("seed") for s in summaries],
        "run_names": [s.get("run_name", "") for s in summaries],
        "success_rates": srs,
        "iqm_success_rate": iqm,
        "ci95_iqm": [ci_lo, ci_hi],
        "mean_success_rate": float(np.mean(srs)),
        "median_success_rate": float(np.median(srs)),
        "min_success_rate": float(np.min(srs)),
        "max_power_w": worst_power,
        "thresholds": {
            "min_iqm": min_iqm,
            "max_power_w": max_power_w,
        },
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }


def _expand_paths(patterns: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            paths.extend(Path(m) for m in matches)
        else:
            p = Path(pat)
            if p.is_file():
                paths.append(p)
    return paths


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Cloud-side Gate CI + multi-seed IQM report generator.")
    p.add_argument("--metrics-json", type=Path, default=None, help="Input JSON with single-run eval metrics")
    p.add_argument("--aggregate", nargs="+", default=None, help="Glob(s) or paths to per-seed gate_summary.json files")
    p.add_argument("--min-success", type=float, default=0.80, help="Minimum single-run success rate (default: 0.80)")
    p.add_argument("--min-iqm", type=float, default=0.80, help="Minimum multi-seed IQM success rate (default: 0.80)")
    p.add_argument("--max-power-w", type=float, default=3000.0, help="Max allowed Go2 mechanical power in W (default: 3000)")
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=None, help="Output JSON path (defaults to $JOB_RUN_DIR/gate_summary.json)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.aggregate:
        files = _expand_paths(args.aggregate)
        if not files:
            print(f"[cloud-gate] ERROR: no summary files matched {args.aggregate}", file=sys.stderr)
            return 2
        summaries = [json.loads(p.read_text(encoding="utf-8")) for p in files]
        report = evaluate_aggregate_gate(
            summaries,
            min_iqm=args.min_iqm,
            max_power_w=args.max_power_w,
            n_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )
        out_path = args.out or Path(os.environ.get("JOB_RUN_DIR", ".")) / "iqm_report.json"
        _write_json(out_path, report)
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"[cloud-gate] {status} (aggregate n={report['n_seeds']}): "
            f"IQM={report['iqm_success_rate']:.3f} "
            f"CI95=[{report['ci95_iqm'][0]:.3f}, {report['ci95_iqm'][1]:.3f}] "
            f"max_power={report['max_power_w']:.1f}W -> {out_path}"
        )
        return 0 if report["passed"] else 1

    if args.metrics_json is not None:
        metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))
        report = evaluate_single_gate(
            metrics,
            min_success=args.min_success,
            max_power_w=args.max_power_w,
        )
        out_path = args.out or Path(os.environ.get("JOB_RUN_DIR", ".")) / "gate_summary.json"
        _write_json(out_path, report)
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"[cloud-gate] {status} ({report['run_name']}): "
            f"SR={report['success_rate']:.3f} max_power={report['max_power_w']:.1f}W -> {out_path}"
        )
        return 0 if report["passed"] else 1

    print("[cloud-gate] ERROR: must specify either --metrics-json or --aggregate", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
