#!/usr/bin/env python3
"""Plan 7b Task 3: Generate publication-ready Stage 5 Milestone 1 figures from raw eval CSVs/JSONs.

Reads strictly from:
  - `$DOGBIRD_DATA/eval/stage5_split/{ablation_results.csv, pie_results.csv, occluded_stress_results.csv, summary.json}`
  - `$DOGBIRD_DATA/eval/stage5_e2e/{e2e_results.csv, refusal_curve.csv, summary.json}`
  - `config/jump_envelope.yaml`

Produces 3 crisp figures (< 200 KB each) in `--out-dir` (default `docs/media/2026-12-03_plan-7-stage5-showcase`):
  1. `ablation_bar.png`
  2. `refusal_curve.png`
  3. `hardware_safety.png`
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOGBIRD_DATA = Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))
DEFAULT_SPLIT_DIR = DEFAULT_DOGBIRD_DATA / "eval/stage5_split"
DEFAULT_E2E_DIR = DEFAULT_DOGBIRD_DATA / "eval/stage5_e2e"
DEFAULT_OUT_DIR = REPO_ROOT / "docs/media/2026-12-03_plan-7-stage5-showcase"
DEFAULT_ENVELOPE = REPO_ROOT / "config/jump_envelope.yaml"


def _load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def plot_ablation_bar(split_summary: dict, e2e_summary: dict, out_path: Path) -> None:
    labels = [
        "Fused\n(Split N=100)",
        "Bird-only\n(Dog blanked)",
        "Dog-only\n(Bird blanked)",
        "PIE Baseline\n(Run-up depth)",
        "Live E2E\nGo2 EDU (N=20)",
        "Live E2E\nGo2 X (N=10)",
    ]
    entries = [
        split_summary["ablation"]["fused"],
        split_summary["ablation"]["bird_only"],
        split_summary["ablation"]["dog_only"],
        split_summary["pie"],
        e2e_summary["e2e_go2_edu"],
        e2e_summary["e2e_go2_x"],
    ]
    rates = [100.0 * e.get("success_rate", 0.0) for e in entries]
    lo_errs = [100.0 * max(0.0, e.get("success_rate", 0.0) - e.get("success_ci95", [0.0, 0.0])[0]) for e in entries]
    hi_errs = [100.0 * max(0.0, e.get("success_ci95", [0.0, 0.0])[1] - e.get("success_rate", 0.0)) for e in entries]
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#7f7f7f", "#2ca02c", "#17becf"]

    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=130)
    x = np.arange(len(labels))
    bars = ax.bar(x, rates, yerr=[lo_errs, hi_errs], capsize=5, color=colors, edgecolor="#222222", linewidth=0.8)
    ax.axvline(3.5, color="#888888", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.text(1.5, 104, "Split Batch (N=100, Calibrated Map Noise)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.text(4.5, 104, "Full Live ROS 2 (mode:=real)", ha="center", va="bottom", fontsize=9, fontweight="bold")

    for bar, rate, e in zip(bars, rates, entries):
        k = e.get("success_count", 0)
        n = e.get("n", 0)
        y_txt = min(100.0, rate + (100.0 * (e.get("success_ci95", [0.0, 0.0])[1] - e.get("success_rate", 0.0))) + 3.0)
        ax.text(bar.get_x() + bar.get_width() / 2.0, y_txt, f"{rate:.0f}%\n({k}/{n})", ha="center", va="bottom", fontsize=8.5)

    ax.set_ylim(0, 115)
    ax.set_ylabel("Strict 0-N Success Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_title("Dog & Bird Stage 5: 3-Way Map Ablation, PIE Baseline & Live mode:=real E2E (95% Wilson CI)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_refusal_curve(refusal_rows: list[dict], envelope_path: Path, out_path: Path) -> None:
    env = yaml.safe_load(envelope_path.read_text()) or {}
    max_by_r = env.get("max_gap_by_drop_and_roughness", {})

    widths = sorted({float(r["gap_width"]) for r in refusal_rows})
    roughs = sorted({float(r["roughness"]) for r in refusal_rows})
    grid = np.full((len(roughs), len(widths)), np.nan)
    labels = [["" for _ in widths] for _ in roughs]

    for r in refusal_rows:
        ri = roughs.index(float(r["roughness"]))
        wi = widths.index(float(r["gap_width"]))
        acc = int(r["accepted"])
        grid[ri, wi] = acc
        mw = float(r.get("measured_width_m", 0.0))
        labels[ri][wi] = f"{'JUMP' if acc else 'REFUSE'}\n({mw:.2f}m)"

    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=130)
    cmap = matplotlib.colors.ListedColormap(["#d95f5f", "#4caf50"])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    for ri in range(len(roughs)):
        for wi in range(len(widths)):
            ax.text(wi, ri, labels[ri][wi], ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        # Draw measured envelope boundary from config/jump_envelope.yaml at drop=0.25 m.
        r_key = roughs[ri]
        env_max = float(max_by_r.get(r_key, max_by_r.get(str(r_key), {})).get(0.25, 0.0))
        # Find boundary between widths <= env_max and > env_max
        b_idx = sum(1 for w in widths if w <= env_max + 1e-6) - 0.5
        ax.plot([b_idx, b_idx], [ri - 0.48, ri + 0.48], color="#ffd700", linewidth=2.6)

    ax.set_xticks(range(len(widths)))
    ax.set_xticklabels([f"{w:.2f} m" for w in widths], fontsize=9)
    ax.set_yticks(range(len(roughs)))
    ax.set_yticklabels([f"{r:.2f} m" for r in roughs], fontsize=9)
    ax.set_xlabel("True Gap Width (m) at Drop = 0.25 m")
    ax.set_ylabel("Landing Roughness (m)")
    ax.set_title("Live mode:=real Planner Refusal Curve vs. Measured Jump Envelope (Gold Line)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_hardware_safety(split_rows: list[dict], e2e_rows: list[dict], out_path: Path) -> None:
    fused_split = [r for r in split_rows if r.get("mode") == "fused"]
    edu_e2e = [r for r in e2e_rows if r.get("variant") == "go2_edu"]
    go2x_e2e = [r for r in e2e_rows if r.get("variant") == "go2_x"]

    groups = [
        ("Split Fused\n(N=100)", fused_split, "#1f77b4"),
        ("Live Go2 EDU\n(N=20)", edu_e2e, "#2ca02c"),
        ("Live Go2 X\n(N=10)", go2x_e2e, "#17becf"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), dpi=130)

    # Panel 1: Per-foot landing GRF (BW) — boxplot + median/p95 annotations
    grf_data = [[float(r["peak_foot_grf_bw"]) for r in g[1]] for g in groups]
    bp1 = axes[0].boxplot(grf_data, tick_labels=[g[0] for g in groups], patch_artist=True, showfliers=False)
    for patch, (_, _, col) in zip(bp1["boxes"], groups):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    for idx, vals in enumerate(grf_data, start=1):
        if vals:
            med = float(np.median(vals))
            p95 = float(np.percentile(vals, 95))
            axes[0].scatter([idx], [p95], color="#d62728", marker="^", s=45, zorder=5, label="p95" if idx == 1 else None)
            axes[0].text(idx, med + 0.4, f"med {med:.1f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel("Peak Per-Foot Landing GRF (× Body Weight)")
    axes[0].set_title("Per-Foot Impact GRF (Median Box + p95 ▲)")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)
    axes[0].legend(loc="upper right", fontsize=8)

    # Panel 2: Peak Total Mechanical Power (W) vs Go2 3000 W ceiling
    pwr_data = [[float(r["peak_power_w"]) for r in g[1]] for g in groups]
    bp2 = axes[1].boxplot(pwr_data, tick_labels=[g[0] for g in groups], patch_artist=True, showfliers=True)
    for patch, (_, _, col) in zip(bp2["boxes"], groups):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    axes[1].axhline(3000.0, color="#d62728", linestyle="--", linewidth=1.6, label="Go2 3000 W Ceiling")
    for idx, vals in enumerate(pwr_data, start=1):
        if vals:
            med = float(np.median(vals))
            mx = float(np.max(vals))
            axes[1].text(idx, mx + 60, f"max {mx:.0f} W", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylim(0, 3350)
    axes[1].set_ylabel("Peak Total Mechanical Power ∑|τ·ω| (W)")
    axes[1].set_title("Mechanical Power vs. Go2 3000 W Ceiling")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    axes[1].legend(loc="lower right", fontsize=8)

    fig.suptitle("Go2 Hardware-Safety Telemetry (Real DC-Motor Limits: 23.5 / 45 N·m)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Stage 5 Milestone 1 publication-ready plots.")
    ap.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    ap.add_argument("--e2e-dir", type=Path, default=DEFAULT_E2E_DIR)
    ap.add_argument("--envelope", type=Path, default=DEFAULT_ENVELOPE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    split_summary = json.loads((args.split_dir / "summary.json").read_text())
    e2e_summary = json.loads((args.e2e_dir / "summary.json").read_text())
    split_rows = _load_csv(args.split_dir / "ablation_results.csv")
    e2e_rows = _load_csv(args.e2e_dir / "e2e_results.csv")
    refusal_rows = _load_csv(args.e2e_dir / "refusal_curve.csv")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p1 = args.out_dir / "ablation_bar.png"
    p2 = args.out_dir / "refusal_curve.png"
    p3 = args.out_dir / "hardware_safety.png"

    plot_ablation_bar(split_summary, e2e_summary, p1)
    plot_refusal_curve(refusal_rows, args.envelope, p2)
    plot_hardware_safety(split_rows, e2e_rows, p3)

    for p in (p1, p2, p3):
        kb = p.stat().st_size / 1024.0
        print(f"Wrote {p} ({kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
