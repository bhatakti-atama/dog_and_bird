"""Unit tests for training/eval/cloud_gate.py (Cloud Gate CI + multi-seed IQM)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import cloud_gate  # noqa: E402


def test_iqm_and_bootstrap_ci_deterministic():
    vals = [0.60, 0.80, 0.85, 0.90, 0.95, 1.00, 0.20, 0.88]
    # Sorted: [0.20, 0.60, 0.80, 0.85, 0.88, 0.90, 0.95, 1.00]
    # Middle 50% (indices 2..5): [0.80, 0.85, 0.88, 0.90] -> mean = 0.8575
    iqm = cloud_gate.compute_iqm(vals)
    assert iqm == pytest.approx(0.8575, abs=1e-6)

    lo1, hi1 = cloud_gate.bootstrap_iqm_ci(vals, n_resamples=500, seed=123)
    lo2, hi2 = cloud_gate.bootstrap_iqm_ci(vals, n_resamples=500, seed=123)
    assert (lo1, hi1) == (lo2, hi2)
    assert lo1 <= iqm <= hi1


def test_iqm_small_sample_three_seeds():
    # For 3 seeds, fractional 25% trim weights are [0.25, 1.0, 0.25] / 1.5
    vals = [0.70, 0.85, 0.95]
    iqm = cloud_gate.compute_iqm(vals)
    expected = (0.25 * 0.70 + 1.0 * 0.85 + 0.25 * 0.95) / 1.5
    assert 0.70 <= iqm <= 0.95
    assert iqm == pytest.approx(expected, abs=1e-6)


def test_evaluate_gate_pass_and_fail_conditions(tmp_path: Path):
    metrics_pass = {
        "run_name": "runup_s42",
        "task": "DogBird-GO2-RunUpParkour",
        "seed": 42,
        "success_rate": 0.92,
        "zero_contact_rate": 0.92,
        "max_power_w": 2450.0,
        "n_trials": 50,
    }
    res_pass = cloud_gate.evaluate_single_gate(
        metrics_pass, min_success=0.80, max_power_w=3000.0
    )
    assert res_pass["passed"] is True
    assert res_pass["reasons"] == []

    # Fails power ceiling (> 3000 W) even if success_rate is high
    metrics_over_power = dict(metrics_pass, max_power_w=3150.0)
    res_power = cloud_gate.evaluate_single_gate(
        metrics_over_power, min_success=0.80, max_power_w=3000.0
    )
    assert res_power["passed"] is False
    assert any("power" in r.lower() for r in res_power["reasons"])

    # Fails success threshold
    metrics_low_sr = dict(metrics_pass, success_rate=0.65)
    res_sr = cloud_gate.evaluate_single_gate(
        metrics_low_sr, min_success=0.80, max_power_w=3000.0
    )
    assert res_sr["passed"] is False
    assert any("success" in r.lower() for r in res_sr["reasons"])


def test_cli_single_gate_from_metrics_json_and_aggregate(tmp_path: Path):
    summaries = []
    for seed, sr, pwr in [(42, 0.86, 2510.0), (43, 0.90, 2680.0), (44, 0.88, 2420.0)]:
        inp = tmp_path / f"raw_s{seed}.json"
        out = tmp_path / f"gate_s{seed}.json"
        inp.write_text(
            json.dumps(
                {
                    "run_name": f"runup_v1_s{seed}",
                    "task": "DogBird-GO2-RunUpParkour",
                    "seed": seed,
                    "success_rate": sr,
                    "zero_contact_rate": sr,
                    "max_power_w": pwr,
                    "n_trials": 50,
                }
            ),
            encoding="utf-8",
        )
        rc = cloud_gate.main(
            [
                "--metrics-json", str(inp),
                "--min-success", "0.80",
                "--max-power-w", "3000",
                "--out", str(out),
            ]
        )
        assert rc == 0
        summaries.append(str(out))

    agg_out = tmp_path / "iqm_report.json"
    rc_agg = cloud_gate.main(
        [
            "--aggregate", *summaries,
            "--min-iqm", "0.85",
            "--max-power-w", "3000",
            "--out", str(agg_out),
        ]
    )
    assert rc_agg == 0
    report = json.loads(agg_out.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["n_seeds"] == 3
    assert report["iqm_success_rate"] == pytest.approx(0.88, abs=1e-6)
    assert report["max_power_w"] == pytest.approx(2680.0, abs=1e-6)
    assert len(report["ci95_iqm"]) == 2


def test_cli_aggregate_fails_when_iqm_below_threshold(tmp_path: Path):
    s1 = tmp_path / "g1.json"
    s2 = tmp_path / "g2.json"
    s1.write_text(json.dumps({"seed": 1, "success_rate": 0.50, "max_power_w": 2200.0}))
    s2.write_text(json.dumps({"seed": 2, "success_rate": 0.60, "max_power_w": 2300.0}))
    out = tmp_path / "agg_fail.json"
    rc = cloud_gate.main(
        ["--aggregate", str(s1), str(s2), "--min-iqm", "0.80", "--out", str(out)]
    )
    assert rc == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["passed"] is False
