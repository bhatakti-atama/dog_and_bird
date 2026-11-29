"""Unit tests for Plan 2 Task 10 envelope sweep utilities."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))


def test_trial_start_within_take_off_tolerance():
    from jump_sweep import trial_start

    rng = np.random.default_rng(0)
    for _ in range(10000):
        dx, dy, yaw = trial_start(rng)
        assert 0.12 <= dx <= 0.28
        assert -0.10 <= dy <= 0.10
        assert -0.087 <= yaw <= 0.087


def test_envelope_from_rows():
    from jump_sweep import envelope_from_rows

    rows = [
        {"gap_width": 0.10, "drop": 0.15, "trials": 50, "successes": 50, "success_rate": 1.0},
        {"gap_width": 0.40, "drop": 0.15, "trials": 50, "successes": 45, "success_rate": 0.90},
        {"gap_width": 0.50, "drop": 0.15, "trials": 50, "successes": 44, "success_rate": 0.88},
        {"gap_width": 0.10, "drop": 0.40, "trials": 50, "successes": 40, "success_rate": 0.80},
    ]
    env = envelope_from_rows(rows, policy="policy.onnx")
    assert env["cells"] == [
        {"gap_width": 0.10, "drop": 0.15},
        {"gap_width": 0.40, "drop": 0.15},
    ]
    assert env["max_gap_by_drop"] == {0.15: 0.40, 0.40: 0.0}
    assert env["trials_per_cell"] == 50
