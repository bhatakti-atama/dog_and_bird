"""Unit tests for Plan 7b Task 1 Stage 5 split evaluation harness."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

TRAINING_DIR = Path(__file__).resolve().parents[1]
SCRIPT_PATH = TRAINING_DIR / "scripts" / "eval_stage5_split.py"


def test_eval_harness_refuses_oracle_mode(tmp_path):
    """eval_stage5_split.py must refuse --mode oracle mechanically before running any sim."""
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--mode",
            "oracle",
            "--num-worlds",
            "1",
            "--out-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0, f"Expected non-zero exit for --mode oracle, got 0: {res.stdout}"
    combined = (res.stdout + "\n" + res.stderr).lower()
    assert "oracle" in combined or "real" in combined, f"Expected mode rejection message, got: {combined}"


def test_ablation_masking_blanks_dog_or_bird_cells():
    """Verify fused / bird_only / dog_only masking blanks the exact near/far regions to (1.0, 1.0)."""
    sys.path.insert(0, str(TRAINING_DIR / "scripts"))
    from eval_stage5_split import apply_ablation_mask  # noqa: E402

    near_x = 3.0
    far_x = 3.45
    world_x = np.array([2.5, 2.9, 3.05, 3.20, 3.40, 3.60, 4.00], dtype=np.float64)
    hgrid = np.full_like(world_x, 0.07, dtype=np.float32)
    unc = np.full_like(world_x, 0.02, dtype=np.float32)

    # Fused keeps all cells intact.
    hf, uf = apply_ablation_mask(hgrid, unc, world_x, near_x, far_x, "fused")
    np.testing.assert_allclose(hf, hgrid)
    np.testing.assert_allclose(uf, unc)

    # Bird-only blanks Dog near-edge cells (world_x <= near_x + 0.05).
    hb, ub = apply_ablation_mask(hgrid, unc, world_x, near_x, far_x, "bird_only")
    near_mask = world_x <= (near_x + 0.05)
    assert np.all(hb[near_mask] == 1.0)
    assert np.all(ub[near_mask] == 1.0)
    np.testing.assert_allclose(hb[~near_mask], hgrid[~near_mask])
    np.testing.assert_allclose(ub[~near_mask], unc[~near_mask])

    # Dog-only blanks Bird far-side/landing cells (world_x >= far_x - 0.05).
    hd, ud = apply_ablation_mask(hgrid, unc, world_x, near_x, far_x, "dog_only")
    far_mask = world_x >= (far_x - 0.05)
    assert np.all(hd[far_mask] == 1.0)
    assert np.all(ud[far_mask] == 1.0)
    np.testing.assert_allclose(hd[~far_mask], hgrid[~far_mask])
    np.testing.assert_allclose(ud[~far_mask], unc[~far_mask])


def test_world_sampling_bounds_within_jumpable_envelope():
    """Primary split evaluation worlds stay inside rough_v4's measured jumpable envelope (no +0.14 m hurdle wall)."""
    sys.path.insert(0, str(TRAINING_DIR / "scripts"))
    from eval_stage5_split import sample_eval_worlds  # noqa: E402

    worlds = sample_eval_worlds(num_worlds=100, seed=42)
    assert len(worlds) == 100
    for w in worlds:
        assert 0.30 <= w.gap_width <= 0.50, w
        assert 0.15 <= w.drop <= 0.25, w
        assert 0.00 <= w.roughness <= 0.02, w
        assert -20.0 <= w.approach_yaw_deg <= 20.0, w
        assert -0.04 <= w.x_near_jitter <= 0.04, w
        assert w.occluder_lip_z_top is None, w
