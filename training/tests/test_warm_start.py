"""Warm start: a stage begins from the previous stage's weights, with its own counters at zero."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _fake_checkpoint(path):
    torch.save({
        "actor_state_dict": {
            "mlp.0.weight": torch.ones(3, 2),
            "distribution.std_param": torch.tensor([0.01, 0.50]),
            "obs_normalizer._mean": torch.full((1, 2), 5.0),
            "obs_normalizer._var": torch.zeros(1, 2),
            "obs_normalizer._std": torch.zeros(1, 2),
            "obs_normalizer.count": torch.tensor(24_576_000, dtype=torch.long),
        },
        "critic_state_dict": {
            "mlp.0.weight": torch.full((3, 2), 2.0),
            "obs_normalizer._mean": torch.full((1, 2), 3.0),
            "obs_normalizer._var": torch.zeros(1, 2),
            "obs_normalizer._std": torch.zeros(1, 2),
            "obs_normalizer.count": torch.tensor(24_576_000, dtype=torch.long),
        },
        "optimizer_state_dict": {
            "state": {0: {"exp_avg": torch.ones(3, 2), "exp_avg_sq": torch.zeros(3, 2)}},
            "param_groups": [{"lr": 0.008}],
        },
        "iter": 999,
        "infos": {"env_state": {"common_step_counter": 24000}},
    }, path)


def test_init_checkpoint_keeps_weights_and_zeroes_counters(tmp_path):
    from dogbird_training.warm_start import make_init_checkpoint
    src = tmp_path / "model_999.pt"; _fake_checkpoint(src)
    dst = make_init_checkpoint(src, tmp_path / "out" / "model_0.pt")
    d = torch.load(dst, weights_only=False)
    assert d["iter"] == 0
    assert d["infos"]["env_state"]["common_step_counter"] == 0
    assert torch.equal(d["actor_state_dict"]["mlp.0.weight"], torch.ones(3, 2))
    assert d["actor_state_dict"]["distribution.std_param"].tolist() == pytest.approx([0.35, 0.50])
    assert torch.equal(d["critic_state_dict"]["mlp.0.weight"], torch.full((3, 2), 2.0))
    assert d["infos"]["init_checkpoint"] == str(src)
    # Normalizer stats and Adam state must reset so unseen stage inputs don't blow up.
    for key in ("actor_state_dict", "critic_state_dict"):
        sd = d[key]
        assert torch.equal(sd["obs_normalizer._mean"], torch.zeros(1, 2))
        assert torch.equal(sd["obs_normalizer._var"], torch.ones(1, 2))
        assert torch.equal(sd["obs_normalizer._std"], torch.ones(1, 2))
        assert int(sd["obs_normalizer.count"]) == 0
    assert d["optimizer_state_dict"]["state"] == {}
    assert d["optimizer_state_dict"]["param_groups"][0]["lr"] == pytest.approx(1e-3)


def test_wrapper_seeds_a_new_run_from_the_init_checkpoint(tmp_path):
    from train_resumable import child_max_iterations, newest_checkpoint, prepare_init
    src = tmp_path / "model_999.pt"; _fake_checkpoint(src)
    run_dir = tmp_path / "run"
    prepare_init(run_dir, src)
    assert newest_checkpoint(run_dir).name == "model_0.pt"
    assert child_max_iterations(run_dir, 500) == 500
    prepare_init(run_dir, src)  # idempotent: a resumed run is not re-seeded
    assert len(list(run_dir.glob("*/model_*.pt"))) == 1
