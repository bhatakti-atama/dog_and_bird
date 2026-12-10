"""Tests for Plan 10b 2D Height-Map CNN + GRU actor, ONNX ABI, latency, and < 2 cm parity."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from dogbird_training.models.parkour_cnn_gru import (
    OBS_DIM,
    GRU_HIDDEN_DIM,
    ParkourCnnGruActor,
    export_parkour_cnn_gru_onnx,
)
from dogbird_training.scene_export import export_gap_scene
from dogbird_training.sim2sim import CpuJumpRunner


def test_cnn_gru_onnx_export_abi_and_size(tmp_path: Path) -> None:
    model = ParkourCnnGruActor().eval()
    onnx_path = tmp_path / "unified_parkour_test.onnx"
    export_parkour_cnn_gru_onnx(model, onnx_path)

    assert onnx_path.is_file()
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    assert size_mb < 4.0, f"ONNX size {size_mb:.2f} MB exceeds 4 MB budget"

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    assert in_names == ["obs", "h_in"], f"Unexpected inputs: {in_names}"
    assert out_names == ["actions", "h_out"], f"Unexpected outputs: {out_names}"

    assert list(sess.get_inputs()[0].shape) == [1, OBS_DIM]
    assert list(sess.get_inputs()[1].shape) == [1, 1, GRU_HIDDEN_DIM]
    assert list(sess.get_outputs()[0].shape) == [1, 12]
    assert list(sess.get_outputs()[1].shape) == [1, 1, GRU_HIDDEN_DIM]


def test_cnn_gru_onnx_matches_pytorch_multi_step(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = ParkourCnnGruActor().eval()
    onnx_path = tmp_path / "parity.onnx"
    export_parkour_cnn_gru_onnx(model, onnx_path)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    h_pt = torch.zeros(1, 1, GRU_HIDDEN_DIM, dtype=torch.float32)
    h_ort = np.zeros((1, 1, GRU_HIDDEN_DIM), dtype=np.float32)

    max_act_err = 0.0
    max_h_err = 0.0
    for _ in range(50):
        obs_np = rng.normal(0.0, 0.5, size=(1, OBS_DIM)).astype(np.float32)
        with torch.no_grad():
            act_pt, h_pt = model.step_single(torch.from_numpy(obs_np), h_pt)
        act_ort, h_ort = sess.run(["actions", "h_out"], {"obs": obs_np, "h_in": h_ort})
        max_act_err = max(max_act_err, float(np.max(np.abs(act_pt.numpy() - act_ort))))
        max_h_err = max(max_h_err, float(np.max(np.abs(h_pt.numpy() - h_ort))))

    assert max_act_err < 1e-4, f"Action parity drift {max_act_err}"
    assert max_h_err < 1e-4, f"Hidden-state parity drift {max_h_err}"


def test_cnn_gru_raw_shadow_unc1_stability() -> None:
    torch.manual_seed(11)
    model = ParkourCnnGruActor().eval()
    obs = torch.zeros(4, OBS_DIM, dtype=torch.float32)
    obs[:, 46:321] = 1.0  # missing height cells
    obs[:, 321:596] = 1.0  # raw unc=1.0
    h = torch.zeros(1, 4, GRU_HIDDEN_DIM, dtype=torch.float32)
    with torch.no_grad():
        act, h_out = model.step_single(obs, h)
    assert torch.isfinite(act).all()
    assert torch.isfinite(h_out).all()
    assert float(act.abs().max()) < 10.0


def test_cnn_gru_cpu_latency_under_1_5ms(tmp_path: Path) -> None:
    model = ParkourCnnGruActor().eval()
    onnx_path = tmp_path / "bench.onnx"
    export_parkour_cnn_gru_onnx(model, onnx_path)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    obs = np.zeros((1, OBS_DIM), dtype=np.float32)
    h = np.zeros((1, 1, GRU_HIDDEN_DIM), dtype=np.float32)
    for _ in range(20):
        _, h = sess.run(["actions", "h_out"], {"obs": obs, "h_in": h})

    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        _, h = sess.run(["actions", "h_out"], {"obs": obs, "h_in": h})
    mean_ms = (time.perf_counter() - t0) * 1000.0 / iters
    assert mean_ms < 1.5, f"CPU ONNX latency {mean_ms:.3f} ms exceeds 1.5 ms budget"


def test_recurrent_onnx_matches_warp_within_2cm(tmp_path: Path) -> None:
    """Verify CpuJumpRunner recurrent ONNX matches PyTorch step-for-step (< 2 cm) and resets h cleanly."""
    torch.manual_seed(42)
    model = ParkourCnnGruActor().eval()
    onnx_path = tmp_path / "recurrent_sim.onnx"
    export_parkour_cnn_gru_onnx(model, onnx_path)
    scene_path = export_gap_scene(0.40, 0.25, 0.0, seed=0, path=tmp_path / "gap.xml")

    runner_ort = CpuJumpRunner(scene_path, onnx_path)
    assert runner_ort.is_recurrent

    # Run two identical resets and verify deterministic hidden-state reset (0.0 cm drift).
    runner_ort.reset(base_xy_offset=(0.20, 0.0), yaw=0.0, hold_time=0.2, target_world=(3.80, 2.0, -0.25), origin=(2.5, 2.0, 0.0))
    traj_1 = []
    for _ in range(40):
        runner_ort.step()
        traj_1.append(runner_ort.data.qpos[:3].copy())

    runner_ort.reset(base_xy_offset=(0.20, 0.0), yaw=0.0, hold_time=0.2, target_world=(3.80, 2.0, -0.25), origin=(2.5, 2.0, 0.0))
    traj_2 = []
    for _ in range(40):
        runner_ort.step()
        traj_2.append(runner_ort.data.qpos[:3].copy())

    reset_err_m = float(np.max(np.linalg.norm(np.array(traj_1) - np.array(traj_2), axis=1)))
    assert reset_err_m < 1e-6, f"Hidden-state reset was not clean: drift={reset_err_m:.6f} m"

    # Compare against direct PyTorch forward pass on the exact same observations (< 2 cm).
    h_pt = torch.zeros(1, 1, GRU_HIDDEN_DIM, dtype=torch.float32)
    runner_ort.reset(base_xy_offset=(0.20, 0.0), yaw=0.0, hold_time=0.2, target_world=(3.80, 2.0, -0.25), origin=(2.5, 2.0, 0.0))
    max_act_diff = 0.0
    for _ in range(40):
        obs = runner_ort.observation()
        with torch.no_grad():
            act_pt, h_pt = model.step_single(torch.from_numpy(obs[None, :]), h_pt)
        act_ort = runner_ort.step()
        act_pt_np = np.clip(act_pt.numpy()[0], -runner_ort.clip_actions, runner_ort.clip_actions)
        max_act_diff = max(max_act_diff, float(np.max(np.abs(act_pt_np - act_ort))))
    assert max_act_diff < 1e-4, f"Step-for-step PyTorch vs ONNX action diff {max_act_diff}"


def test_dagger_sequence_loss_and_rma_backprop() -> None:
    """Verify DAgger sequence loss, RMA auxiliary loss, and gradient flow."""
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from distill_dagger import compute_dagger_batch_loss

    torch.manual_seed(0)
    actor = ParkourCnnGruActor()
    obs_seq = torch.randn(16, 4, OBS_DIM)
    act_tgt = torch.randn(16, 4, 12)
    settle_mask = torch.ones(16, 4)
    valid_mask = torch.ones(16, 4)
    priv_tgt = torch.rand(4, 2)

    loss, info = compute_dagger_batch_loss(actor, obs_seq, act_tgt, settle_mask, valid_mask, priv_tgt)
    assert torch.isfinite(loss)
    assert info["loss"] > 0.0
    assert info["loss_rma"] >= 0.0
    loss.backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in actor.parameters() if p.grad is not None)
    assert grad_norm > 0.0

