"""Unit tests for Plan 11 Task 4: Offline Blender Cycles/EEVEE replay pipeline (runs with or without bpy)."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "training" / "scripts"))

from dogbird_training.terrains import write_hfield_bin  # noqa: E402
import blender_replay as br  # noqa: E402


def test_trace_frame_parsing_and_transforms(tmp_path: Path):
    """Verify binary render_trace.bin parsing, wxyz quaternion normalization, and camera keyframing."""
    nq = 26
    n_frames = 15
    times = np.linspace(0.0, 0.28, n_frames, dtype=np.float64)
    qpos = np.zeros((n_frames, nq), dtype=np.float64)
    qpos[:, 0] = np.linspace(1.5, 4.5, n_frames)  # dog x
    qpos[:, 2] = 0.32  # dog z
    qpos[:, 3] = 1.0  # dog qw
    qpos[:, 19] = np.linspace(1.0, 4.2, n_frames)  # bird x
    qpos[:, 21] = 1.80  # bird z
    qpos[:, 22] = 1.0  # bird qw

    raw = np.hstack([times[:, None], qpos]).astype("<f8")
    trace_path = tmp_path / "render_trace.bin"
    raw.tofile(trace_path)

    parsed_t, parsed_q = br.load_render_trace(trace_path, nq=nq)
    assert parsed_t.shape == (n_frames,)
    assert parsed_q.shape == (n_frames, nq)
    np.testing.assert_allclose(parsed_t, times)
    np.testing.assert_allclose(parsed_q, qpos)

    # Quaternion normalization (wxyz preserved for Blender)
    q_norm = br.mujoco_quat_to_blender(np.array([2.0, 0.0, 0.0, 0.0]))
    assert q_norm == pytest.approx((1.0, 0.0, 0.0, 0.0))
    q_zero = br.mujoco_quat_to_blender(np.array([0.0, 0.0, 0.0, 0.0]))
    assert q_zero == pytest.approx((1.0, 0.0, 0.0, 0.0))

    # Tracking camera keyframes stay finite and track Dog + Bird
    eyes, targets = br.compute_tracking_camera_keyframes(qpos[:, :3], qpos[:, 19:22], mode="hero")
    assert eyes.shape == (n_frames, 3)
    assert targets.shape == (n_frames, 3)
    assert np.all(np.isfinite(eyes)) and np.all(np.isfinite(targets))
    # Camera must stay outside/above the action
    assert float(eyes[:, 2].min()) > 1.0


def test_hfield_mesh_export_exact_world_bounds(tmp_path: Path):
    """Verify .bin <hfield> -> triangulated Blender mesh matches MuJoCo world coordinates."""
    nrow, ncol = 11, 21
    grid = np.zeros((nrow, ncol), dtype=np.float32)
    grid[:, 10:] = 1.0  # right half elevated by +1.0 * z_span
    bin_path = write_hfield_bin(tmp_path / "test_hf.bin", grid)

    verts, faces = br.load_hfield_mesh_data(
        bin_path,
        size=(4.0, 2.0, 1.5, 0.2),
        pos=(4.0, 0.0, -1.0),
    )
    assert verts.shape == (nrow * ncol, 3)
    assert faces.shape == ((nrow - 1) * (ncol - 1) * 2, 3)
    assert float(verts[:, 0].min()) == pytest.approx(0.0)
    assert float(verts[:, 0].max()) == pytest.approx(8.0)
    assert float(verts[:, 1].min()) == pytest.approx(-2.0)
    assert float(verts[:, 1].max()) == pytest.approx(2.0)
    assert float(verts[:, 2].min()) == pytest.approx(-1.0)
    assert float(verts[:, 2].max()) == pytest.approx(0.5)


def test_extract_body_trajectories_on_stage9_scene(tmp_path: Path):
    """Verify FK trajectory extraction on a real Stage 9 continuous <hfield> scene."""
    scene_xml = REPO_ROOT / "ros2_ws/src/dog_bird_sim/scenes/stage9_desert_hfield.xml"
    assert scene_xml.is_file()
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    # Write 10 frames of synthetic trace at 50 Hz
    rows = []
    for k in range(10):
        t = k * 0.02
        q = d.qpos.copy()
        q[0] = 1.5 + 0.1 * k
        q[2] = 0.32
        rows.append(np.concatenate([[t], q]))
    trace_path = tmp_path / "synthetic_trace.bin"
    np.asarray(rows, dtype="<f8").tofile(trace_path)

    traj = br.extract_body_trajectories(scene_xml, trace_path, fps=30)
    assert traj["fps"] == 30
    assert len(traj["times"]) >= 5
    assert "dog/base_link" in traj["bodies"]
    assert "bird/base_link" in traj["bodies"]
    assert len(traj["hfields"]) == 1
    dog_pos = traj["bodies"]["dog/base_link"]["pos"]
    assert dog_pos[-1, 0] > dog_pos[0, 0]
