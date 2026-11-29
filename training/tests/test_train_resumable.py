"""Resumable training: a crashed child resumes from the newest checkpoint until the total is reached."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_resumable import child_max_iterations, newest_checkpoint, remaining_iterations  # noqa: E402

# RSL-RL saves model_<i> after iteration i (0-based): a finished 300-iteration run ends at
# model_299, and resuming from model_<i> re-runs iteration i.


def test_remaining_iterations_from_checkpoints(tmp_path):
    seg = tmp_path / "2026-11-28_10-00-00_seg0"; seg.mkdir()
    for i in (0, 50, 100):
        (seg / f"model_{i}.pt").touch()
    assert remaining_iterations(tmp_path, 300) == 199
    assert child_max_iterations(tmp_path, 300) == 200  # range(100, 300)
    assert newest_checkpoint(tmp_path) == seg / "model_100.pt"


def test_remaining_iterations_across_segments(tmp_path):
    a = tmp_path / "2026-11-28_10-00-00_seg0"; a.mkdir(); (a / "model_50.pt").touch()
    b = tmp_path / "2026-11-28_10-05-00_seg1"; b.mkdir(); (b / "model_150.pt").touch()
    (tmp_path / "2026-11-28_10-09-00_seg2").mkdir()  # crashed before its first save
    assert remaining_iterations(tmp_path, 300) == 149
    assert newest_checkpoint(tmp_path) == b / "model_150.pt"
    assert remaining_iterations(tmp_path / "missing", 300) == 300
    assert child_max_iterations(tmp_path / "missing", 300) == 300


def test_finished_run_has_nothing_left(tmp_path):
    seg = tmp_path / "2026-11-28_10-00-00_seg1"; seg.mkdir(); (seg / "model_119.pt").touch()
    assert remaining_iterations(tmp_path, 120) == 0


@pytest.mark.gpu
def test_resume_continues_iteration_count(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_resumable.py"
    name = f"pytest_resume_{os.getpid()}"
    proc = subprocess.Popen([sys.executable, str(script), "DogBird-GO2-StandJump",
                             "--total-iterations", "120", "--num-envs", "16", "--run-name", name])
    from train_resumable import run_dir_for
    run_dir = run_dir_for("DogBird-GO2-StandJump", name)
    try:
        deadline = time.time() + 600
        while not list(run_dir.glob("*/model_50.pt")):
            assert time.time() < deadline and proc.poll() is None
            time.sleep(1)
        kids = subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True).stdout.split()
        assert kids, "no training child to kill"
        for k in kids:
            os.kill(int(k), signal.SIGKILL)
        assert proc.wait(timeout=900) == 0
        assert newest_checkpoint(run_dir) is not None
        assert int(newest_checkpoint(run_dir).stem.split("_")[1]) >= 100
        crashes = (run_dir / "crashes.log").read_text().strip().splitlines()
        assert len([l for l in crashes if l.startswith("crash")]) == 1
    finally:
        if proc.poll() is None:
            proc.kill()
        import shutil
        shutil.rmtree(run_dir, ignore_errors=True)
