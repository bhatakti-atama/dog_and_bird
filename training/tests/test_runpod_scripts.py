"""Unit tests for the RunPod cloud training scripts (scripts/runpod_*)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
EXAMPLE_QUEUE = REPO_ROOT / "config" / "runpod_jobs.example.yaml"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


launch = _load_module("runpod_launch", SCRIPTS_DIR / "runpod_launch.py")
queue = _load_module("runpod_queue", SCRIPTS_DIR / "runpod_queue.py")


def test_worker_bash_syntax():
    proc = subprocess.run(
        ["bash", "-n", str(SCRIPTS_DIR / "runpod_worker.sh")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_build_pod_create_cmd_defaults_and_network_volume():
    parser = launch.build_parser()
    args = parser.parse_args(
        ["run", "--task", "DogBird-GO2-StandJump-Rough", "--iterations", "100"]
    )
    cmd = launch.build_pod_create_cmd(args, "dogbird-test")
    assert "--min-cuda-version" in cmd
    assert cmd[cmd.index("--min-cuda-version") + 1] == "12.8"
    assert "--ports" in cmd and "22/tcp" in cmd
    assert "--wait" in cmd
    assert "--volume-in-gb" in cmd
    assert "--network-volume-id" not in cmd

    args_vol = parser.parse_args(
        [
            "run",
            "--task", "DogBird-GO2-StandJump-Rough",
            "--iterations", "100",
            "--network-volume-id", "vol-abc123",
            "--template-id", "runpod-torch-v280",
        ]
    )
    cmd_vol = launch.build_pod_create_cmd(args_vol, "dogbird-vol")
    assert "--network-volume-id" in cmd_vol
    assert "--volume-in-gb" not in cmd_vol
    assert "--template-id" in cmd_vol
    assert "--image" not in cmd_vol


@pytest.mark.parametrize(
    "payload,expected",
    [
        ({"host": "1.2.3.4", "port": 22022, "user": "root"}, ("1.2.3.4", 22022, "root")),
        ({"command": "ssh root@5.6.7.8 -p 31337 -i ~/.ssh/id_ed25519"}, ("5.6.7.8", 31337, "root")),
        (
            {"runtime": {"ports": [{"privatePort": 22, "publicPort": 40022, "ip": "9.8.7.6"}]}},
            ("9.8.7.6", 40022, "root"),
        ),
        (
            {"publicIp": "10.20.30.40", "portMappings": {"22": 50022}},
            ("10.20.30.40", 50022, "root"),
        ),
        (
            {"runtimeStatus": "running", "ssh": {"ip": "149.36.0.86", "port": 10039, "ssh_command": "ssh root@149.36.0.86 -p 10039"}},
            ("149.36.0.86", 10039, "root"),
        ),
        (
            {"command": "ssh -i ~/.ssh/id_ed25519 root@203.0.113.7 -p 22222"},
            ("203.0.113.7", 22222, "root"),
        ),
    ],
)
def test_parse_ssh_info_shapes(payload, expected):
    target = launch.parse_ssh_info(payload)
    assert (target.host, target.port, target.user) == expected


def test_load_dotenv(tmp_path: Path):
    env_file = tmp_path / ".env.runpod"
    env_file.write_text('# comment\nRUNPOD_API_KEY="rpa_test_123"\nEMPTY=\n', encoding="utf-8")
    parsed = launch.load_dotenv(env_file)
    assert parsed["RUNPOD_API_KEY"] == "rpa_test_123"
    assert parsed["EMPTY"] == ""


def test_launch_dry_run_single_and_queue(capsys):
    rc1 = launch.main(
        [
            "run",
            "--task", "DogBird-GO2-StandJump-Rough",
            "--iterations", "500",
            "--num-envs", "4096",
            "--run-name", "test_dry",
            "--dry-run",
        ]
    )
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "DRY RUN" in out1
    assert "--min-cuda-version 12.8" in out1
    assert "DogBird-GO2-StandJump-Rough" in out1

    rc2 = launch.main(["run", "--queue", str(EXAMPLE_QUEUE), "--dry-run"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "runpodctl pod delete" in out2


def test_queue_load_example_and_dry_run(tmp_path: Path):
    jobs = queue.load_queue(EXAMPLE_QUEUE)
    assert len(jobs) == 2
    assert jobs[0]["run_name"] == "rough_5090_stage1"
    assert jobs[1]["from_job"] == "rough_5090_stage1"

    manifest = tmp_path / "manifest.json"
    rc = queue.run_queue(EXAMPLE_QUEUE, tmp_path / "results", manifest, dry_run=True)
    assert rc == 0
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert len(data["jobs"]) == 2
    assert all(j["status"] == "dry_run" for j in data["jobs"])


def test_queue_newest_checkpoint_and_onnx(tmp_path: Path):
    seg0 = tmp_path / "2026-12-05_00-00-00_seg0"
    seg1 = tmp_path / "2026-12-05_01-00-00_seg1"
    seg0.mkdir()
    seg1.mkdir()
    (seg0 / "model_50.pt").write_bytes(b"a")
    (seg1 / "model_150.pt").write_bytes(b"b")
    (seg1 / "policy.onnx").write_bytes(b"onnx")

    assert queue.newest_checkpoint_in(tmp_path) == seg1 / "model_150.pt"
    assert queue.newest_onnx_in(tmp_path) == seg1 / "policy.onnx"


def test_queue_done_marker_skip_and_from_job(tmp_path: Path, monkeypatch):
    # Stage 1 already completed with a .done marker and checkpoint
    run1_dir = tmp_path / "logs" / "stage1"
    seg = run1_dir / "2026-12-05_seg0"
    seg.mkdir(parents=True)
    ckpt1 = seg / "model_99.pt"
    ckpt1.write_bytes(b"ckpt1")

    run2_dir = tmp_path / "logs" / "stage2"
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "job_00_stage1.done").write_text("{}", encoding="utf-8")

    qfile = tmp_path / "q.json"
    qfile.write_text(
        json.dumps(
            {
                "jobs": [
                    {"task": "T1", "iterations": 100, "run_name": "stage1"},
                    {"task": "T2", "iterations": 50, "run_name": "stage2", "from_job": "stage1"},
                ]
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(queue, "resolve_run_dir", lambda _t, name: run1_dir if name == "stage1" else run2_dir)
    seen_cmds: list[list[str]] = []

    def fake_call(cmd, **_kwargs):
        seen_cmds.append(cmd)
        return 0

    monkeypatch.setattr(queue.subprocess, "call", fake_call)
    manifest = tmp_path / "manifest.json"
    rc = queue.run_queue(qfile, results_dir, manifest, dry_run=False)
    assert rc == 0
    assert len(seen_cmds) == 1  # stage1 skipped, stage2 executed
    assert "--init-checkpoint" in seen_cmds[0]
    assert str(ckpt1) in seen_cmds[0]
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["jobs"][0]["status"] == "skipped_done"
    assert data["jobs"][1]["status"] == "success"


def test_apply_env_defaults_reads_network_volume_and_datacenter():
    parser = launch.build_parser()
    args = parser.parse_args(
        ["run", "--task", "DogBird-GO2-StandJump-Rough", "--iterations", "100"]
    )
    env = {
        "RUNPOD_NETWORK_VOLUME_ID": "vol-xyz999",
        "RUNPOD_DATA_CENTER_ID": "EU-RO-1",
    }
    launch.apply_env_defaults(args, env)
    assert args.network_volume_id == "vol-xyz999"
    assert args.data_center_id == "EU-RO-1"
    cmd = launch.build_pod_create_cmd(args, "dogbird-env-vol")
    assert "--network-volume-id" in cmd and "vol-xyz999" in cmd
    assert "--data-center-ids" in cmd and "EU-RO-1" in cmd

    # Explicit CLI flags override env defaults
    args_cli = parser.parse_args(
        [
            "run",
            "--task", "DogBird-GO2-StandJump-Rough",
            "--iterations", "100",
            "--network-volume-id", "vol-cli",
            "--data-center-id", "US-TX-3",
        ]
    )
    launch.apply_env_defaults(args_cli, env)
    assert args_cli.network_volume_id == "vol-cli"
    assert args_cli.data_center_id == "US-TX-3"

