#!/usr/bin/env python3
"""Dog & Bird — Local RunPod Launcher (Full API/CLI Lifecycle).

Automates the full cloud training loop from your local machine using ``runpodctl``
(v3.1.1+), ``ssh``, and ``rsync`` — with zero extra Python packages required:

  1. Checks local prerequisites (``runpodctl``, ``RUNPOD_API_KEY``, SSH key).
  2. Provisions a GPU pod (default: ``NVIDIA GeForce RTX 5090``, CUDA >= 12.8,
     direct SSH port 22/tcp, optional RunPod Network Volume) and blocks with
     ``--wait`` until SSH answers.
  3. Syncs this repository (``training/``, ``config/``, ``scripts/``) and any
     local ``--init-checkpoint`` to ``/workspace/dog_and_bird``.
  4. Starts ``scripts/runpod_worker.sh`` detached via ``setsid`` so training
     survives SSH disconnects, with a pod-side ``--auto-stop-delay-sec`` safety
     net in case your local machine sleeps or loses internet.
  5. Streams live logs (``Ctrl+C`` detaches safely without stopping training).
  6. Downloads exported ``policy.onnx``, final checkpoints, logs, and
     ``manifest.json`` back into local ``$DOGBIRD_DATA``.
  7. Terminates (default), stops, or keeps the pod per ``--on-finish``.

Examples:
  # Check setup & prerequisites
  python3 scripts/runpod_launch.py setup

  # Inspect RTX 5090 stock & pricing
  python3 scripts/runpod_launch.py gpus --filter 5090

  # Dry-run a 4096-env training job (prints commands, creates nothing)
  python3 scripts/runpod_launch.py run \\
      --task DogBird-GO2-StandJump-Rough --iterations 4000 --num-envs 4096 \\
      --run-name rough_5090_v1 --dry-run

  # Launch a multi-job overnight burst and auto-terminate after downloading results
  python3 scripts/runpod_launch.py run --queue config/runpod_jobs.example.yaml

  # Re-attach to a detached pod later
  python3 scripts/runpod_launch.py attach <POD_ID>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GPU = "NVIDIA GeForce RTX 5090"
DEFAULT_IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
DEFAULT_MIN_CUDA = "12.8"
REMOTE_WORKSPACE = "/workspace"
REMOTE_REPO = f"{REMOTE_WORKSPACE}/dog_and_bird"
REMOTE_DATA = f"{REMOTE_WORKSPACE}/dogbird_data"
MIN_RUNPODCTL_VERSION = (3, 1, 1)


@dataclass
class SshTarget:
    host: str
    port: int
    user: str = "root"
    key_path: str | None = None

    def ssh_base(self, extra_opts: list[str] | None = None) -> list[str]:
        cmd = [
            "ssh",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=6",
            "-p", str(self.port),
        ]
        if self.key_path:
            cmd += ["-i", self.key_path]
        if extra_opts:
            cmd += extra_opts
        cmd.append(f"{self.user}@{self.host}")
        return cmd

    def rsync_ssh_cmd(self) -> str:
        parts = [
            "ssh",
            "-o", "StrictHostKeyChecking=accept-new",
            "-p", str(self.port),
        ]
        if self.key_path:
            parts += ["-i", self.key_path]
        return " ".join(shlex.quote(p) for p in parts)


# ---------------------------------------------------------------------------
# Environment & runpodctl helpers
# ---------------------------------------------------------------------------
def load_dotenv(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from .env.runpod without extra deps."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            out[k] = v
    return out


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    for candidate in (REPO_ROOT / ".env.runpod", Path.home() / ".env.runpod"):
        for k, v in load_dotenv(candidate).items():
            env.setdefault(k, v)
    return env


def apply_env_defaults(args: argparse.Namespace, env: dict[str, str]) -> None:
    """Fill optional pod placement flags from .env.runpod when not set on CLI."""
    if not getattr(args, "network_volume_id", None):
        vol_id = env.get("RUNPOD_NETWORK_VOLUME_ID", "").strip()
        if vol_id:
            args.network_volume_id = vol_id
    if not getattr(args, "data_center_id", None):
        dc_id = env.get("RUNPOD_DATA_CENTER_ID", "").strip()
        if dc_id:
            args.data_center_id = dc_id


def parse_semver(text: str) -> tuple[int, int, int] | None:
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    if not m:
        return None
    return (int(m[1]), int(m[2]), int(m[3]))


def run_runpodctl(
    args: list[str],
    env: dict[str, str],
    expect_json: bool = True,
) -> Any:
    """Invoke runpodctl and return parsed JSON (or stdout text)."""
    cmd = ["runpodctl", *args]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"Command failed ({' '.join(cmd)}): {err}")
    out = proc.stdout.strip()
    if not expect_json:
        return out
    if not out:
        return {}
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Expected JSON from `{' '.join(cmd)}`, got:\n{out[:400]}"
        ) from exc


def parse_ssh_info(info: dict[str, Any], default_key: str | None = None) -> SshTarget:
    """Extract SshTarget from `runpodctl pod get <id>` or `runpodctl ssh info <id>` JSON."""
    # Shape 0: runpodctl v3.1+ `pod get` nested {"ssh": {"ip": ..., "port": ..., "ssh_command": ...}}
    if isinstance(info.get("ssh"), dict):
        ssh_obj = info["ssh"]
        if ssh_obj.get("ip") or ssh_obj.get("host") or ssh_obj.get("ssh_command"):
            info = ssh_obj

    # Shape 1: direct fields {host/ip, port, user, key}
    host = info.get("host") or info.get("ip") or info.get("publicIp")
    port = info.get("port") or info.get("sshPort")
    user = info.get("user") or "root"
    key = info.get("key") or info.get("keyPath") or default_key

    # Shape 2: command string e.g. "ssh -i ~/.ssh/id_ed25519 root@1.2.3.4 -p 22022"
    cmd_str = info.get("command") or info.get("sshCommand") or info.get("ssh_command") or ""
    if (not host or not port) and cmd_str:
        m_user_host = re.search(r"(\w+)@([0-9a-zA-Z.\-]+)", cmd_str)
        m_port = re.search(r"-p\s+(\d+)", cmd_str)
        m_key = re.search(r"-i\s+(\S+)", cmd_str)
        if m_user_host:
            user = m_user_host[1]
            host = host or m_user_host[2]
        if m_port:
            port = port or int(m_port[1])
        if m_key:
            key = key or os.path.expanduser(m_key[1])

    # Shape 3: pod get runtime.ports [{privatePort: 22, publicPort: ..., ip: ...}]
    if not host or not port:
        ports = (info.get("runtime") or {}).get("ports") or []
        for p in ports:
            if int(p.get("privatePort", 0)) == 22 and p.get("ip") and p.get("publicPort"):
                host = host or p["ip"]
                port = port or int(p["publicPort"])
                break

    # Shape 4: REST v2 portMappings {"22": 22022} + publicIp
    if (not host or not port) and info.get("publicIp") and isinstance(info.get("portMappings"), dict):
        pm = info["portMappings"]
        if "22" in pm:
            host = host or info["publicIp"]
            port = port or int(pm["22"])

    if not host or not port:
        raise RuntimeError(
            f"Could not parse direct SSH host/port from RunPod response: {json.dumps(info)[:400]}"
        )
    return SshTarget(host=str(host), port=int(port), user=str(user), key_path=key)


def build_pod_create_cmd(args: argparse.Namespace, pod_name: str) -> list[str]:
    """Construct `runpodctl pod create ...` following RunPod official skill rules."""
    cmd = [
        "pod", "create",
        "--name", pod_name,
        "--gpu-id", args.gpu_id,
        "--gpu-count", str(args.gpu_count),
        "--min-cuda-version", args.min_cuda_version,
        "--ports", "22/tcp",
        "--container-disk-in-gb", str(args.container_disk_gb),
        "--wait",
    ]
    if args.template_id:
        cmd += ["--template-id", args.template_id]
    else:
        cmd += ["--image", args.image]

    if args.cloud_type and args.cloud_type != "SECURE":
        cmd += ["--cloud-type", args.cloud_type]
    if args.data_center_id:
        cmd += ["--data-center-ids", args.data_center_id]

    if args.network_volume_id:
        cmd += [
            "--network-volume-id", args.network_volume_id,
            "--volume-mount-path", REMOTE_WORKSPACE,
        ]
    else:
        cmd += [
            "--volume-in-gb", str(args.volume_gb),
            "--volume-mount-path", REMOTE_WORKSPACE,
        ]
    return cmd


def build_worker_remote_cmd(
    args: argparse.Namespace,
    batch_id: str,
    remote_queue_path: str | None,
    remote_init_ckpt: str | None,
) -> str:
    """Build the remote bash invocation for scripts/runpod_worker.sh."""
    parts = [
        "bash", f"{REMOTE_REPO}/scripts/runpod_worker.sh",
        "--repo-dir", REMOTE_REPO,
        "--data-dir", REMOTE_DATA,
        "--batch-id", batch_id,
    ]
    if remote_queue_path:
        parts += ["--queue", remote_queue_path]
    else:
        parts += [
            "--task", args.task,
            "--iterations", str(args.iterations),
            "--num-envs", str(args.num_envs),
            "--run-name", args.run_name or f"runpod_{batch_id}",
            "--seed", str(args.seed),
            "--max-crashes", str(args.max_crashes),
        ]
        if remote_init_ckpt:
            parts += ["--init-checkpoint", remote_init_ckpt]
            if args.keep_normalizer:
                parts.append("--keep-normalizer")
            parts += ["--min-std", str(args.min_std), "--init-lr", str(args.init_lr)]
        if args.post_cmd:
            parts += ["--post-cmd", args.post_cmd]

    if args.skip_env_test:
        parts.append("--skip-env-test")
    if args.pod_auto_stop_delay >= 0:
        parts += ["--auto-stop-delay-sec", str(args.pod_auto_stop_delay)]
    return " ".join(shlex.quote(p) for p in parts)


def default_ssh_key() -> str | None:
    for name in ("id_ed25519", "id_rsa"):
        p = Path.home() / ".ssh" / name
        if p.is_file():
            return str(p)
    return None


def dogbird_data_dir(env: dict[str, str]) -> Path:
    return Path(env.get("DOGBIRD_DATA") or (Path.home() / "dogbird_data")).expanduser()


# ---------------------------------------------------------------------------
# Subcommand: setup
# ---------------------------------------------------------------------------
def cmd_setup(_args: argparse.Namespace) -> int:
    env = build_env()
    ok = True
    print("=== Dog & Bird RunPod Local Setup Check ===")

    # 1. Basic CLI tools
    for tool in ("ssh", "rsync", "curl"):
        path = shutil.which(tool)
        status = f"OK ({path})" if path else "MISSING"
        print(f"  {tool:10s}: {status}")
        if not path:
            ok = False

    # 2. runpodctl
    rp = shutil.which("runpodctl")
    if not rp:
        ok = False
        print("  runpodctl : MISSING")
        print("              Install (Linux/macOS): curl -sSL https://raw.githubusercontent.com/runpod/runpodctl/main/install.sh | sudo bash")
        print("              Or Homebrew:           brew install runpod/runpodctl/runpodctl")
    else:
        ver_raw = run_runpodctl(["version"], env, expect_json=False)
        ver = parse_semver(ver_raw)
        if ver and ver >= MIN_RUNPODCTL_VERSION:
            print(f"  runpodctl : OK ({ver_raw.splitlines()[0]})")
        else:
            ok = False
            print(f"  runpodctl : TOO OLD ({ver_raw.splitlines()[0]} < 3.1.1) — run `runpodctl update`")

    # 3. API key
    has_key = bool(env.get("RUNPOD_API_KEY"))
    if has_key:
        print("  API key   : OK (RUNPOD_API_KEY loaded)")
    else:
        ok = False
        print("  API key   : MISSING — create one at https://console.runpod.io/user/settings")
        print(f"              Save to {REPO_ROOT / '.env.runpod'} (git-ignored): RUNPOD_API_KEY=rpa_...")

    # 4. SSH key
    key = default_ssh_key()
    if key:
        print(f"  SSH key   : OK ({key})")
    else:
        ok = False
        print("  SSH key   : MISSING — generate & register one:")
        print("              ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ''")
        print("              runpodctl ssh add-key --key-file ~/.ssh/id_ed25519.pub")

    # 5. Remote RunPod SSH keys check (only if runpodctl + API key present)
    if rp and has_key:
        try:
            keys = run_runpodctl(["ssh", "list-keys"], env, expect_json=True)
            count = len(keys) if isinstance(keys, list) else len(keys.get("keys", []))
            if count > 0:
                print(f"  RunPod SSH: OK ({count} public key(s) registered on account)")
            else:
                ok = False
                print("  RunPod SSH: NONE registered — run: runpodctl ssh add-key --key-file ~/.ssh/id_ed25519.pub")
        except Exception as exc:
            ok = False
            print(f"  RunPod SSH: CHECK FAILED ({exc})")

    print()
    if ok:
        print("All RunPod prerequisites look ready! Try a dry-run:")
        print("  python3 scripts/runpod_launch.py run --task DogBird-GO2-StandJump-Rough --iterations 100 --num-envs 4096 --dry-run")
        return 0
    print("Fix the items above, then re-run `python3 scripts/runpod_launch.py setup`.")
    return 1


# ---------------------------------------------------------------------------
# Subcommand: gpus
# ---------------------------------------------------------------------------
def cmd_gpus(args: argparse.Namespace) -> int:
    env = build_env()
    rp_args = ["gpu", "list"]
    if args.include_unavailable:
        rp_args.append("--include-unavailable")
    data = run_runpodctl(rp_args, env, expect_json=True)
    gpus = data if isinstance(data, list) else data.get("gpus") or data.get("data") or []
    needle = (args.filter or "").lower()
    print(f"{'GPU ID':34s} {'VRAM':>6s} {'Secure':>8s} {'Comm':>8s} {'Stock':>8s}  Data Centers")
    print("-" * 92)
    matched = 0
    for g in gpus:
        gid = str(g.get("gpuId") or g.get("id") or g.get("displayName") or "")
        disp = str(g.get("displayName") or "")
        if needle and needle not in gid.lower() and needle not in disp.lower():
            continue
        vram = f"{g.get('memoryInGb', '?')}GB"
        sec = g.get("securePricePerHr", g.get("securePrice"))
        com = g.get("communityPricePerHr", g.get("communityPrice"))
        sec_s = f"${sec:.2f}" if isinstance(sec, (int, float)) else "-"
        com_s = f"${com:.2f}" if isinstance(com, (int, float)) else "-"
        stock = str(g.get("stockStatus") or ("Yes" if g.get("available") else "None"))
        dcs = [
            f"{d.get('dataCenterId')}({d.get('stockStatus', '?')})"
            for d in (g.get("dataCenterAvailability") or [])
            if d.get("dataCenterId")
        ]
        dc_s = ", ".join(dcs[:4]) + (" ..." if len(dcs) > 4 else "")
        print(f"{gid:34s} {vram:>6s} {sec_s:>8s} {com_s:>8s} {stock:>8s}  {dc_s}")
        matched += 1
    if matched == 0:
        print(f"(No GPUs matched filter '{args.filter}' — try --include-unavailable or --filter '')")
    return 0


# ---------------------------------------------------------------------------
# Sync, launch, stream, download helpers
# ---------------------------------------------------------------------------
def sync_repo_to_pod(target: SshTarget, dry_run: bool = False) -> None:
    """Rsync training/, config/, and scripts/ to the pod (fast, excludes heavy/local dirs)."""
    excludes = [
        ".venv/",
        "**/__pycache__/",
        "**/.pytest_cache/",
        "training/third_party/parkour_mjlab/",
        "training/third_party/unitree_rl_mjlab/logs",
        "training/experiments/",
        "ros2_ws/",
        "docs/media/",
        "showcase_reels/",
        ".agents/",
        ".env",
        ".env.*",
        "*.pt",
        "*.pth",
        "*.mp4",
        "*.bag",
        "*.db3",
        "*.mcap",
        "MUJOCO_LOG.TXT",
    ]
    mkdir_cmd = target.ssh_base() + [f"mkdir -p {shlex.quote(REMOTE_REPO)} {shlex.quote(REMOTE_DATA)}"]
    rsync_cmd = ["rsync", "-az", "--no-o", "--no-g", "--delete", "-e", target.rsync_ssh_cmd()]
    for ex in excludes:
        rsync_cmd += ["--exclude", ex]
    rsync_cmd += [
        f"{REPO_ROOT}/training",
        f"{REPO_ROOT}/config",
        f"{REPO_ROOT}/scripts",
        f"{target.user}@{target.host}:{REMOTE_REPO}/",
    ]
    if dry_run:
        print("[dry-run] SSH mkdir:", " ".join(mkdir_cmd))
        print("[dry-run] RSYNC push:", " ".join(rsync_cmd))
        return
    subprocess.run(mkdir_cmd, check=True)
    subprocess.run(rsync_cmd, check=True)


def upload_file_to_pod(target: SshTarget, local_path: Path, remote_path: str, dry_run: bool = False) -> None:
    remote_dir = str(Path(remote_path).parent)
    mkdir_cmd = target.ssh_base() + [f"mkdir -p {shlex.quote(remote_dir)}"]
    rsync_cmd = [
        "rsync", "-az", "--no-o", "--no-g", "-e", target.rsync_ssh_cmd(),
        str(local_path),
        f"{target.user}@{target.host}:{remote_path}",
    ]
    if dry_run:
        print(f"[dry-run] Upload {local_path} -> {remote_path}")
        return
    subprocess.run(mkdir_cmd, check=True)
    subprocess.run(rsync_cmd, check=True)


def pull_results_from_pod(
    target: SshTarget,
    batch_id: str | None,
    local_data: Path,
    include_checkpoints: bool = True,
) -> Path:
    """Download runpod_results and rsl_rl logs (ONNX + checkpoints) into local $DOGBIRD_DATA."""
    local_results = local_data / "runpod_results"
    local_logs = local_data / "logs" / "rsl_rl"
    local_results.mkdir(parents=True, exist_ok=True)
    local_logs.mkdir(parents=True, exist_ok=True)

    # 1. Pull runpod_results (manifests, STATUS, .done markers, worker logs)
    src_results = f"{REMOTE_DATA}/runpod_results/"
    if batch_id:
        src_results = f"{REMOTE_DATA}/runpod_results/{batch_id}/"
        local_results = local_results / batch_id
        local_results.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "rsync", "-az", "--no-o", "--no-g", "-e", target.rsync_ssh_cmd(),
            f"{target.user}@{target.host}:{src_results}",
            f"{local_results}/",
        ],
        check=True,
    )

    # 2. Pull exported policy.onnx + logs (and optionally *.pt checkpoints)
    rsync_logs = ["rsync", "-az", "--no-o", "--no-g", "--progress", "-e", target.rsync_ssh_cmd()]
    if not include_checkpoints:
        rsync_logs += ["--exclude", "*.pt"]
    rsync_logs += [
        f"{target.user}@{target.host}:{REMOTE_DATA}/logs/rsl_rl/",
        f"{local_logs}/",
    ]
    subprocess.run(rsync_logs, check=True)
    return local_results


def get_ssh_target(
    pod_id: str,
    env: dict[str, str],
    key_override: str | None = None,
    wait_timeout_sec: int = 600,
    poll_interval_sec: int = 5,
) -> SshTarget:
    """Poll RunPod until direct SSH host/port is populated and sshd accepts connections."""
    key = key_override or default_ssh_key()
    deadline = time.monotonic() + wait_timeout_sec
    last_err = ""
    attempt = 0
    while True:
        attempt += 1
        target: SshTarget | None = None
        for rp_cmd in (["pod", "get", pod_id], ["ssh", "info", pod_id]):
            try:
                info = run_runpodctl(rp_cmd, env, expect_json=True)
                target = parse_ssh_info(info, default_key=key)
                break
            except Exception as exc:
                last_err = str(exc)

        if target is not None:
            # Confirm sshd is actually accepting our key
            probe = subprocess.run(
                target.ssh_base(["-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]) + ["true"],
                capture_output=True,
                text=True,
            )
            if probe.returncode == 0:
                return target
            last_err = probe.stderr.strip() or f"ssh exited {probe.returncode}"

        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Timed out waiting {wait_timeout_sec}s for SSH on pod {pod_id}. Last error: {last_err}"
            )
        if attempt == 1 or attempt % 6 == 0:
            print(f"[runpod-launch] Waiting for pod {pod_id} SSH ({last_err[:120]})...", flush=True)
        time.sleep(poll_interval_sec)


def wait_and_stream(target: SshTarget, pod_id: str, batch_id: str) -> str:
    """Stream worker log until STATUS is no longer RUNNING. Ctrl+C detaches safely."""
    remote_log = f"{REMOTE_DATA}/runpod_results/{batch_id}/worker.log"
    remote_status = f"{REMOTE_DATA}/runpod_results/{batch_id}/STATUS"
    # Use `;` before `tail ... &` so $! is the actual tail PID (not an `&&` subshell),
    # and break locally as soon as __FINAL_STATUS__ arrives so download starts immediately.
    remote_watch = (
        f"touch {shlex.quote(remote_log)}; "
        f"tail -n +1 -F {shlex.quote(remote_log)} & TAIL_PID=$!; "
        f"while true; do "
        f"  st=$(cat {shlex.quote(remote_status)} 2>/dev/null || echo RUNNING); "
        f"  if [ \"$st\" != \"RUNNING\" ]; then "
        f"    sleep 1; kill $TAIL_PID 2>/dev/null || true; "
        f"    echo \"__FINAL_STATUS__:$st\"; exit 0; "
        f"  fi; "
        f"  sleep 3; "
        f"done"
    )
    final_status = "UNKNOWN"
    try:
        proc = subprocess.Popen(
            target.ssh_base() + [remote_watch],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith("__FINAL_STATUS__:"):
                final_status = line.split(":", 1)[1].strip()
                proc.terminate()
                break
            else:
                sys.stdout.write(line)
                sys.stdout.flush()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    except KeyboardInterrupt:
        print(f"\n[runpod-launch] Detached from live stream (training continues on pod {pod_id}).")
        print(f"[runpod-launch] Re-attach anytime with: python3 scripts/runpod_launch.py attach {pod_id} --batch-id {batch_id}")
        return "DETACHED"
    return final_status


def apply_on_finish(pod_id: str, policy: str, env: dict[str, str], dry_run: bool = False) -> None:
    if policy == "keep":
        print(f"[runpod-launch] Leaving pod {pod_id} running (--on-finish keep). Remember to stop/terminate it!")
        return
    action = "delete" if policy == "terminate" else "stop"
    if dry_run:
        print(f"[dry-run] runpodctl pod {action} {pod_id}")
        return
    print(f"[runpod-launch] Executing --on-finish {policy}: `runpodctl pod {action} {pod_id}`...")
    run_runpodctl(["pod", action, pod_id], env, expect_json=False)
    print(f"[runpod-launch] Pod {pod_id} {policy}d.")


# ---------------------------------------------------------------------------
# Subcommand: run
# ---------------------------------------------------------------------------
def cmd_run(args: argparse.Namespace) -> int:
    if not args.queue and not args.task:
        raise SystemExit("Error: specify either --task <TASK_ID> or --queue <PATH>.")
    if args.task and not args.iterations:
        raise SystemExit("Error: --iterations is required when using --task.")
    if args.queue and not Path(args.queue).is_file():
        raise SystemExit(f"Error: queue file not found: {args.queue}")
    if args.init_checkpoint and not Path(args.init_checkpoint).is_file():
        raise SystemExit(f"Error: --init-checkpoint not found: {args.init_checkpoint}")

    env = build_env()
    apply_env_defaults(args, env)
    batch_id = args.batch_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    pod_name = args.pod_name or f"dogbird-{batch_id}"

    create_cmd = build_pod_create_cmd(args, pod_name)
    remote_queue_path = f"{REMOTE_DATA}/runpod_results/{batch_id}/queue{Path(args.queue).suffix}" if args.queue else None
    remote_init_ckpt = (
        f"{REMOTE_DATA}/runpod_results/{batch_id}/{Path(args.init_checkpoint).name}"
        if args.init_checkpoint
        else None
    )
    worker_cmd = build_worker_remote_cmd(args, batch_id, remote_queue_path, remote_init_ckpt)

    if args.dry_run:
        print("=== DRY RUN (no pod created, no charges) ===")
        if args.pod_id:
            print(f"[dry-run] Reuse existing pod: {args.pod_id}")
        else:
            print("[dry-run] Create pod:")
            print("  runpodctl", " ".join(shlex.quote(c) for c in create_cmd))
        dummy = SshTarget(host="<POD_IP>", port=22000, key_path=args.ssh_key or default_ssh_key())
        sync_repo_to_pod(dummy, dry_run=True)
        if args.queue and remote_queue_path:
            upload_file_to_pod(dummy, Path(args.queue), remote_queue_path, dry_run=True)
        if args.init_checkpoint and remote_init_ckpt:
            upload_file_to_pod(dummy, Path(args.init_checkpoint), remote_init_ckpt, dry_run=True)
        print("[dry-run] Detached worker launch:")
        print(f"  {worker_cmd}")
        print(f"[dry-run] Download results -> {dogbird_data_dir(env)}")
        apply_on_finish(args.pod_id or "<POD_ID>", args.on_finish, env, dry_run=True)
        return 0

    if not shutil.which("runpodctl"):
        raise SystemExit("runpodctl not found. Run `python3 scripts/runpod_launch.py setup` first.")

    if args.pod_id:
        pod_id = args.pod_id
        print(f"[runpod-launch] Reusing existing pod {pod_id}...")
    else:
        print(f"[runpod-launch] Provisioning pod '{pod_name}' ({args.gpu_id}, CUDA >= {args.min_cuda_version})...")
        created = run_runpodctl(create_cmd, env, expect_json=True)
        pod_id = created.get("id") or created.get("podId")
        if not pod_id:
            raise RuntimeError(f"Pod creation did not return an id: {json.dumps(created)[:400]}")
        print(f"[runpod-launch] Pod {pod_id} created; waiting for SSH readiness...")

    target = get_ssh_target(
        pod_id,
        env,
        key_override=args.ssh_key,
        wait_timeout_sec=args.ssh_wait_timeout,
    )
    print(f"[runpod-launch] SSH target: {target.user}@{target.host}:{target.port}")

    print("[runpod-launch] Syncing repository (training/, config/, scripts/)...")
    sync_repo_to_pod(target)
    if args.queue and remote_queue_path:
        print(f"[runpod-launch] Uploading queue manifest: {args.queue}")
        upload_file_to_pod(target, Path(args.queue), remote_queue_path)
    if args.init_checkpoint and remote_init_ckpt:
        print(f"[runpod-launch] Uploading init checkpoint: {args.init_checkpoint}")
        upload_file_to_pod(target, Path(args.init_checkpoint), remote_init_ckpt)

    remote_log_dir = f"{REMOTE_DATA}/runpod_results/{batch_id}"
    remote_log = f"{remote_log_dir}/worker.log"
    # Note: use `;` before the backgrounded `setsid ... &` so bash does NOT wrap the
    # entire `&&` chain in a subshell that holds SSH stdout/stderr open!
    launch_cmd = (
        f"set -e; "
        f"mkdir -p {shlex.quote(remote_log_dir)}; "
        f"chmod +x {shlex.quote(REMOTE_REPO)}/scripts/runpod_worker.sh; "
        f"nohup setsid bash -lc {shlex.quote(worker_cmd)} > {shlex.quote(remote_log)} 2>&1 < /dev/null & "
        f"echo STARTED_PID=$!"
    )
    print(f"[runpod-launch] Starting detached training worker (batch={batch_id})...", flush=True)
    subprocess.run(target.ssh_base() + [launch_cmd], check=True)

    if args.detach:
        print(f"[runpod-launch] Launched in detached mode on pod {pod_id}.")
        print(f"[runpod-launch] Re-attach: python3 scripts/runpod_launch.py attach {pod_id} --batch-id {batch_id}")
        return 0

    print(f"[runpod-launch] Streaming live logs from {remote_log} (Ctrl+C detaches safely)...", flush=True)
    status = wait_and_stream(target, pod_id, batch_id)
    if status in ("DETACHED", "UNKNOWN"):
        if status == "UNKNOWN":
            print(
                f"\n[runpod-launch] SSH stream ended unexpectedly without a final status "
                f"(training may still be running on pod {pod_id})."
            )
            print(
                f"[runpod-launch] Not stopping pod. Re-attach with: "
                f"python3 scripts/runpod_launch.py attach {pod_id} --batch-id {batch_id}"
            )
        return 0

    print(f"[runpod-launch] Remote batch finished with status: {status}")
    local_data = dogbird_data_dir(env)
    print(f"[runpod-launch] Downloading results to {local_data}...")
    results_dir = pull_results_from_pod(
        target,
        batch_id,
        local_data,
        include_checkpoints=not args.onnx_only,
    )
    print(f"[runpod-launch] Downloaded batch metadata to: {results_dir}")

    if status == "SUCCESS":
        apply_on_finish(pod_id, args.on_finish, env)
        return 0
    else:
        # On explicit failure, stop pod instead of terminating so logs remain inspectable
        fail_policy = "stop" if args.on_finish == "terminate" else args.on_finish
        print(f"[runpod-launch] Training failed ({status}); applying '{fail_policy}' so you can inspect logs.")
        apply_on_finish(pod_id, fail_policy, env)
        return 1


# ---------------------------------------------------------------------------
# Subcommands: attach, pull, stop, terminate, status
# ---------------------------------------------------------------------------
def cmd_attach(args: argparse.Namespace) -> int:
    env = build_env()
    target = get_ssh_target(args.pod_id, env, key_override=args.ssh_key)
    batch_id = args.batch_id
    if not batch_id:
        # Auto-discover newest batch_id on the pod
        proc = subprocess.run(
            target.ssh_base() + [f"ls -1t {shlex.quote(REMOTE_DATA)}/runpod_results | head -n 1"],
            capture_output=True, text=True, check=True,
        )
        batch_id = proc.stdout.strip()
        if not batch_id:
            raise SystemExit("No batch found under /workspace/dogbird_data/runpod_results on pod.")
    print(f"[runpod-launch] Attaching to pod {args.pod_id}, batch {batch_id}...")
    status = wait_and_stream(target, args.pod_id, batch_id)
    if status in ("DETACHED", "UNKNOWN"):
        if status == "UNKNOWN":
            print(
                f"\n[runpod-launch] SSH stream ended unexpectedly; pod {args.pod_id} left untouched. "
                f"Retry `attach {args.pod_id} --batch-id {batch_id}`."
            )
        return 0
    local_data = dogbird_data_dir(env)
    results_dir = pull_results_from_pod(
        target, batch_id, local_data, include_checkpoints=not args.onnx_only
    )
    print(f"[runpod-launch] Downloaded results to {results_dir} (status={status})")
    if status == "SUCCESS":
        apply_on_finish(args.pod_id, args.on_finish, env)
        return 0
    fail_policy = "stop" if args.on_finish == "terminate" else args.on_finish
    print(f"[runpod-launch] Remote batch failed ({status}); applying '{fail_policy}'.")
    apply_on_finish(args.pod_id, fail_policy, env)
    return 1


def cmd_pull(args: argparse.Namespace) -> int:
    env = build_env()
    target = get_ssh_target(args.pod_id, env, key_override=args.ssh_key)
    local_data = dogbird_data_dir(env)
    results_dir = pull_results_from_pod(
        target, args.batch_id, local_data, include_checkpoints=not args.onnx_only
    )
    print(f"[runpod-launch] Synced results to {results_dir} and {local_data / 'logs' / 'rsl_rl'}")
    return 0


def cmd_pod_action(args: argparse.Namespace, action: str) -> int:
    env = build_env()
    out = run_runpodctl(["pod", action, args.pod_id], env, expect_json=False)
    print(out or f"Pod {args.pod_id}: {action} requested.")
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    env = build_env()
    pods = run_runpodctl(["pod", "list", "--all"], env, expect_json=True)
    items = pods if isinstance(pods, list) else pods.get("pods") or []
    if not items:
        print("No pods found on your RunPod account.")
        return 0
    print(f"{'POD ID':18s} {'NAME':24s} {'STATUS':12s} {'GPU':26s}")
    print("-" * 84)
    for p in items:
        pid = str(p.get("id", ""))
        name = str(p.get("name", ""))[:24]
        status = str(p.get("runtimeStatus") or p.get("desiredStatus") or "?")
        gpu = str(p.get("gpuTypeId") or (p.get("machine") or {}).get("gpuDisplayName") or "?")
        print(f"{pid:18s} {name:24s} {status:12s} {gpu:26s}")
    return 0


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Automated RunPod launcher for Dog & Bird Go2 RL training."
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp_setup = sub.add_parser("setup", help="Verify local runpodctl, API key, and SSH setup")
    sp_setup.set_defaults(func=cmd_setup)

    sp_gpus = sub.add_parser("gpus", help="List available RunPod GPUs and pricing")
    sp_gpus.add_argument("--filter", default="5090", help="Substring filter (use '' for all)")
    sp_gpus.add_argument("--include-unavailable", action="store_true", help="Include out-of-stock GPUs")
    sp_gpus.set_defaults(func=cmd_gpus)

    sp_status = sub.add_parser("status", help="List all pods on your RunPod account")
    sp_status.set_defaults(func=cmd_status)

    sp_run = sub.add_parser("run", help="Provision pod, sync repo, train, download results, clean up")
    # Job arguments
    sp_run.add_argument("--task", help="mjlab task ID (single-job mode)")
    sp_run.add_argument("--iterations", type=int, help="Total iterations (single-job mode)")
    sp_run.add_argument("--num-envs", type=int, default=4096, help="Warp env count (default: 4096)")
    sp_run.add_argument("--run-name", default=None, help="Run name under rsl_rl/<exp>/")
    sp_run.add_argument("--seed", type=int, default=42)
    sp_run.add_argument("--init-checkpoint", default=None, help="Local .pt checkpoint to upload & warm-start from")
    sp_run.add_argument("--keep-normalizer", action="store_true")
    sp_run.add_argument("--min-std", type=float, default=0.35)
    sp_run.add_argument("--init-lr", type=float, default=1.0e-3)
    sp_run.add_argument("--max-crashes", type=int, default=2)
    sp_run.add_argument("--post-cmd", default=None, help="Optional command inside training/ after job finishes")
    sp_run.add_argument("--queue", default=None, help="YAML/JSON multi-job queue manifest")
    # Pod provisioning arguments
    sp_run.add_argument("--pod-id", default=None, help="Reuse an already-running pod ID instead of creating a new one")
    sp_run.add_argument("--pod-name", default=None)
    sp_run.add_argument("--ssh-wait-timeout", type=int, default=600, help="Seconds to poll for SSH readiness (default: 600)")
    sp_run.add_argument("--gpu-id", default=DEFAULT_GPU, help=f"RunPod GPU ID (default: {DEFAULT_GPU})")
    sp_run.add_argument("--gpu-count", type=int, default=1)
    sp_run.add_argument("--min-cuda-version", default=DEFAULT_MIN_CUDA)
    sp_run.add_argument("--image", default=DEFAULT_IMAGE)
    sp_run.add_argument("--template-id", default=None, help="Optional RunPod template ID (overrides --image)")
    sp_run.add_argument("--cloud-type", choices=("SECURE", "COMMUNITY"), default="SECURE")
    sp_run.add_argument("--data-center-id", default=None)
    sp_run.add_argument("--network-volume-id", default=None, help="Optional persistent RunPod Network Volume ID")
    sp_run.add_argument("--volume-gb", type=int, default=40, help="Pod /workspace disk size when no network volume")
    sp_run.add_argument("--container-disk-gb", type=int, default=30)
    # Lifecycle & transfer arguments
    sp_run.add_argument("--batch-id", default=None)
    sp_run.add_argument("--ssh-key", default=None)
    sp_run.add_argument("--skip-env-test", action="store_true")
    sp_run.add_argument("--detach", action="store_true", help="Start training and return immediately")
    sp_run.add_argument("--onnx-only", action="store_true", help="Skip downloading *.pt checkpoints; only pull .onnx + logs")
    sp_run.add_argument(
        "--on-finish",
        choices=("terminate", "stop", "keep"),
        default="terminate",
        help="Action after verified download (default: terminate)",
    )
    sp_run.add_argument(
        "--pod-auto-stop-delay",
        type=int,
        default=180,
        help="Pod-side auto-stop fallback delay in seconds after worker exits (-1 to disable; default: 180)",
    )
    sp_run.add_argument("--dry-run", action="store_true", help="Print all commands without creating a pod")
    sp_run.set_defaults(func=cmd_run)

    sp_attach = sub.add_parser("attach", help="Re-attach to a running pod, download results, and clean up")
    sp_attach.add_argument("pod_id")
    sp_attach.add_argument("--batch-id", default=None)
    sp_attach.add_argument("--ssh-key", default=None)
    sp_attach.add_argument("--onnx-only", action="store_true")
    sp_attach.add_argument("--on-finish", choices=("terminate", "stop", "keep"), default="terminate")
    sp_attach.set_defaults(func=cmd_attach)

    sp_pull = sub.add_parser("pull", help="Download policy.onnx, checkpoints, and logs from a pod")
    sp_pull.add_argument("pod_id")
    sp_pull.add_argument("--batch-id", default=None)
    sp_pull.add_argument("--ssh-key", default=None)
    sp_pull.add_argument("--onnx-only", action="store_true")
    sp_pull.set_defaults(func=cmd_pull)

    sp_stop = sub.add_parser("stop", help="Stop a running pod (stops GPU billing, keeps disk)")
    sp_stop.add_argument("pod_id")
    sp_stop.set_defaults(func=lambda a: cmd_pod_action(a, "stop"))

    sp_term = sub.add_parser("terminate", help="Terminate (delete) a pod ($0 ongoing billing)")
    sp_term.add_argument("pod_id")
    sp_term.set_defaults(func=lambda a: cmd_pod_action(a, "delete"))

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
