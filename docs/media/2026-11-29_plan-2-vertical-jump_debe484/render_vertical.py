"""Render Plan 2's vertical-jump media (stage 1 of the staged jump training).

Writes to --out (default $DOGBIRD_DATA/media/plan2_vertical/):
- vertical_jump_side.mp4: one episode, deterministic policy, fixed side camera, 960x540, 50 fps;
- vertical_jump_measurement.png and .json: 1024 trials, one episode each, deterministic policy,
  play settings (no observation noise): peak base rise per trial, landing and success rates,
  and base-height traces for 6 trials;
- vertical_training_curve.png: peak rise, landing and success rates against iteration,
  parsed from the training log.

Run from training/:
    MUJOCO_GL=egl PYTHONPATH=.:third_party/unitree_rl_mjlab .venv/bin/python \
        ../docs/media/2026-11-28_plan-2-vertical-jump_ef1be4e/render_vertical.py \
        --checkpoint ~/dogbird_data/logs/rsl_rl/go2_jump_vertical/vertical_v5/<run>/model_599.pt \
        --train-log ../.agents/runs/2026-11-28-plan-2-jump-experiment/t7_vertical5.log \
        --out ../docs/media/2026-11-28_plan-2-vertical-jump_ef1be4e
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v3 as iio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import dogbird_training.tasks  # noqa: E402,F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg  # noqa: E402
from mjlab.viewer import ViewerConfig  # noqa: E402
from src.tasks.velocity.rl import VelocityOnPolicyRunner  # noqa: E402

from dogbird_training.tasks.stand_jump import VERTICAL_TASK_ID, jump_vertical_env_cfg  # noqa: E402

EPISODE_STEPS = 300  # 6 s at 50 Hz


def _policy(env, checkpoint: Path):
    rl = asdict(load_rl_cfg(VERTICAL_TASK_ID))
    wrapped = RslRlVecEnvWrapper(env, clip_actions=rl["clip_actions"])
    runner = VelocityOnPolicyRunner(wrapped, rl, device="cuda")
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda")
    return wrapped, runner.get_inference_policy(device="cuda")


def measure(checkpoint: Path, n: int, out: Path) -> dict:
    cfg = jump_vertical_env_cfg(play=True)
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg, device="cuda")
    wrapped, policy = _policy(env, checkpoint)
    term = env.command_manager.get_term("jump")
    robot = env.scene["robot"]
    obs = wrapped.get_observations()
    done_once = torch.zeros(n, dtype=torch.bool, device="cuda")
    peak = torch.zeros(n, device="cuda")
    landed = torch.zeros(n, dtype=torch.bool, device="cuda")
    success = torch.zeros(n, dtype=torch.bool, device="cuda")
    traces, go_time = [], term.hold_time[:6].cpu().numpy().copy()
    spawn_z = None
    with torch.inference_mode():
        for step in range(EPISODE_STEPS):
            obs, _, dones, _ = wrapped.step(policy(obs))
            if step == 0:
                spawn_z = term.spawn_pos_w[:6, 2].cpu().numpy().copy()
            traces.append(robot.data.root_link_pos_w[:6, 2].cpu().numpy() - spawn_z)
            fresh = ~done_once
            # The command forgets an episode on reset, so keep its last values until it ends.
            ended = dones.bool() & fresh
            live = fresh & ~ended
            peak[live], landed[live], success[live] = term.peak_height[live], term.landed[live], term.succeeded[live]
            done_once |= ended
    env.close()
    peak_np = peak.cpu().numpy()
    result = {
        "checkpoint": str(checkpoint),
        "trials": n,
        "landed_rate": float(landed.float().mean()),
        "success_rate": float(success.float().mean()),
        "peak_rise_m": {
            "mean": float(peak_np.mean()), "median": float(np.median(peak_np)),
            "p90": float(np.percentile(peak_np, 90)), "max": float(peak_np.max()),
            "mean_successful": float(peak_np[success.cpu().numpy()].mean()) if success.any() else None,
        },
    }
    (out / "vertical_jump_measurement.json").write_text(json.dumps(result, indent=2))

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.hist(peak_np * 100, bins=40, color="#4878d0")
    a.axvline(result["peak_rise_m"]["mean"] * 100, color="k", ls="--", label=f"mean {result['peak_rise_m']['mean'] * 100:.1f} cm")
    a.set(xlabel="peak base rise above the start (cm)", ylabel="trials",
          title=f"{n} trials: landed {result['landed_rate']:.0%}, success {result['success_rate']:.0%}")
    a.legend()
    t = np.arange(len(traces)) * 0.02
    tr = np.array(traces)
    for i in range(tr.shape[1]):
        b.plot(t, tr[:, i] * 100, lw=1.2)
        b.axvline(go_time[i], color="grey", lw=0.5, ls=":")
    b.set(xlabel="time (s); dotted: each trial's go signal", ylabel="base height above the start (cm)",
          title="Base height, 6 trials")
    fig.tight_layout()
    fig.savefig(out / "vertical_jump_measurement.png", dpi=110)
    return result


def video(checkpoint: Path, out: Path) -> None:
    probe = ManagerBasedRlEnv(jump_vertical_env_cfg(play=True), device="cuda")
    origin = probe.scene.env_origins[0].cpu().numpy()
    probe.close()
    cfg = jump_vertical_env_cfg(play=True)
    cfg.scene.num_envs = 1
    cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.WORLD, lookat=(float(origin[0]), float(origin[1]), 0.35),
        distance=2.4, elevation=-6.0, azimuth=90.0, width=960, height=540,
    )
    env = ManagerBasedRlEnv(cfg, device="cuda", render_mode="rgb_array")
    wrapped, policy = _policy(env, checkpoint)
    obs = wrapped.get_observations()
    frames = []
    with torch.inference_mode():
        for _ in range(EPISODE_STEPS):
            obs, _, dones, _ = wrapped.step(policy(obs))
            frames.append(env.render())
            if dones.any():
                break
    env.close()
    iio.imwrite(out / "vertical_jump_side.mp4", np.stack(frames), fps=50, codec="libx264", quality=6)


def training_curve(log: Path, out: Path, run_label: str) -> None:
    text = log.read_text(errors="ignore")
    blocks = re.split(r"Learning iteration (\d+)/\d+", text)
    its, peak, landed, success = [], [], [], []
    for i in range(1, len(blocks) - 1, 2):
        b = blocks[i + 1]
        m = {k: re.search(rf"Metrics/jump/{k}:\s*([-0-9.]+)", b) for k in ("peak_height", "landed", "jump_success")}
        if all(m.values()):
            its.append(int(blocks[i])); peak.append(float(m["peak_height"][1]))
            landed.append(float(m["landed"][1])); success.append(float(m["jump_success"][1]))
    fig, a = plt.subplots(figsize=(8, 4))
    a.plot(its, np.array(peak) * 100, label="mean peak rise (cm)", color="#4878d0")
    a.set(xlabel="training iteration", ylabel="peak base rise (cm)")
    b = a.twinx()
    b.plot(its, landed, label="landed", color="#6acc64", lw=0.8)
    b.plot(its, success, label="success", color="#d65f5f", lw=0.8)
    b.set(ylabel="rate", ylim=(0, 1))
    fig.legend(loc="lower right")
    a.set_title(f"Vertical stage ({run_label}): per-iteration episode means")
    fig.tight_layout()
    fig.savefig(out / "vertical_training_curve.png", dpi=110)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--train-log", type=Path, required=True)
    p.add_argument("--run-label", default="vertical_v5")
    p.add_argument("--trials", type=int, default=1024)
    p.add_argument("--step", choices=("all", "curve", "measure", "video"), default="all")
    data = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    p.add_argument("--out", type=Path, default=data / "media" / "plan2_vertical")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.step in ("all", "curve"):
        training_curve(args.train_log, args.out, args.run_label)
    if args.step in ("all", "measure"):
        print(json.dumps(measure(args.checkpoint.expanduser(), args.trials, args.out), indent=2))
    if args.step == "all":
        # Run video in a fresh process: creating a second Warp ManagerBasedRlEnv in one
        # process can trigger Warp CUDA error 700 on teardown/re-init.
        subprocess.run(
            [
                sys.executable, __file__,
                "--checkpoint", str(args.checkpoint),
                "--train-log", str(args.train_log),
                "--run-label", args.run_label,
                "--out", str(args.out),
                "--step", "video",
            ],
            check=True,
        )
    elif args.step == "video":
        video(args.checkpoint.expanduser(), args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
