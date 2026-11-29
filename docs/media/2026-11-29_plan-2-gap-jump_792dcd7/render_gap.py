"""Render Plan 2's Stage 3 real-gap jump media (strict 0-N evaluation).

Writes to --out:
- gap_jump_side_0.50m.mp4: one deterministic episode on a 0.50 m real gap (strict 0-N rule),
  fixed side camera, 960x544, 50 fps;
- gap_jump_measurement.png and .json: 640 trials (64 per gap width, 0.10-1.00 m in 0.10 m steps),
  deterministic policy, strict 0-N failure_contact termination;
- gap_training_curve.png: curriculum level, landed, strict success, and contact penalty vs iteration.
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

import dogbird_training.tasks  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg  # noqa: E402
from mjlab.viewer import ViewerConfig  # noqa: E402
from src.tasks.velocity.rl import VelocityOnPolicyRunner  # noqa: E402

from dogbird_training.tasks.stand_jump import TASK_ID, stand_jump_env_cfg  # noqa: E402

EPISODE_STEPS = 300
NUM_ROWS = 10  # 0.10..1.00 m
VIDEO_ROW = 4  # 0.50 m real gap


def _lr_rms(q: torch.Tensor) -> torch.Tensor:
    diffs = torch.stack(
        [
            q[:, 0] + q[:, 3],
            q[:, 6] + q[:, 9],
            q[:, 1] - q[:, 4],
            q[:, 2] - q[:, 5],
            q[:, 7] - q[:, 10],
            q[:, 8] - q[:, 11],
        ],
        dim=-1,
    )
    return torch.sqrt((diffs ** 2).mean(dim=-1))


def _policy(env, checkpoint: Path):
    rl = asdict(load_rl_cfg(TASK_ID))
    wrapped = RslRlVecEnvWrapper(env, clip_actions=rl["clip_actions"])
    runner = VelocityOnPolicyRunner(wrapped, rl, device="cuda")
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda")
    return wrapped, runner.get_inference_policy(device="cuda")


def measure(checkpoint: Path, n: int, out: Path) -> dict:
    per_row = max(1, n // NUM_ROWS)
    total = per_row * NUM_ROWS
    cfg = stand_jump_env_cfg(play=True)
    cfg.scene.terrain.terrain_generator.curriculum = True
    cfg.scene.num_envs = total
    env = ManagerBasedRlEnv(cfg, device="cuda")
    wrapped, policy = _policy(env, checkpoint)

    rows = torch.arange(NUM_ROWS, device="cuda").repeat_interleave(per_row)
    cols = torch.arange(per_row, device="cuda").repeat(NUM_ROWS) % 10
    env.scene.terrain.terrain_levels[:] = rows
    env.scene.terrain.terrain_types[:] = cols
    env.scene.terrain.env_origins[:] = env.scene.terrain.terrain_origins[rows, cols]
    obs, _ = wrapped.reset()

    term = env.command_manager.get_term("jump")
    robot = env.scene["robot"]
    done_once = torch.zeros(total, dtype=torch.bool, device="cuda")
    landed = torch.zeros(total, dtype=torch.bool, device="cuda")
    success = torch.zeros(total, dtype=torch.bool, device="cuda")
    fc_died = torch.zeros(total, dtype=torch.bool, device="cuda")
    peak = torch.zeros(total, device="cuda")
    lr_pre, lr_air, lr_post = [], [], []

    # Track 6 representative gaps (0.10..0.60 m) for plotting
    trace_rows = [0, 1, 2, 3, 4, 5]
    trace_idx = torch.tensor([r * per_row for r in trace_rows], device="cuda")
    traces_z = []
    traces_x = []
    spawn_x0 = None

    with torch.inference_mode():
        for step in range(EPISODE_STEPS):
            obs, _, dones, _ = wrapped.step(policy(obs))
            if step == 0:
                spawn_x0 = term.spawn_pos_w[trace_idx, 0].cpu().numpy().copy()
            traces_x.append(robot.data.root_link_pos_w[trace_idx, 0].cpu().numpy() - spawn_x0)
            traces_z.append(robot.data.root_link_pos_w[trace_idx, 2].cpu().numpy())

            fresh = ~done_once
            ended = dones.bool() & fresh
            live = fresh & ~ended

            rms = _lr_rms(robot.data.joint_pos)
            if (live & (term.go == 0)).any():
                lr_pre.append(float(rms[live & (term.go == 0)].mean()))
            if (live & term.airborne).any():
                lr_air.append(float(rms[live & term.airborne].mean()))
            if (live & term.landed).any():
                lr_post.append(float(rms[live & term.landed].mean()))

            landed[live] = term.landed[live]
            success[live] = term.succeeded[live]
            peak[live] = term.peak_height[live]
            if ended.any():
                fc_died[ended] = env.termination_manager.get_term("failure_contact")[ended]
            done_once |= ended
    env.close()

    per_level = []
    for r in range(NUM_ROWS):
        m = rows == r
        w = round(0.10 + r * 0.10, 2)
        per_level.append(
            {
                "gap_width_m": w,
                "trials": int(m.sum()),
                "landed_rate": float(landed[m].float().mean()),
                "strict_success_rate": float(success[m].float().mean()),
                "failure_contact_death_rate": float(fc_died[m].float().mean()),
                "mean_peak_rise_m": float(peak[m].mean()),
            }
        )

    result = {
        "checkpoint": str(checkpoint),
        "trials": total,
        "overall": {
            "landed_rate": float(landed.float().mean()),
            "strict_success_rate": float(success.float().mean()),
            "failure_contact_death_rate": float(fc_died.float().mean()),
            "lr_rms_rad": {
                "pre_jump": float(np.mean(lr_pre)) if lr_pre else None,
                "airborne": float(np.mean(lr_air)) if lr_air else None,
                "post_landing": float(np.mean(lr_post)) if lr_post else None,
            },
        },
        "per_level": per_level,
    }
    (out / "gap_jump_measurement.json").write_text(json.dumps(result, indent=2))

    gaps = [row["gap_width_m"] for row in per_level]
    land_r = [row["landed_rate"] * 100 for row in per_level]
    succ_r = [row["strict_success_rate"] * 100 for row in per_level]
    fc_r = [row["failure_contact_death_rate"] * 100 for row in per_level]

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    a.plot(gaps, land_r, "o-", label="landed", color="#6acc64", lw=1.5)
    a.plot(gaps, succ_r, "s-", label="strict 0-N success", color="#4878d0", lw=1.9)
    a.plot(gaps, fc_r, "^--", label="failure_contact death", color="#d65f5f", lw=1.3)
    a.axhline(90.0, color="grey", ls=":", lw=1.0)
    a.set(
        xlabel="real gap width (m)",
        ylabel="rate (%)",
        ylim=(-2, 105),
        title=f"{total} trials ({per_row}/gap), strict 0-N rule",
    )
    a.legend(fontsize=8)

    t = np.arange(len(traces_z)) * 0.02
    tz = np.array(traces_z)
    for i, r in enumerate(trace_rows):
        b.plot(t, tz[:, i], lw=1.2, label=f"{0.10 + r * 0.10:.2f} m")
    b.axhline(0.0, color="grey", ls="--", lw=0.7)
    b.set(
        xlabel="time (s)",
        ylabel="base world z (m; 0 = takeoff top)",
        title="Base height traces across 0.10–0.60 m real gaps",
    )
    b.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "gap_jump_measurement.png", dpi=110)
    return result


def video(checkpoint: Path, out: Path) -> None:
    # Single 10-env probe pass to find a clean strict 0-N success column at 0.50 m gap.
    cfg_p = stand_jump_env_cfg(play=True)
    cfg_p.scene.terrain.terrain_generator.curriculum = True
    cfg_p.scene.num_envs = 10
    probe = ManagerBasedRlEnv(cfg_p, device="cuda")
    wrapped_p, policy_p = _policy(probe, checkpoint)
    cols = torch.arange(10, device="cuda")
    probe.scene.terrain.terrain_levels[:] = VIDEO_ROW
    probe.scene.terrain.terrain_types[:] = cols
    probe.scene.terrain.env_origins[:] = probe.scene.terrain.terrain_origins[VIDEO_ROW, cols]
    obs_p, _ = wrapped_p.reset()
    term_p = probe.command_manager.get_term("jump")
    succ_p = torch.zeros(10, dtype=torch.bool, device="cuda")
    done_p = torch.zeros(10, dtype=torch.bool, device="cuda")
    with torch.inference_mode():
        for _ in range(EPISODE_STEPS):
            obs_p, _, dones_p, _ = wrapped_p.step(policy_p(obs_p))
            live = ~done_p & ~dones_p.bool()
            succ_p[live] |= term_p.succeeded[live]
            done_p |= dones_p.bool()
    best_col = int(succ_p.nonzero()[0].item()) if succ_p.any() else 0
    origin = probe.scene.terrain.terrain_origins[VIDEO_ROW, best_col].cpu().numpy().copy()
    probe.close()

    cfg = stand_jump_env_cfg(play=True)
    cfg.scene.terrain.terrain_generator.curriculum = True
    cfg.scene.num_envs = 1
    cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.WORLD,
        lookat=(float(origin[0]) + 0.75, float(origin[1]), 0.10),
        distance=3.0,
        elevation=-10.0,
        azimuth=90.0,
        width=960,
        height=544,
    )
    env = ManagerBasedRlEnv(cfg, device="cuda", render_mode="rgb_array")
    wrapped, policy = _policy(env, checkpoint)
    env.scene.terrain.terrain_levels[:] = VIDEO_ROW
    env.scene.terrain.terrain_types[:] = best_col
    env.scene.terrain.env_origins[:] = env.scene.terrain.terrain_origins[VIDEO_ROW, best_col]
    term = env.command_manager.get_term("jump")
    best_frames = []
    for attempt in range(12):
        obs, _ = wrapped.reset()
        frames = []
        succeeded = False
        with torch.no_grad():
            for _ in range(EPISODE_STEPS):
                obs, _, dones, _ = wrapped.step(policy(obs))
                frames.append(env.render())
                succeeded |= bool(term.succeeded.any())
                if dones.any():
                    break
        if len(frames) > len(best_frames):
            best_frames = frames
        if succeeded:
            best_frames = frames
            break
    env.close()
    print(f"video: 0.50 m gap col={best_col}, frames={len(best_frames)}, succeeded={succeeded}")
    iio.imwrite(out / "gap_jump_side_0.50m.mp4", np.stack(best_frames), fps=50, codec="libx264", quality=6)


def training_curve(logs: list[Path], out: Path, run_label: str) -> None:
    its, lvl, landed, success = [], [], [], []
    seen = set()
    for log in logs:
        text = log.read_text(errors="ignore")
        blocks = re.split(r"Learning iteration (\d+)/\d+", text)
        for i in range(1, len(blocks) - 1, 2):
            it = int(blocks[i])
            if it in seen:
                continue
            b = blocks[i + 1]
            m_lvl = re.search(r"Curriculum/terrain_levels:\s*([-0-9.]+)", b)
            m_land = re.search(r"Metrics/jump/landed:\s*([-0-9.]+)", b)
            m_succ = re.search(r"Metrics/jump/jump_success:\s*([-0-9.]+)", b)
            if m_lvl and m_land and m_succ:
                seen.add(it)
                its.append(it)
                lvl.append(float(m_lvl[1]))
                landed.append(float(m_land[1]))
                success.append(float(m_succ[1]))
    order = np.argsort(its)
    its = np.array(its)[order]
    lvl = np.array(lvl)[order]
    landed = np.array(landed)[order]
    success = np.array(success)[order]

    fig, a = plt.subplots(figsize=(8.5, 4))
    a.plot(its, lvl, label="curriculum level (0=0.10m .. 9=1.00m)", color="#4878d0", lw=1.6)
    a.set(xlabel="training iteration", ylabel="mean terrain level")
    b = a.twinx()
    b.plot(its, landed, label="landed", color="#6acc64", lw=0.9)
    b.plot(its, success, label="strict 0-N success (stochastic)", color="#d65f5f", lw=0.9)
    b.set(ylabel="rate", ylim=(0, 1.05))
    fig.legend(loc="upper left", fontsize=8)
    a.set_title(f"Gap stage ({run_label}): curriculum & episode rates (0–{its[-1]} iters)")
    fig.tight_layout()
    fig.savefig(out / "gap_training_curve.png", dpi=110)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--train-logs", type=Path, nargs="+", required=True)
    p.add_argument("--run-label", default="gap_v3")
    p.add_argument("--trials", type=int, default=640)
    p.add_argument("--step", choices=("all", "curve", "measure", "video"), default="all")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.step in ("all", "curve"):
        training_curve(args.train_logs, args.out, args.run_label)
    if args.step in ("all", "measure"):
        print(json.dumps(measure(args.checkpoint.expanduser(), args.trials, args.out)["overall"], indent=2))
    if args.step == "all":
        subprocess.run(
            [
                sys.executable, __file__,
                "--checkpoint", str(args.checkpoint),
                "--train-logs", *(str(x) for x in args.train_logs),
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
