"""Render Plan 2's distance-jump media (stage 2 of the staged jump training).

Writes to --out:
- distance_jump_side.mp4: one episode at 0.50 m virtual gap, deterministic policy, fixed side camera,
  960x544, 50 fps;
- distance_jump_measurement.png and .json: 1024 trials (64 per virtual-gap row, 0.0-1.5 m in 0.1 m
  steps), deterministic policy, play settings (no observation noise): landing, success, single-leap
  (no virtual-gap touch) rates, left-right leg symmetry lr_rms, and x/z traces;
- distance_training_curve.png: curriculum level, landing, success, and symmetry loss vs iteration.

Run from training/:
    MUJOCO_GL=egl PYTHONPATH=$PWD:$PWD/third_party/unitree_rl_mjlab .venv/bin/python \
        ../docs/media/2026-11-29_plan-2-distance-jump_e639001/render_distance.py \
        --checkpoint ~/dogbird_data/logs/rsl_rl/go2_jump_distance/distance_v5/2026-11-29_13-34-24_seg0/model_999.pt \
        --train-log ../.agents/runs/2026-11-28-plan-2-jump-experiment/t7_distance5.log \
        --run-label distance_v5 \
        --out ../docs/media/2026-11-29_plan-2-distance-jump_e639001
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

from dogbird_training.tasks.stand_jump import (  # noqa: E402
    DISTANCE_ROWS,
    DISTANCE_TASK_ID,
    jump_distance_env_cfg,
)

EPISODE_STEPS = 300  # 6 s at 50 Hz
VIDEO_ROW = 5  # 0.50 m virtual gap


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
    rl = asdict(load_rl_cfg(DISTANCE_TASK_ID))
    wrapped = RslRlVecEnvWrapper(env, clip_actions=rl["clip_actions"])
    runner = VelocityOnPolicyRunner(wrapped, rl, device="cuda")
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda")
    return wrapped, runner.get_inference_policy(device="cuda")


def measure(checkpoint: Path, n: int, out: Path) -> dict:
    per_row = max(1, n // DISTANCE_ROWS)
    total = per_row * DISTANCE_ROWS
    cfg = jump_distance_env_cfg(play=True)
    # Keep deterministic curriculum row ordering (row r -> virtual gap r * 0.1 m).
    cfg.scene.terrain.terrain_generator.curriculum = True
    cfg.scene.num_envs = total
    env = ManagerBasedRlEnv(cfg, device="cuda")
    wrapped, policy = _policy(env, checkpoint)

    rows = torch.arange(DISTANCE_ROWS, device="cuda").repeat_interleave(per_row)
    env.scene.terrain.terrain_levels[:] = rows
    env.scene.terrain.terrain_types[:] = 0
    env.scene.terrain.env_origins[:] = env.scene.terrain.terrain_origins[rows, 0]
    obs, _ = wrapped.reset()

    term = env.command_manager.get_term("jump")
    robot = env.scene["robot"]
    done_once = torch.zeros(total, dtype=torch.bool, device="cuda")
    peak = torch.zeros(total, device="cuda")
    landed = torch.zeros(total, dtype=torch.bool, device="cuda")
    success = torch.zeros(total, dtype=torch.bool, device="cuda")
    final_dx = torch.zeros(total, device="cuda")
    touched_gap = torch.zeros(total, dtype=torch.bool, device="cuda")

    trace_rows = [1, 3, 5, 7, 10, 14]
    trace_idx = torch.tensor([r * per_row for r in trace_rows], device="cuda")
    go_time = term.hold_time[trace_idx].cpu().numpy().copy()
    traces_x, traces_z = [], []
    spawn_x0 = None
    spawn_z0 = None
    lr_pre, lr_air, lr_post = [], [], []

    with torch.inference_mode():
        for step in range(EPISODE_STEPS):
            obs, _, dones, _ = wrapped.step(policy(obs))
            if step == 0:
                spawn_x0 = term.spawn_pos_w[trace_idx, 0].cpu().numpy().copy()
                spawn_z0 = term.spawn_pos_w[trace_idx, 2].cpu().numpy().copy()
            traces_x.append(robot.data.root_link_pos_w[trace_idx, 0].cpu().numpy() - spawn_x0)
            traces_z.append(robot.data.root_link_pos_w[trace_idx, 2].cpu().numpy() - spawn_z0)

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

            # Detect foot contact inside the virtual gap (near_edge_x, far_edge_x) after go before landing.
            near_x = env.scene.env_origins[:, 0] + term.cfg.spawn_before_edge
            far_x = term.far_edge_w[:, 0]
            feet_x = robot.data.site_pos_w[:, term.foot_site_ids, 0]
            foot_contact = env.scene[term.cfg.feet_contact_sensor].data.found.reshape(total, -1) > 0
            in_gap = foot_contact & (feet_x > near_x[:, None]) & (feet_x < far_x[:, None])
            touched_gap |= live & (term.go > 0) & (~term.landed) & in_gap.any(dim=-1)

            peak[live] = term.peak_height[live]
            landed[live] = term.landed[live]
            success[live] = term.succeeded[live]
            final_dx[live] = robot.data.root_link_pos_w[live, 0] - term.spawn_pos_w[live, 0]
            done_once |= ended
    env.close()

    per_level = []
    for r in range(DISTANCE_ROWS):
        m = rows == r
        vg = round(r * 0.1, 2)
        single_leap_succ = success[m] & (~touched_gap[m])
        per_level.append(
            {
                "virtual_gap_m": vg,
                "trials": int(m.sum()),
                "landed_rate": float(landed[m].float().mean()),
                "success_rate": float(success[m].float().mean()),
                "single_leap_success_rate": float(single_leap_succ.float().mean()),
                "virtual_gap_touch_rate": float(touched_gap[m].float().mean()),
                "mean_dx_m": float(final_dx[m].mean()),
                "mean_peak_rise_m": float(peak[m].mean()),
            }
        )

    result = {
        "checkpoint": str(checkpoint),
        "trials": total,
        "overall": {
            "landed_rate": float(landed.float().mean()),
            "success_rate": float(success.float().mean()),
            "single_leap_success_rate": float((success & ~touched_gap).float().mean()),
            "virtual_gap_touch_rate": float(touched_gap.float().mean()),
            "mean_dx_m": float(final_dx.mean()),
            "mean_peak_rise_m": float(peak.mean()),
            "lr_rms_rad": {
                "pre_jump": float(np.mean(lr_pre)) if lr_pre else None,
                "airborne": float(np.mean(lr_air)) if lr_air else None,
                "post_landing": float(np.mean(lr_post)) if lr_post else None,
            },
        },
        "per_level": per_level,
    }
    (out / "distance_jump_measurement.json").write_text(json.dumps(result, indent=2))

    vgaps = [row["virtual_gap_m"] for row in per_level]
    succ_r = [row["success_rate"] * 100 for row in per_level]
    land_r = [row["landed_rate"] * 100 for row in per_level]
    single_r = [row["single_leap_success_rate"] * 100 for row in per_level]

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    a.plot(vgaps, land_r, "o-", label="landed", color="#6acc64", lw=1.5)
    a.plot(vgaps, succ_r, "s-", label="success (flat rule)", color="#4878d0", lw=1.8)
    a.plot(vgaps, single_r, "^--", label="single-leap success (no gap touch)", color="#d65f5f", lw=1.5)
    a.axhline(90.0, color="grey", ls=":", lw=1.0)
    a.set(
        xlabel="virtual gap width (m)",
        ylabel="rate (%)",
        ylim=(-2, 105),
        title=f"{total} trials ({per_row}/level): overall success {result['overall']['success_rate']:.1%}",
    )
    a.legend(fontsize=8, loc="lower left")

    t = np.arange(len(traces_x)) * 0.02
    tx = np.array(traces_x)
    for i, r in enumerate(trace_rows):
        b.plot(t, tx[:, i], lw=1.3, label=f"vgap {r * 0.1:.1f} m")
        b.axvline(go_time[i], color="grey", lw=0.4, ls=":")
    b.set(
        xlabel="time (s); dotted: go signal",
        ylabel="forward travel x − spawn_x (m)",
        title="Forward displacement, 6 virtual-gap levels",
    )
    b.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "distance_jump_measurement.png", dpi=110)
    return result


def video(checkpoint: Path, out: Path) -> None:
    cfg = jump_distance_env_cfg(play=True)
    cfg.scene.terrain.terrain_generator.curriculum = True
    cfg.scene.num_envs = 1
    probe = ManagerBasedRlEnv(cfg, device="cuda")
    origin = probe.scene.terrain.terrain_origins[VIDEO_ROW, 0].cpu().numpy()
    probe.close()

    cfg = jump_distance_env_cfg(play=True)
    cfg.scene.terrain.terrain_generator.curriculum = True
    cfg.scene.num_envs = 1
    cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.WORLD,
        lookat=(float(origin[0]) + 0.75, float(origin[1]), 0.30),
        distance=3.2,
        elevation=-8.0,
        azimuth=90.0,
        width=960,
        height=544,
    )
    env = ManagerBasedRlEnv(cfg, device="cuda", render_mode="rgb_array")
    wrapped, policy = _policy(env, checkpoint)
    env.scene.terrain.terrain_levels[:] = VIDEO_ROW
    env.scene.terrain.terrain_types[:] = 0
    env.scene.terrain.env_origins[:] = env.scene.terrain.terrain_origins[VIDEO_ROW, 0]
    obs, _ = wrapped.reset()

    frames = []
    with torch.inference_mode():
        for _ in range(EPISODE_STEPS):
            obs, _, dones, _ = wrapped.step(policy(obs))
            frames.append(env.render())
            if dones.any():
                break
    env.close()
    iio.imwrite(out / "distance_jump_side.mp4", np.stack(frames), fps=50, codec="libx264", quality=6)


def training_curve(log: Path, out: Path, run_label: str) -> None:
    text = log.read_text(errors="ignore")
    blocks = re.split(r"Learning iteration (\d+)/\d+", text)
    its, lvl, landed, success, sym = [], [], [], [], []
    for i in range(1, len(blocks) - 1, 2):
        b = blocks[i + 1]
        m_lvl = re.search(r"Curriculum/terrain_levels:\s*([-0-9.]+)", b)
        m_land = re.search(r"Metrics/jump/landed:\s*([-0-9.]+)", b)
        m_succ = re.search(r"Metrics/jump/jump_success:\s*([-0-9.]+)", b)
        m_sym = re.search(r"Mean symmetry loss:\s*([-0-9.]+)", b)
        if m_lvl and m_land and m_succ:
            its.append(int(blocks[i]))
            lvl.append(float(m_lvl[1]))
            landed.append(float(m_land[1]))
            success.append(float(m_succ[1]))
            sym.append(float(m_sym[1]) if m_sym else np.nan)

    fig, a = plt.subplots(figsize=(8.5, 4))
    a.plot(its, lvl, label="curriculum level (×0.1 m vgap)", color="#4878d0", lw=1.6)
    a.set(xlabel="training iteration", ylabel="mean terrain level")
    b = a.twinx()
    b.plot(its, landed, label="landed", color="#6acc64", lw=0.9)
    b.plot(its, success, label="success (stochastic)", color="#d65f5f", lw=0.9)
    b.set(ylabel="rate", ylim=(0, 1.05))
    fig.legend(loc="lower right")
    a.set_title(f"Distance stage ({run_label}): curriculum & episode rates (final sym loss {sym[-1]:.4f})")
    fig.tight_layout()
    fig.savefig(out / "distance_training_curve.png", dpi=110)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--train-log", type=Path, required=True)
    p.add_argument("--run-label", default="distance_v5")
    p.add_argument("--trials", type=int, default=1024)
    p.add_argument("--step", choices=("all", "curve", "measure", "video"), default="all")
    data = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    p.add_argument("--out", type=Path, default=data / "media" / "plan2_distance")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.step in ("all", "curve"):
        training_curve(args.train_log, args.out, args.run_label)
    if args.step in ("all", "measure"):
        print(json.dumps(measure(args.checkpoint.expanduser(), args.trials, args.out)["overall"], indent=2))
    if args.step == "all":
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
