"""Plan 2 Task 10: Warp GPU 40-cell (gap x drop) envelope sweep cross-check."""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import asdict, replace
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from dogbird_training.jump_rules import STABLE_TIME_S, UPRIGHT_MIN, format_reasons
from dogbird_training.scene_export import SWEEP_DROPS, SWEEP_GAP_WIDTHS
from dogbird_training.tasks.stand_jump import stand_jump_env_cfg, stand_jump_rl_cfg, stand_jump_terrain

EPISODE_STEPS = 300
PIE_REACH_MARGIN = 0.25


def warp_sweep(checkpoint: Path, trials: int = 50, seed: int = 0) -> list[dict]:
    """Run all 10 gap widths x 4 drops x `trials` envs in one Warp batch."""
    torch.manual_seed(seed)
    n_w, n_d = len(SWEEP_GAP_WIDTHS), len(SWEEP_DROPS)
    total = n_w * n_d * trials

    cfg = stand_jump_env_cfg(play=True)
    cfg.scene.num_envs = total
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 4.0),
        num_rows=n_w,
        num_cols=n_d,
        border_width=2.0,
        curriculum=True,
        difficulty_range=(0.0, 1.0),
        sub_terrains={
            f"drop_{j}": replace(
                stand_jump_terrain(),
                gap_width_range=(SWEEP_GAP_WIDTHS[0], SWEEP_GAP_WIDTHS[-1]),
                drop_range=(drop, drop),
                drop_mode="difficulty",
                random_drop_max_by_difficulty=None,
            )
            for j, drop in enumerate(SWEEP_DROPS)
        },
    )
    for dr_key in ("foot_friction", "encoder_bias", "base_com"):
        cfg.events.pop(dr_key, None)
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (0.12, 0.28), "y": (-0.10, 0.10), "z": (0.0, 0.0), "yaw": (-0.087, 0.087),
    }

    env = ManagerBasedRlEnv(cfg, device="cuda")
    try:
        vec = RslRlVecEnvWrapper(env, clip_actions=stand_jump_rl_cfg().clip_actions)
        runner = VelocityOnPolicyRunner(vec, asdict(stand_jump_rl_cfg()), log_dir=None, device="cuda")
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device="cuda")

        # Pin `trials` envs to each (row, col) cell.
        cell_rows = torch.arange(n_w, device="cuda").repeat_interleave(n_d * trials)
        cell_cols = torch.arange(n_d, device="cuda").repeat_interleave(trials).repeat(n_w)
        env.scene.terrain.terrain_levels[:] = cell_rows
        env.scene.terrain.terrain_types[:] = cell_cols
        env.scene.terrain.env_origins[:] = env.scene.terrain.terrain_origins[cell_rows, cell_cols]
        obs, _ = vec.reset()

        term = env.command_manager.get_term("jump")
        robot = env.scene["robot"]
        far_edge_x = term.far_edge_w[:, 0].clone()
        drops_t = -term.far_edge_w[:, 2].clone()

        done = torch.zeros(total, dtype=torch.bool, device="cuda")
        succeeded = torch.zeros(total, dtype=torch.bool, device="cuda")
        landed = torch.zeros(total, dtype=torch.bool, device="cuda")
        fc_died = torch.zeros(total, dtype=torch.bool, device="cuda")
        mbg_died = torch.zeros(total, dtype=torch.bool, device="cuda")
        pit_died = torch.zeros(total, dtype=torch.bool, device="cuda")
        pie_t_reach = torch.full((total,), -1.0, device="cuda")
        pie_ok = torch.zeros(total, dtype=torch.bool, device="cuda")
        pie_failed = torch.zeros(total, dtype=torch.bool, device="cuda")

        with torch.inference_mode():
            for step in range(EPISODE_STEPS):
                obs, _, dones, _ = vec.step(policy(obs))
                fresh = ~done
                ended = dones.bool() & fresh
                live = fresh & ~ended

                t = (step + 1) * env.step_dt
                pos = robot.data.root_link_pos_w
                upright = -robot.data.projected_gravity_b[:, 2] >= UPRIGHT_MIN

                if ended.any():
                    fc_end = env.termination_manager.get_term("failure_contact")[ended]
                    fc_died[ended] = fc_end
                    mbg_died[ended] = env.termination_manager.get_term("moved_before_go")[ended]
                    pit_died[ended] = env.termination_manager.get_term("in_pit")[ended]
                    pie_failed[ended] |= fc_end | (~pie_ok[ended])

                active_pie = live & ~pie_failed & ~pie_ok
                reached_now = active_pie & (pie_t_reach < 0) & (pos[:, 0] > far_edge_x + PIE_REACH_MARGIN)
                pie_t_reach = torch.where(reached_now, torch.full_like(pie_t_reach, t), pie_t_reach)
                tracking_pie = active_pie & (pie_t_reach >= 0)
                bad_pie = tracking_pie & ((~upright) | (pos[:, 0] <= far_edge_x) | (pos[:, 2] <= -drops_t - 0.5))
                pie_failed |= bad_pie
                pie_ok |= tracking_pie & (~bad_pie) & ((t - pie_t_reach) >= STABLE_TIME_S)

                succeeded[live] = term.succeeded[live]
                landed[live] = term.landed[live]
                done |= ended

        rows_out = []
        for r in range(n_w):
            for c in range(n_d):
                m = (cell_rows == r) & (cell_cols == c)
                s_cnt = int(succeeded[m].sum())
                p_cnt = int(pie_ok[m].sum())
                reasons: dict[str, int] = {}
                for idx in m.nonzero().flatten().tolist():
                    if succeeded[idx]:
                        k = "success"
                    elif fc_died[idx]:
                        k = "body_contact"
                    elif mbg_died[idx]:
                        k = "moved_before_go"
                    elif pit_died[idx]:
                        k = "fell_in_gap"
                    elif landed[idx]:
                        k = "unstable_after_landing"
                    else:
                        k = "did_not_reach"
                    reasons[k] = reasons.get(k, 0) + 1
                rows_out.append(
                    {
                        "gap_width": SWEEP_GAP_WIDTHS[r],
                        "drop": SWEEP_DROPS[c],
                        "trials": trials,
                        "successes": s_cnt,
                        "success_rate": s_cnt / trials,
                        "successes_pie_rule": p_cnt,
                        "reasons": reasons,
                    }
                )
        return rows_out
    finally:
        env.close()


def main(argv: list[str] | None = None) -> None:
    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=data_dir / "eval" / "stand_jump_sweep_warp.csv")
    args = parser.parse_args(argv)

    rows = warp_sweep(args.checkpoint.expanduser(), trials=args.trials, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["gap_width", "drop", "trials", "successes", "success_rate", "successes_pie_rule", "reasons"]
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k: r[k] for k in fields[:-1]}, "reasons": format_reasons(r["reasons"])})
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
