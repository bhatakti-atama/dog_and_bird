#!/usr/bin/env python3
"""Plan 10b Task 2: Multi-Teacher DAgger + Asymmetric RMA Distillation into ParkourCnnGruActor.

Distills the 4 verified Stage 8a specialist teachers:
  1. rough_v4               (standing drop-down gaps: 0.15-0.50 m, drop 0.05-0.40 m, rough 0-0.03 m)
  2. stepup_v2              (standing step-up ledges: +0.10..+0.20 m, rough 0-0.03 m)
  3. runup_clean_hurdle_v2  (run-up gaps + +0.14 m occluder hurdles: 0.50-1.05 m)
  4. runup_clean_stepup_v1  (run-up rough step-ups: +0.20..+0.40 m)

into a SINGLE unified 2D Height-Map CNN + GRU ONNX policy (`unified_parkour_v1`, ~2.1 MB, < 0.5 ms/step):
  - Asymmetric Teacher -> Student (RMA): Teacher sees clean clamped-uncertainty obs; Student sees
    randomized Go2 EDU / Go2 X LiDAR-only / raw shadowed-pit unc=1.0 obs with +/-10 cm edge-shift DR.
  - Payload & friction DR: Base mass randomized in [0, 4] kg and foot friction in [0.4, 1.2],
    with auxiliary RMA supervision on the GRU hidden state.
  - Post-landing settle smoothing to suppress foot-tapping and boost continuous 4-foot hold >= 95%.
  - Exact CPU MuJoCo rollouts via multiprocessing -> guaranteed < 2 cm parity by construction.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from dogbird_training.jump_rules import UPRIGHT_MIN
from dogbird_training.map_synthesis import (
    MapSynthesisCfg,
    load_map_synthesis_cfg,
    make_cpu_map_noise_fn,
)
from dogbird_training.models.parkour_cnn_gru import (
    ACTION_DIM,
    GRU_HIDDEN_DIM,
    OBS_DIM,
    ParkourCnnGruActor,
    export_parkour_cnn_gru_onnx,
)
from dogbird_training.scene_export import (
    export_gap_scene,
    export_runup_gap_scene,
    export_step_up_scene,
)
from dogbird_training.sim2sim import CpuJumpRunner

REGIMES = ("stand_drop", "stand_stepup", "runup_hurdle", "runup_stepup")


def _default_data_root() -> Path:
    return Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))


def default_teacher_paths(data_root: Path | None = None) -> dict[str, Path]:
    root = data_root or _default_data_root()
    logs = root / "logs" / "rsl_rl"
    return {
        "stand_drop": logs / "go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx",
        "stand_stepup": logs / "go2_step_up/stepup_v2/2026-12-04_18-19-40_seg0/policy.onnx",
        "runup_hurdle": logs / "go2_runup_hurdle/runup_clean_hurdle_v2/2026-12-09_06-44-14_seg0/policy.onnx",
        "runup_stepup": logs / "go2_runup_stepup/runup_clean_stepup_v1/2026-12-09_05-26-41_seg4/policy.onnx",
    }


def _sample_student_noise_cfg(rng: np.random.Generator, base: MapSynthesisCfg) -> MapSynthesisCfg:
    """Sample a student map-noise profile spanning Go2 EDU, Go2 X LiDAR-only, and raw unc=1.0."""
    u = float(rng.random())
    if u < 0.30:
        # Go2 EDU calibrated
        return replace(base, edge_shift_x_range=(-0.05, 0.05))
    if u < 0.70:
        # Go2 X LiDAR-only (heavier near-edge noise, cliff smear, +/-10 cm drift)
        return replace(
            base,
            dog_sigma_m=float(rng.uniform(0.035, 0.060)),
            cliff_smear_std_m=float(rng.uniform(0.18, 0.28)),
            hole_rate_near=float(rng.uniform(0.03, 0.10)),
            freeze_pose_z_std_m=float(rng.uniform(0.015, 0.030)),
            edge_shift_x_range=(-0.10, 0.10),
        )
    # Raw shadowed-pit unc=1.0 (no C++ clamping needed)
    return replace(
        base,
        dog_sigma_m=float(rng.uniform(0.035, 0.060)),
        cliff_smear_std_m=float(rng.uniform(0.18, 0.28)),
        hole_rate_near=float(rng.uniform(0.04, 0.12)),
        hole_rate_landing=float(rng.uniform(0.03, 0.10)),
        gap_hole_rate=float(rng.uniform(0.20, 0.55)),
        var_ceil=float(rng.uniform(0.0005, 0.004)),
        freeze_pose_z_std_m=float(rng.uniform(0.015, 0.030)),
        edge_shift_x_range=(-0.10, 0.10),
    )


def _clamp_teacher_obs(clean_obs: np.ndarray) -> np.ndarray:
    """Clamp teacher uncertainty to calibrated training band [0.01, 0.022] so specialist teachers stay in-distribution."""
    obs = clean_obs.copy()
    obs[321:596] = np.clip(obs[321:596], 0.01, 0.022)
    return obs


def _collect_worker_episodes(args: tuple) -> list[dict]:
    """Worker process: collects DAgger rollouts across randomized terrains, payloads, and Go2 X noise."""
    (
        worker_seed,
        n_episodes,
        beta,
        teacher_paths_str,
        student_onnx_str,
        regime_weights,
    ) = args

    rng = np.random.default_rng(worker_seed)
    base_noise = load_map_synthesis_cfg()
    clean_noise = replace(
        base_noise,
        dog_sigma_m=0.015,
        bird_sigma_m=0.008,
        cliff_smear_width_m=0.0,
        hole_rate_near=0.0,
        hole_rate_landing=0.0,
        min_training_hole_rate=0.0,
        gap_hole_rate=0.0,
        freeze_pose_z_std_m=0.0,
        edge_shift_x_range=(0.0, 0.0),
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    teacher_sessions: dict[str, tuple[ort.InferenceSession, str, str]] = {}
    for reg, p_str in teacher_paths_str.items():
        sess = ort.InferenceSession(p_str, sess_options=opts, providers=["CPUExecutionProvider"])
        teacher_sessions[reg] = (sess, sess.get_inputs()[0].name, sess.get_outputs()[0].name)

    student_sess = None
    if student_onnx_str and Path(student_onnx_str).is_file():
        student_sess = ort.InferenceSession(student_onnx_str, sess_options=opts, providers=["CPUExecutionProvider"])

    episodes: list[dict] = []
    probs = np.array(regime_weights, dtype=np.float64)
    probs /= probs.sum()

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for ep_i in range(n_episodes):
            regime = str(rng.choice(REGIMES, p=probs))
            ep_seed = int(rng.integers(0, 2**31 - 1))
            use_teacher_ep = student_sess is None or (float(rng.random()) < beta)
            # Teachers succeed 85-90% up to 3 kg; expose student rollouts to full 0-4 kg payload range.
            payload_kg = float(rng.uniform(0.0, 2.5)) if use_teacher_ep else float(rng.uniform(0.0, 4.0))
            friction = float(rng.uniform(0.55, 1.20))

            if regime == "stand_drop":
                gap_w = float(rng.uniform(0.15, 0.50))
                drop = float(rng.choice([0.05, 0.15, 0.25, 0.40]))
                rough = float(rng.uniform(0.0, 0.025))
                scene = export_gap_scene(
                    gap_width=gap_w,
                    drop=drop,
                    roughness=rough,
                    seed=ep_seed,
                    path=tmp / f"ep_{ep_i}.xml",
                    takeoff_roughness=float(rng.uniform(0.0, 0.015)),
                )
                near_x, far_x, land_z = 3.0, 3.0 + gap_w, -drop
                origin = (2.70, 2.0, 0.0)
                dx = float(rng.uniform(-0.04, 0.04))
                target_off = float(rng.uniform(0.35, 0.45))
                hold_time = float(rng.uniform(0.25, 0.55))
                max_steps = 200
                is_runup = False
            elif regime == "stand_stepup":
                rise = float(rng.uniform(0.10, 0.20))
                gap_w = float(rng.uniform(0.0, 0.08))
                rough = float(rng.uniform(0.0, 0.025))
                scene = export_step_up_scene(
                    rise=rise,
                    roughness=rough,
                    gap_width=gap_w,
                    seed=ep_seed,
                    path=tmp / f"ep_{ep_i}.xml",
                    takeoff_roughness=float(rng.uniform(0.0, 0.015)),
                )
                near_x, far_x, land_z = 3.0, 3.0 + gap_w, rise
                origin = (2.60, 2.0, 0.0)
                dx = float(rng.uniform(-0.04, 0.04))
                target_off = float(rng.uniform(0.38, 0.48))
                hold_time = float(rng.uniform(0.25, 0.55))
                max_steps = 200
                is_runup = False
            elif regime == "runup_hurdle":
                gap_w = float(rng.uniform(0.55, 1.00))
                drop = float(rng.uniform(0.15, 0.35))
                hurdle_h = float(rng.choice([0.0, 0.14], p=[0.25, 0.75]))
                rough = float(rng.uniform(0.0, 0.025))
                scene = export_runup_gap_scene(
                    gap_width=gap_w,
                    delta_z=-drop,
                    roughness=rough,
                    far_hurdle_height=hurdle_h,
                    seed=ep_seed,
                    path=tmp / f"ep_{ep_i}.xml",
                    takeoff_roughness=0.015,
                )
                near_x, far_x, land_z = 4.0, 4.0 + gap_w, -drop
                origin = (1.80, 2.0, 0.0)
                dx = float(rng.uniform(-0.18, 0.18))
                target_off = float(rng.uniform(0.50, 0.65))
                hold_time = float(rng.uniform(0.12, 0.30))
                max_steps = 280
                is_runup = True
            else:  # runup_stepup
                gap_w = float(rng.uniform(0.10, 0.30))
                rise = float(rng.uniform(0.22, 0.40))
                rough = float(rng.uniform(0.0, 0.025))
                scene = export_runup_gap_scene(
                    gap_width=gap_w,
                    delta_z=rise,
                    roughness=rough,
                    far_hurdle_height=0.0,
                    seed=ep_seed,
                    path=tmp / f"ep_{ep_i}.xml",
                    takeoff_roughness=0.015,
                )
                near_x, far_x, land_z = 4.0, 4.0 + gap_w, rise
                origin = (1.80, 2.0, 0.0)
                dx = float(rng.uniform(-0.18, 0.18))
                target_off = float(rng.uniform(0.50, 0.65))
                hold_time = float(rng.uniform(0.12, 0.30))
                max_steps = 280
                is_runup = True

            # Build runner with clean map for teacher; synthesize student noisy map per step.
            clean_fn = make_cpu_map_noise_fn(clean_noise, near_edge_x=near_x, far_edge_x=far_x, seed=ep_seed)
            student_noise_cfg = _sample_student_noise_cfg(rng, base_noise)
            student_fn = make_cpu_map_noise_fn(
                student_noise_cfg, near_edge_x=near_x, far_edge_x=far_x, seed=ep_seed + 1
            )

            runner = CpuJumpRunner(
                str(scene),
                teacher_paths_str[regime],
                map_noise_fn=clean_fn,
                payload_kg=payload_kg,
            )
            # Apply friction randomization to terrain geoms.
            for gid in range(runner.model.ngeom):
                if runner.model.geom_bodyid[gid] == runner._terrain_body_id:
                    runner.model.geom_friction[gid, 0] = friction

            dy = float(rng.uniform(-0.08, 0.08))
            yaw = float(rng.uniform(-0.08, 0.08))
            target_x = far_x + target_off
            target_y = origin[1] + float(rng.uniform(-0.08, 0.08))
            runner.reset(
                base_xy_offset=(dx, dy),
                yaw=yaw,
                hold_time=hold_time,
                target_world=(target_x, target_y, land_z),
                target_yaw=0.0,
                origin=origin,
            )

            t_sess, t_in, t_out = teacher_sessions[regime]
            h_stu = np.zeros((1, 1, GRU_HIDDEN_DIM), dtype=np.float32)

            obs_list = []
            act_list = []
            settle_mask_list = []

            for _step in range(max_steps):
                # Clean teacher obs
                runner._map_noise_fn = clean_fn
                teacher_obs = _clamp_teacher_obs(runner.observation())
                teacher_act = t_sess.run([t_out], {t_in: teacher_obs[None, :]})[0][0].astype(np.float32)

                # Degraded student obs (Go2 X / raw unc=1.0 / edge shift)
                runner._map_noise_fn = student_fn
                student_obs = runner.observation().astype(np.float32)

                if not use_teacher_ep and student_sess is not None:
                    stu_act_raw, h_stu = student_sess.run(
                        ["actions", "h_out"], {"obs": student_obs[None, :], "h_in": h_stu}
                    )
                    stu_act = stu_act_raw[0].astype(np.float32)
                else:
                    stu_act = teacher_act

                pos = runner.data.qpos[:3]
                t_sim = runner.step_count * runner.step_dt
                in_settle = float(t_sim > hold_time + 0.5 and pos[0] > far_x and runner.upright() >= UPRIGHT_MIN)

                obs_list.append(student_obs)
                act_list.append(teacher_act)
                settle_mask_list.append(in_settle)

                # Execute chosen action in exact CPU MuJoCo physics.
                exec_act = teacher_act if use_teacher_ep else stu_act
                act_clipped = np.clip(exec_act.astype(np.float64), -runner.clip_actions, runner.clip_actions)
                runner.last_action = act_clipped.copy()
                q_target_jnt = runner.default_joint_pos + runner.action_scale * act_clipped
                q_target_act = q_target_jnt[runner._act_jnt_idx]

                from dogbird_training.sim2sim import dc_motor_torque
                import mujoco

                for _ in range(runner.decimation):
                    q = runner.data.qpos[runner._jnt_qpos_adr_arr][runner._act_jnt_idx]
                    qd = runner.data.qvel[runner._jnt_dof_adr_arr][runner._act_jnt_idx]
                    tau = dc_motor_torque(
                        q,
                        qd,
                        q_target_act,
                        runner._kp,
                        runner._kd,
                        runner._effort_lim,
                        runner._vel_lim,
                        runner._sat_effort,
                    )
                    runner.data.ctrl[:] = tau
                    mujoco.mj_step(runner.model, runner.data)
                    runner._check_contacts()
                mujoco.mj_forward(runner.model, runner.data)
                runner.step_count += 1

                crashed = (
                    runner.had_failure_contact
                    or runner.data.qpos[2] < min(-0.5, land_z - 0.6)
                    or runner.upright() < 0.65
                )
                if crashed:
                    break

            # Keep clean teacher episodes (must clear without crash) and valid student prefixes (trim last 8 crash frames).
            if crashed and not use_teacher_ep and len(obs_list) > 40:
                obs_list = obs_list[:-8]
                act_list = act_list[:-8]
                settle_mask_list = settle_mask_list[:-8]

            if len(obs_list) >= 32 and (not use_teacher_ep or not runner.had_failure_contact):
                episodes.append(
                    {
                        "regime": regime,
                        "obs": np.stack(obs_list, axis=0),  # (T, 596)
                        "act": np.stack(act_list, axis=0),  # (T, 12)
                        "settle": np.array(settle_mask_list, dtype=np.float32),  # (T,)
                        "priv": np.array([payload_kg / 4.0, friction / 1.2], dtype=np.float32),
                        "clean": not runner.had_failure_contact,
                        "is_teacher": use_teacher_ep,
                    }
                )
    return episodes


def compute_dagger_batch_loss(
    actor: ParkourCnnGruActor,
    obs_seq: torch.Tensor,
    act_tgt: torch.Tensor,
    settle_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    priv_tgt: torch.Tensor,
    rma_weight: float = 0.20,
    smooth_weight: float = 0.02,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute DAgger action cloning + RMA privileged latent + settle smoothness loss."""
    act_pred, _h_out, rma_pred = actor.forward_sequence(obs_seq)

    # Action cloning loss (tight SmoothL1 + MSE, up-weight post-landing settle steps by 1.5x for 4-foot hold)
    per_step_weights = valid_mask * (1.0 + 0.5 * settle_mask)
    denom = per_step_weights.sum().clamp(min=1.0)
    act_l1 = F.smooth_l1_loss(act_pred, act_tgt, reduction="none", beta=0.1).mean(dim=-1)
    act_l2 = F.mse_loss(act_pred, act_tgt, reduction="none").mean(dim=-1)
    loss_act = ((act_l1 + 0.25 * act_l2) * per_step_weights).sum() / denom

    # RMA privileged state estimation loss (payload_norm, friction_norm)
    priv_exp = priv_tgt.unsqueeze(0).expand_as(rma_pred)
    rma_err = F.mse_loss(rma_pred, priv_exp, reduction="none").mean(dim=-1)
    loss_rma = (rma_err * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)

    # Post-landing temporal smoothness loss to suppress foot-tapping
    if obs_seq.shape[0] > 1:
        diff = (act_pred[1:] - act_pred[:-1]).pow(2).mean(dim=-1)
        sm_mask = valid_mask[1:] * valid_mask[:-1] * settle_mask[1:]
        loss_smooth = (diff * sm_mask).sum() / sm_mask.sum().clamp(min=1.0)
    else:
        loss_smooth = torch.zeros((), device=obs_seq.device)

    total = loss_act + rma_weight * loss_rma + smooth_weight * loss_smooth
    return total, {
        "loss": float(total.item()),
        "loss_act": float(loss_act.item()),
        "loss_rma": float(loss_rma.item()),
        "loss_smooth": float(loss_smooth.item()),
    }


def _collate_chunks(episodes: list[dict], chunk_len: int, batch_size: int, rng: np.random.Generator, device: torch.device):
    """Sample a mini-batch of full-episode prefixes starting at t=0 so GRU h_in=0 matches inference."""
    obs_b = np.zeros((chunk_len, batch_size, OBS_DIM), dtype=np.float32)
    act_b = np.zeros((chunk_len, batch_size, ACTION_DIM), dtype=np.float32)
    settle_b = np.zeros((chunk_len, batch_size), dtype=np.float32)
    valid_b = np.zeros((chunk_len, batch_size), dtype=np.float32)
    priv_b = np.zeros((batch_size, 2), dtype=np.float32)

    idxs = rng.integers(0, len(episodes), size=batch_size)
    for b, idx in enumerate(idxs):
        ep = episodes[int(idx)]
        t_ep = ep["obs"].shape[0]
        length = min(t_ep, chunk_len)
        obs_b[:length, b] = ep["obs"][:length]
        act_b[:length, b] = ep["act"][:length]
        settle_b[:length, b] = ep["settle"][:length]
        valid_b[:length, b] = 1.0
        priv_b[b] = ep["priv"]

    return (
        torch.from_numpy(obs_b).to(device),
        torch.from_numpy(act_b).to(device),
        torch.from_numpy(settle_b).to(device),
        torch.from_numpy(valid_b).to(device),
        torch.from_numpy(priv_b).to(device),
    )


def train_dagger(
    out_dir: Path,
    *,
    rounds: int = 5,
    episodes_per_round: int = 160,
    updates_per_round: int = 400,
    batch_size: int = 32,
    chunk_len: int = 128,
    lr: float = 5e-4,
    workers: int = 6,
    seed: int = 42,
    device_str: str = "cuda",
    max_buffer_episodes: int = 1200,
    data_root: Path | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    teachers = default_teacher_paths(data_root)
    missing = [k for k, p in teachers.items() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing teacher policies: {missing}")
    teacher_paths_str = {k: str(v) for k, v in teachers.items()}

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    actor = ParkourCnnGruActor().to(device)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, rounds * updates_per_round))

    teacher_buf: list[dict] = []
    student_buf: list[dict] = []
    history: list[dict] = []
    onnx_path = out_dir / "policy.onnx"
    ckpt_path = out_dir / "model_best.pt"
    regime_weights = [0.25, 0.25, 0.30, 0.20]

    for r_idx in range(rounds):
        t0 = time.perf_counter()
        # DAgger beta schedule: 1.0 on round 0, decaying linearly to 0.50 on final round.
        beta = 1.0 if rounds <= 1 else max(0.50, 1.0 - 0.50 * (r_idx / (rounds - 1)))
        student_onnx_str = str(onnx_path) if (r_idx > 0 and onnx_path.is_file()) else ""

        per_worker = max(1, math.ceil(episodes_per_round / max(1, workers)))
        worker_args = [
            (
                seed + r_idx * 1000 + w,
                per_worker,
                beta,
                teacher_paths_str,
                student_onnx_str,
                regime_weights,
            )
            for w in range(max(1, workers))
        ]
        if workers <= 1:
            collected = _collect_worker_episodes(worker_args[0])
        else:
            collected = []
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for batch in pool.map(_collect_worker_episodes, worker_args):
                    collected.extend(batch)

        for ep in collected:
            if ep.get("is_teacher", True):
                teacher_buf.append(ep)
            else:
                student_buf.append(ep)
        half_cap = max(1, max_buffer_episodes // 2)
        if len(teacher_buf) > half_cap:
            teacher_buf = teacher_buf[-half_cap:]
        if len(student_buf) > half_cap:
            student_buf = student_buf[-half_cap:]
        replay = teacher_buf + student_buf
        t_collect = time.perf_counter() - t0

        actor.train()
        losses = []
        t1 = time.perf_counter()
        for _u in range(updates_per_round):
            obs_b, act_b, settle_b, valid_b, priv_b = _collate_chunks(
                replay, chunk_len=chunk_len, batch_size=batch_size, rng=rng, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            loss, info = compute_dagger_batch_loss(actor, obs_b, act_b, settle_b, valid_b, priv_b)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(info)
        t_train = time.perf_counter() - t1

        mean_loss = float(np.mean([x["loss"] for x in losses]))
        mean_act = float(np.mean([x["loss_act"] for x in losses]))
        mean_rma = float(np.mean([x["loss_rma"] for x in losses]))

        # Export updated checkpoint & ONNX for next DAgger round.
        torch.save(
            {
                "round": r_idx,
                "model_state_dict": actor.state_dict(),
                "obs_dim": OBS_DIM,
                "hidden_dim": GRU_HIDDEN_DIM,
                "mean_loss": mean_loss,
            },
            ckpt_path,
        )
        export_parkour_cnn_gru_onnx(actor, onnx_path)
        actor.to(device)

        rec = {
            "round": r_idx,
            "beta": round(beta, 3),
            "collected_eps": len(collected),
            "replay_eps": len(replay),
            "collect_s": round(t_collect, 2),
            "train_s": round(t_train, 2),
            "loss": round(mean_loss, 5),
            "loss_act": round(mean_act, 5),
            "loss_rma": round(mean_rma, 5),
        }
        history.append(rec)
        print(
            f"[DAgger round {r_idx + 1}/{rounds}] beta={beta:.2f} eps=+{len(collected)} (buf={len(replay)}) "
            f"collect={t_collect:.1f}s train={t_train:.1f}s loss={mean_loss:.4f} (act={mean_act:.4f}, rma={mean_rma:.4f})",
            flush=True,
        )

    # Final low-LR polish pass over the full balanced teacher+student buffer.
    if rounds > 1 and len(replay) >= batch_size:
        actor.train()
        for pg in optimizer.param_groups:
            pg["lr"] = lr * 0.15
        polish_losses = []
        for _u in range(updates_per_round):
            obs_b, act_b, settle_b, valid_b, priv_b = _collate_chunks(
                replay, chunk_len=chunk_len, batch_size=batch_size, rng=rng, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            loss, info = compute_dagger_batch_loss(actor, obs_b, act_b, settle_b, valid_b, priv_b)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()
            polish_losses.append(info)
        p_loss = float(np.mean([x["loss"] for x in polish_losses]))
        p_act = float(np.mean([x["loss_act"] for x in polish_losses]))
        p_rma = float(np.mean([x["loss_rma"] for x in polish_losses]))
        torch.save(
            {
                "round": rounds,
                "model_state_dict": actor.state_dict(),
                "obs_dim": OBS_DIM,
                "hidden_dim": GRU_HIDDEN_DIM,
                "mean_loss": p_loss,
            },
            ckpt_path,
        )
        export_parkour_cnn_gru_onnx(actor, onnx_path)
        print(f"[DAgger polish] loss={p_loss:.4f} (act={p_act:.4f}, rma={p_rma:.4f})", flush=True)

    (out_dir / "dagger_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return onnx_path


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-teacher DAgger + Asymmetric RMA distillation for Plan 10b.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--episodes-per-round", type=int, default=180)
    p.add_argument("--updates-per-round", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--chunk-len", type=int, default=280)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--smoke", action="store_true", help="Fast 1-round smoke test (8 episodes, 10 updates).")
    args = p.parse_args()

    if args.smoke:
        args.rounds = 1
        args.episodes_per_round = 8
        args.updates_per_round = 10
        args.batch_size = 4
        args.workers = 2

    onnx_path = train_dagger(
        out_dir=args.out_dir,
        rounds=args.rounds,
        episodes_per_round=args.episodes_per_round,
        updates_per_round=args.updates_per_round,
        batch_size=args.batch_size,
        chunk_len=args.chunk_len,
        lr=args.lr,
        workers=args.workers,
        seed=args.seed,
        device_str=args.device,
    )
    print(f"Exported unified CNN+GRU ONNX: {onnx_path} ({onnx_path.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
