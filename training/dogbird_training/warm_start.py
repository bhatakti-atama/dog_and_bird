"""Warm start one training stage from another (Plan 2 Revision 1).

The vertical, distance and gap stages share the actor's and critic's inputs and outputs, so
MLP weights carry across stages. Observation normalizers and Adam optimizer state are reset
so stage-new observations (like gap_geometry or far-edge targets) do not inherit frozen zero
variance or stale adaptive learning rates.
"""

from __future__ import annotations

from pathlib import Path

import torch

_DEFAULT_LR = 1.0e-3
_DEFAULT_MIN_STD = 0.35


def _reset_normalizer(state_dict: dict) -> dict:
    out = dict(state_dict)
    if "obs_normalizer._mean" in out:
        out["obs_normalizer._mean"] = torch.zeros_like(out["obs_normalizer._mean"])
    if "obs_normalizer._var" in out:
        out["obs_normalizer._var"] = torch.ones_like(out["obs_normalizer._var"])
    if "obs_normalizer._std" in out:
        out["obs_normalizer._std"] = torch.ones_like(out["obs_normalizer._std"])
    if "obs_normalizer.count" in out:
        out["obs_normalizer.count"] = torch.zeros_like(out["obs_normalizer.count"])
    return out


def _sanitize_kept_normalizer(state_dict: dict, min_var: float = 1e-4, max_count: float = 100_000.0) -> dict:
    """Keep learned mean/std for active channels, but reset dead (zero-variance) channels to std=1.

    Prevents newly active channels (like Plan 5 height_uncertainty, which was all-0 in Plan 2)
    from dividing by eps and blowing up the policy's first layer on iteration 0.
    """
    out = dict(state_dict)
    if "obs_normalizer._var" in out and "obs_normalizer._std" in out:
        var = out["obs_normalizer._var"].clone()
        std = out["obs_normalizer._std"].clone()
        dead = var < min_var
        var[dead] = 1.0
        std[dead] = 1.0
        out["obs_normalizer._var"] = var
        out["obs_normalizer._std"] = std
    if "obs_normalizer.count" in out:
        out["obs_normalizer.count"] = torch.clamp(out["obs_normalizer.count"].clone(), max=max_count)
    return out


def make_init_checkpoint(
    src: Path,
    dst: Path,
    lr: float = _DEFAULT_LR,
    min_std: float = _DEFAULT_MIN_STD,
    keep_normalizer: bool = False,
) -> Path:
    data = torch.load(src, map_location="cpu", weights_only=False)
    for key in ("actor_state_dict", "critic_state_dict"):
        if key in data and isinstance(data[key], dict):
            if keep_normalizer:
                data[key] = _sanitize_kept_normalizer(data[key])
            else:
                data[key] = _reset_normalizer(data[key])
    if "actor_state_dict" in data and isinstance(data["actor_state_dict"], dict):
        actor_sd = dict(data["actor_state_dict"])
        if "distribution.std_param" in actor_sd:
            actor_sd["distribution.std_param"] = torch.clamp(actor_sd["distribution.std_param"], min=min_std)
        data["actor_state_dict"] = actor_sd
    if "optimizer_state_dict" in data and isinstance(data["optimizer_state_dict"], dict):
        opt = dict(data["optimizer_state_dict"])
        opt["state"] = {}
        opt["param_groups"] = [{**pg, "lr": lr} for pg in opt.get("param_groups", [])]
        data["optimizer_state_dict"] = opt
    data["iter"] = 0
    infos = dict(data.get("infos") or {})
    if "env_state" in infos:
        infos["env_state"] = {**infos["env_state"], "common_step_counter": 0}
    infos["init_checkpoint"] = str(src)
    data["infos"] = infos
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, dst)
    return dst
