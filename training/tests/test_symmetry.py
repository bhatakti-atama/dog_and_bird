"""Tests for left-right mirror symmetry augmentation in stand-jump tasks."""

import pytest
import torch
from tensordict import TensorDict


def test_mirror_grid_flips_y_and_preserves_x():
    from mjlab.sensor import GridPatternCfg
    from dogbird_training.tasks.symmetry import mirror_grid

    offsets, _ = GridPatternCfg(size=(2.4, 1.0), resolution=0.1).generate_rays(None, "cpu")
    x, y = offsets[:, 0], offsets[:, 1]
    assert torch.allclose(mirror_grid(x), x, atol=1e-6)
    assert torch.allclose(mirror_grid(y), -y, atol=1e-6)


def test_mirror_obs_and_actions_are_involutions():
    from dogbird_training.tasks.symmetry import (
        mirror_actor_obs,
        mirror_critic_obs,
        mirror_joints,
        stand_jump_symmetry,
    )

    torch.manual_seed(0)
    actor = torch.randn(4, 596)
    critic = torch.randn(4, 605)
    critic[:, :596] = actor
    actions = torch.randn(4, 12)

    assert torch.allclose(mirror_joints(mirror_joints(actions)), actions)
    assert torch.allclose(mirror_actor_obs(mirror_actor_obs(actor)), actor)
    assert torch.allclose(mirror_critic_obs(mirror_critic_obs(critic)), critic)

    # Check specific sign flips & swaps
    m_act = mirror_actor_obs(actor)
    assert torch.allclose(m_act[:, 0], -actor[:, 0])   # wx
    assert torch.allclose(m_act[:, 1], actor[:, 1])    # wy
    assert torch.allclose(m_act[:, 2], -actor[:, 2])   # wz
    assert torch.allclose(m_act[:, 4], -actor[:, 4])   # gy
    assert torch.allclose(m_act[:, 6], actor[:, 6])    # go
    assert torch.allclose(m_act[:, 7], actor[:, 7])    # target_x_b
    assert torch.allclose(m_act[:, 8], -actor[:, 8])   # target_y_b
    assert torch.allclose(m_act[:, 9], -actor[:, 9])   # target_yaw_b
    # FL hip (idx 10) <-> -FR hip (idx 13)
    assert torch.allclose(m_act[:, 10], -actor[:, 13])
    assert torch.allclose(m_act[:, 13], -actor[:, 10])
    # FL thigh (idx 11) <-> +FR thigh (idx 14)
    assert torch.allclose(m_act[:, 11], actor[:, 14])

    m_cri = mirror_critic_obs(critic)
    assert torch.allclose(m_cri[:, 597], -critic[:, 597])  # vy
    assert torch.allclose(m_cri[:, 599], critic[:, 600])   # FL <-> FR foot contact
    assert torch.allclose(m_cri[:, 603:605], critic[:, 603:605])  # gap_geometry unchanged

    td = TensorDict({"actor": actor, "critic": critic}, batch_size=[4])
    obs_aug, act_aug = stand_jump_symmetry(env=None, obs=td, actions=actions)
    assert obs_aug.batch_size == torch.Size([8])
    assert act_aug.shape == (8, 12)
    assert torch.allclose(obs_aug["actor"][:4], actor)
    assert torch.allclose(obs_aug["actor"][4:], m_act)
    assert torch.allclose(act_aug[:4], actions)
    assert torch.allclose(act_aug[4:], mirror_joints(actions))

    # Also handles obs=None or actions=None as called by rsl_rl.extensions.symmetry.Symmetry
    obs_only, none_act = stand_jump_symmetry(env=None, obs=td, actions=None)
    assert obs_only.batch_size == torch.Size([8]) and none_act is None
    none_obs, act_only = stand_jump_symmetry(env=None, obs=None, actions=actions)
    assert none_obs is None and act_only.shape == (8, 12)


def test_rl_cfg_symmetry_resolves_in_rsl_rl():
    from rsl_rl.utils import resolve_callable
    from dogbird_training.tasks.stand_jump import stand_jump_rl_cfg
    from dogbird_training.tasks.symmetry import stand_jump_symmetry

    rl = stand_jump_rl_cfg()
    scfg = rl.algorithm.symmetry_cfg
    assert scfg is not None
    assert scfg["use_data_augmentation"] is True
    assert scfg["use_mirror_loss"] is True
    assert resolve_callable(scfg["data_augmentation_func"]) is stand_jump_symmetry
