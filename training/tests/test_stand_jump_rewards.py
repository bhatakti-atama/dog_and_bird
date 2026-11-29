"""Stand-jump rewards and the gap curriculum."""
import pytest
import torch


def test_curriculum_moves_up_on_success_down_on_failure():
    from dogbird_training.tasks.jump_mdp import jump_level_moves
    up, down = jump_level_moves(torch.tensor([True, False, True]))
    assert up.tolist() == [True, False, True]
    assert down.tolist() == [False, True, False]


@pytest.mark.gpu
def test_rewards_finite():
    from mjlab.envs import ManagerBasedRlEnv
    from dogbird_training.tasks.stand_jump import stand_jump_env_cfg
    cfg = stand_jump_env_cfg(); cfg.scene.num_envs = 16
    env = ManagerBasedRlEnv(cfg, device="cuda"); env.reset()
    expected = {
        "alive", "hold_still", "settle", "stand_pose",
        "post_land_target", "best_progress", "air_progress", "landed", "at_target", "success_bonus",
        "upright", "body_ang_vel", "is_terminated", "action_rate_l2", "joint_acc_l2",
        "joint_pos_limits", "torque_l2",
    }
    assert set(env.reward_manager.active_terms) == expected
    assert "terrain_levels" in env.curriculum_manager.active_terms
    try:
        for _ in range(50):
            a = 2 * torch.rand(env.action_space.shape, device="cuda") - 1
            _, rew, _, _, _ = env.step(a)
            assert torch.isfinite(rew).all()
    finally:
        env.close()


def test_flight_kernel_needs_all_feet_up_after_go_before_landing():
    from dogbird_training.tasks.jump_mdp import flight_kernel
    contact = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    go = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0])
    landed = torch.tensor([False, False, False, True, False])
    speed = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0])  # toward the target
    assert flight_kernel(contact, go, landed, speed).tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]


def test_flight_in_place_earns_nothing():
    from dogbird_training.tasks.jump_mdp import flight_kernel
    up = torch.zeros(1, 4)
    one, no = torch.ones(1), torch.zeros(1, dtype=torch.bool)
    assert flight_kernel(up, one, no, torch.zeros(1)).item() == 0.0
    assert flight_kernel(up, one, no, torch.tensor([0.8])).item() == pytest.approx(0.8)


def test_jump_action_scale():
    from dogbird_training.tasks.stand_jump import stand_jump_env_cfg
    assert stand_jump_env_cfg().actions["joint_pos"].scale == 0.5


def test_stand_jump_clips_actions():
    from dogbird_training.tasks.stand_jump import stand_jump_rl_cfg
    rl = stand_jump_rl_cfg()
    assert rl.clip_actions is not None and 0 < rl.clip_actions <= 10.0
    assert rl.algorithm.entropy_coef <= 0.005


def test_post_landing_stability_rewards():
    from types import SimpleNamespace
    from dogbird_training.tasks.jump_mdp import (
        hip_neutral, leg_symmetry_kernel, post_land_target, stand_pose, stand_pose_kernel,
    )
    n = 3
    data = SimpleNamespace(
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.3], [0.5, 0.0, 0.3], [0.0, 0.0, 0.3]]),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
        joint_pos=torch.tensor([[0.0] * 12, [1.0] * 12, [0.0] * 12]),
        default_joint_pos=torch.zeros(n, 12),
    )
    feet_found = torch.tensor([[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1]])
    term = SimpleNamespace(
        robot=SimpleNamespace(data=data),
        target_w=torch.zeros(n, 3),
        landed=torch.tensor([True, True, False]),
        go=torch.tensor([1.0, 1.0, 1.0]),
        cfg=SimpleNamespace(feet_contact_sensor="feet_ground_contact"),
    )
    env = SimpleNamespace(
        num_envs=n,
        command_manager=SimpleNamespace(get_term=lambda _: term),
        scene={"feet_ground_contact": SimpleNamespace(data=SimpleNamespace(found=feet_found))},
    )
    sp = stand_pose(env, "jump")
    assert sp.tolist() == pytest.approx([1.0, 0.0, 0.0])
    # Also rewards default stand pose while waiting before go=1.
    term.go = torch.tensor([1.0, 1.0, 0.0])
    assert stand_pose(env, "jump").tolist() == pytest.approx([1.0, 0.0, 1.0])

    plt = post_land_target(env, "jump")
    assert plt[0].item() == pytest.approx(1.0)
    assert 0.0 < plt[1].item() < 0.5
    assert plt[2].item() == 0.0

    # Mirrored left-right Go2 pose scores 1.0; asymmetrical hip/thigh scores low.
    sym_pose = torch.tensor([-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8])
    asym_pose = torch.tensor([-0.5, 1.8, -1.8, 0.1, 0.5, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8])
    assert leg_symmetry_kernel(torch.stack([sym_pose, asym_pose])).tolist() == pytest.approx([1.0, 0.327], abs=0.01)

    # Leaves slack for uneven rough-surface foot placement (~0.15 rad) while penalizing splayed squats (~0.6 rad).
    rough_fit = stand_pose_kernel(torch.full((1, 12), 0.15), torch.zeros(1, 12), torch.tensor([True])).item()
    splayed = stand_pose_kernel(torch.full((1, 12), 0.60), torch.zeros(1, 12), torch.tensor([True])).item()
    assert rough_fit > 0.70 and splayed < 0.35

    hn = hip_neutral(env, "jump")
    assert hn[0].item() == pytest.approx(1.0)
    assert hn[1].item() < 0.1


def test_hold_still_allows_joint_compensation():
    from types import SimpleNamespace
    from dogbird_training.tasks.jump_mdp import hold_still
    data = SimpleNamespace(
        root_link_lin_vel_w=torch.zeros(2, 3),
        root_link_ang_vel_w=torch.zeros(2, 3),
        joint_pos=torch.tensor([[0.2] * 12, [0.2] * 12]),
        default_joint_pos=torch.zeros(2, 12),
    )
    term = SimpleNamespace(robot=SimpleNamespace(data=data), go=torch.tensor([0.0, 1.0]))
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: term))
    assert hold_still(env, "jump").tolist() == [0.0, 0.0]
    data.root_link_lin_vel_w[0, 0] = 0.5
    assert hold_still(env, "jump").tolist() == pytest.approx([0.25, 0.0])


def test_at_target_requires_feet_down_and_low_ang_vel():
    from types import SimpleNamespace
    from dogbird_training.tasks.jump_mdp import at_target
    n = 4
    data = SimpleNamespace(
        root_link_pos_w=torch.zeros(n, 3),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * n),
        root_link_lin_vel_w=torch.zeros(n, 3),
        root_link_ang_vel_w=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [0.0, 0.0, 0.0]]),
    )
    feet_found = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 1], [1, 1, 1, 1], [1, 1, 1, 1]])
    term = SimpleNamespace(
        robot=SimpleNamespace(data=data),
        target_w=torch.zeros(n, 3),
        landed=torch.tensor([True, True, True, False]),
        cfg=SimpleNamespace(feet_contact_sensor="feet_ground_contact"),
    )
    env = SimpleNamespace(
        num_envs=n,
        command_manager=SimpleNamespace(get_term=lambda _: term),
        scene={"feet_ground_contact": SimpleNamespace(data=SimpleNamespace(found=feet_found))},
    )
    assert at_target(env, "jump").tolist() == [1.0, 0.0, 0.0, 0.0]
