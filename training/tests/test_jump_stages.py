"""Staged jump training (Plan 2 Revision 1): vertical and distance jumps on flat ground, then the gap."""
import mujoco
import numpy as np
import pytest
import torch

from helpers import height_at

STAGES = ("DogBird-GO2-JumpVertical", "DogBird-GO2-JumpDistance", "DogBird-GO2-StandJump")
SHARED_REWARDS = {
    "alive", "hold_still", "settle", "stand_pose",
    "post_land_target", "landed", "at_target", "success_bonus", "upright", "body_ang_vel",
    "is_terminated", "action_rate_l2", "joint_acc_l2", "joint_pos_limits", "torque_l2",
}


# --- flat terrain ----------------------------------------------------------------------

def test_flat_jump_terrain_is_one_flat_box():
    from dogbird_training.terrains import FlatJumpTerrainCfg
    cfg = FlatJumpTerrainCfg(virtual_gap_range=(0.0, 1.5))
    for difficulty, w in ((0.0, 0.0), (0.5, 0.75), (1.0, 1.5)):
        spec = mujoco.MjSpec(); spec.worldbody.add_body(name="terrain")
        out = cfg.function(difficulty, spec, np.random.default_rng(0))
        m = spec.compile()
        assert len(out.geometries) == 1
        np.testing.assert_allclose(out.origin, [cfg.takeoff_length - 0.5, cfg.size[1] / 2, 0.0])
        np.testing.assert_allclose(out.flat_patches["far_edge"][0],
                                   [cfg.takeoff_length + w, cfg.size[1] / 2, 0.0])
        for x in (0.05, cfg.takeoff_length + w, cfg.size[0] - 0.05):
            assert height_at(m, x, cfg.size[1] / 2) == pytest.approx(0.0, abs=1e-6)
    assert "far_edge" in (cfg.flat_patch_sampling or {})


# --- reward kernels ----------------------------------------------------------------------

def test_air_height_kernel():
    from dogbird_training.tasks.jump_mdp import air_height_kernel
    rise = torch.tensor([0.3, 0.3, 0.3, 0.3, -0.1])
    airborne = torch.tensor([True, False, True, True, True])
    go = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0])
    landed = torch.tensor([False, False, False, True, False])
    assert air_height_kernel(rise, airborne, go, landed).tolist() == pytest.approx([0.3, 0, 0, 0, 0])


# --- the three tasks ---------------------------------------------------------------------

def test_stage_tasks_registered():
    import mjlab.tasks, src.tasks, dogbird_training.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks
    assert set(STAGES) <= set(list_tasks())


def test_stages_share_observations_and_actions():
    from dogbird_training.tasks.stand_jump import (
        jump_distance_env_cfg, jump_vertical_env_cfg, stand_jump_env_cfg)
    cfgs = [f() for f in (jump_vertical_env_cfg, jump_distance_env_cfg, stand_jump_env_cfg)]
    names = [list(c.observations["actor"].terms) for c in cfgs]
    assert names[0] == names[1] == names[2]
    assert all(c.actions["joint_pos"].scale == 0.5 for c in cfgs)


def test_stage_reward_sets():
    from dogbird_training.tasks.stand_jump import (
        jump_distance_env_cfg, jump_vertical_env_cfg, stand_jump_env_cfg)
    # Vertical: the landing bonus scales with the jump's height (a fixed bonus was farmed by 3 mm hops).
    assert set(jump_vertical_env_cfg().rewards) == (SHARED_REWARDS - {"landed"}) | {"air_height", "landed_height"}
    forward = SHARED_REWARDS | {"best_progress", "air_progress"}
    assert set(jump_distance_env_cfg().rewards) == forward
    assert set(stand_jump_env_cfg().rewards) == forward  # high-water-mark progress (un-farmable)


def test_stage_command_modes():
    from dogbird_training.tasks.stand_jump import (
        jump_distance_env_cfg, jump_vertical_env_cfg, stand_jump_env_cfg)
    v, d, g = (f().commands["jump"] for f in (jump_vertical_env_cfg, jump_distance_env_cfg, stand_jump_env_cfg))
    assert (v.target_mode, v.require_flight, v.min_flight_rise) == ("spawn", True, 0.05)
    assert (d.target_mode, d.require_flight, d.min_flight_rise) == ("far_edge", True, 0.05)
    assert (g.target_mode, g.require_flight) == ("far_edge", False)


@pytest.fixture(scope="module")
def vertical_env():
    from mjlab.envs import ManagerBasedRlEnv
    from dogbird_training.tasks.stand_jump import jump_vertical_env_cfg
    cfg = jump_vertical_env_cfg()
    cfg.scene.num_envs = 16
    cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
    e = ManagerBasedRlEnv(cfg, device="cuda")
    e.reset()
    yield e
    e.close()


def _zeros(env):
    return torch.zeros(env.action_space.shape, device="cuda")


@pytest.mark.gpu
def test_vertical_target_is_the_start(vertical_env):
    env = vertical_env
    env.reset()
    env.step(_zeros(env))
    term = env.command_manager.get_term("jump")
    torch.testing.assert_close(term.target_w[:, :2], term.spawn_pos_w[:, :2])


@pytest.mark.gpu
def test_standing_after_go_is_not_a_landing(vertical_env):
    env = vertical_env
    env.reset()
    term = env.command_manager.get_term("jump")
    for _ in range(80):
        env.step(_zeros(env))
        assert not term.landed.any()


@pytest.mark.gpu
def test_drop_from_the_air_after_go_lands_and_records_height(vertical_env):
    env = vertical_env
    env.reset()
    term = env.command_manager.get_term("jump")
    robot = env.scene["robot"]
    for _ in range(55):  # past every hold time
        env.step(_zeros(env))
    ids = torch.arange(env.num_envs, device="cuda")
    pose = torch.cat([robot.data.root_link_pos_w, robot.data.root_link_quat_w], dim=-1).clone()
    pose[:, 2] = term.spawn_pos_w[:, 2] + 0.30
    pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos,
                                   torch.zeros_like(robot.data.default_joint_pos), env_ids=ids)
    landed = torch.zeros(env.num_envs, dtype=torch.bool, device="cuda")
    for _ in range(40):
        env.step(_zeros(env))
        landed |= term.landed
    assert landed.all()
    assert (term.peak_height >= 0.25).all()


def _lift_after_go(env, rise):
    term = env.command_manager.get_term("jump")
    robot = env.scene["robot"]
    env.reset()
    term.hold_time[:] = 0.0
    for _ in range(3):
        env.step(_zeros(env))
    ids = torch.arange(env.num_envs, device="cuda")
    pose = torch.cat([robot.data.root_link_pos_w, robot.data.root_link_quat_w], dim=-1).clone()
    pose[:, 2] = term.spawn_pos_w[:, 2] + rise
    pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos,
                                   torch.zeros_like(robot.data.default_joint_pos), env_ids=ids)
    landed = torch.zeros(env.num_envs, dtype=torch.bool, device="cuda")
    for _ in range(30):
        env.step(_zeros(env))
        landed |= term.landed
    return landed


@pytest.mark.gpu
def test_tiny_hop_is_not_a_landing(vertical_env):
    assert not _lift_after_go(vertical_env, 0.02).any()


@pytest.mark.gpu
def test_brief_bounce_after_landing_can_still_succeed_once_settled(vertical_env):
    """A brief single-step bounce after touchdown must not latch permanent failure if it settles for 2 s."""
    env = vertical_env
    term = env.command_manager.get_term("jump")
    robot = env.scene["robot"]
    assert _lift_after_go(env, 0.15).all()
    assert term.landed.all()
    # Nudge the base up briefly ~0.6 s after touchdown so feet lift, then let it settle for > 2.0 s.
    for _ in range(30):
        env.step(_zeros(env))
    ids = torch.arange(env.num_envs, device="cuda")
    pose = torch.cat([robot.data.root_link_pos_w, robot.data.root_link_quat_w], dim=-1).clone()
    pose[:, :2] = term.target_w[:, :2]
    pose[:, 2] += 0.06
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    for _ in range(150):
        env.step(_zeros(env))
    assert not term.failed.any()
    assert term.succeeded.all()


def test_landed_height_kernel():
    from dogbird_training.tasks.jump_mdp import landed_height_kernel
    just = torch.tensor([True, True, False])
    peak = torch.tensor([0.30, 0.003, 0.30])
    assert landed_height_kernel(just, peak).tolist() == pytest.approx([0.30, 0.003, 0.0])


def test_stability_needs_stillness_after_the_settle_time():
    """Stable = upright throughout; after SETTLE_TIME_S also all feet down and the base slow.

    vertical_v2 passed its 2 s window while hopping in place, because only uprightness was checked.
    """
    from dogbird_training.jump_rules import SETTLE_TIME_S, STILL_SPEED_MAX
    from dogbird_training.tasks.jump_mdp import stability_violation
    up, down = torch.tensor([True]), torch.tensor([True])
    fast, slow = torch.tensor([1.0]), torch.tensor([0.1])
    early, late = torch.tensor([SETTLE_TIME_S - 0.1]), torch.tensor([SETTLE_TIME_S + 0.1])
    assert not stability_violation(up, down, fast, early)                 # absorbing the impact
    assert stability_violation(up, down, fast, late)                      # still moving: hopping
    assert stability_violation(up, torch.tensor([False]), slow, late)     # a foot in the air
    assert stability_violation(torch.tensor([False]), down, slow, early)  # tipped over, any time
    assert not stability_violation(up, down, slow, late)                  # standing still
    assert STILL_SPEED_MAX == 0.3 and SETTLE_TIME_S == 0.5


def test_settle_kernel_is_bounded_and_positive():
    """A penalty here (vertical_v3) made dying early pay; stillness must be a bounded reward."""
    from dogbird_training.tasks.jump_mdp import settle_kernel
    landed = torch.tensor([True, True, True, False])
    lin = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [3.0, 0.0, 2.0], [0.0, 0.0, 0.0]])
    ang = torch.zeros(4, 3)
    r = settle_kernel(lin, ang, landed)
    assert r[0] == pytest.approx(1.0) and 0.0 < r[1] < 1.0 and 0.0 <= r[2] < 1e-3 and r[3] == 0.0
    # Multi-scale settle must still give meaningful gradient at typical landing speeds (~1 m/s).
    mid = settle_kernel(torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[0.0, 2.0, 0.0]]), torch.tensor([True]))
    assert mid.item() > 0.05
