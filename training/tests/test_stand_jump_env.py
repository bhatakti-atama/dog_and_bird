"""DogBird-GO2-StandJump: observations, hold-then-go command, landing target, terminations."""
import mujoco
import numpy as np
import pytest
import torch

from helpers import height_at

ACTOR_TERMS = [
    ("base_ang_vel", 3), ("projected_gravity", 3), ("jump_command", 4), ("joint_pos", 12),
    ("joint_vel", 12), ("actions", 12), ("height_grid", 275), ("height_uncertainty", 275),
]


def test_task_registered():
    import mjlab.tasks, src.tasks, dogbird_training.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks
    assert "DogBird-GO2-StandJump" in list_tasks()


def test_actor_obs_term_order():
    from dogbird_training.tasks.stand_jump import stand_jump_env_cfg
    cfg = stand_jump_env_cfg()
    assert list(cfg.observations["actor"].terms) == [name for name, _ in ACTOR_TERMS]


@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv
    from dogbird_training.tasks.stand_jump import stand_jump_env_cfg
    cfg = stand_jump_env_cfg()
    cfg.scene.num_envs = 16
    e = ManagerBasedRlEnv(cfg, device="cuda")
    e.reset()
    yield e
    e.close()


def _zero_action(env):
    return torch.zeros(env.action_space.shape, device="cuda")


@pytest.mark.gpu
def test_actor_obs_layout(env):
    om = env.observation_manager
    assert om.active_terms["actor"] == [name for name, _ in ACTOR_TERMS]
    assert [d[0] for d in om.group_obs_term_dim["actor"]] == [n for _, n in ACTOR_TERMS]
    assert om.group_obs_dim["actor"] == (596,)


@pytest.mark.gpu
def test_failure_sensor_geoms_match_rule(env):
    from dogbird_training.jump_rules import is_failure_contact_geom
    m = env.sim.mj_model
    names = {(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").removeprefix("robot/")
             for g in range(m.ngeom)}
    expected = {n for n in names if is_failure_contact_geom(n)}
    sensed = set(env.scene["failure_contact"].primary_names)
    assert sensed == expected and len(expected) >= 12


@pytest.mark.gpu
def test_env_steps_without_nan(env):
    env.reset()
    for _ in range(50):
        obs, rew, term, trunc, _ = env.step(_zero_action(env))
        assert torch.isfinite(obs["actor"]).all() and torch.isfinite(rew).all()


@pytest.mark.gpu
def test_go_flag_follows_hold_time(env):
    env.reset()
    term = env.command_manager.get_term("jump")
    hold = term.hold_time.clone()
    assert ((hold >= 0.2) & (hold <= 1.0)).all()
    for _ in range(60):  # 1.2 s at 50 Hz
        env.step(_zero_action(env))
        t = env.episode_length_buf.float() * env.step_dt
        alive = env.episode_length_buf > 0  # skip envs that just reset
        go = env.command_manager.get_command("jump")[:, 0]
        expect = (t >= term.hold_time).float()
        assert torch.equal(go[alive], expect[alive])


@pytest.mark.gpu
def test_landing_target_on_landing(env):
    env.reset()
    term = env.command_manager.get_term("jump")
    edge = term.far_edge_w
    target = term.target_w
    dx = (target[:, 0] - edge[:, 0]).cpu().numpy()
    assert (dx >= 0.35 - 1e-6).all() and (dx <= 0.55 + 1e-6).all()
    assert ((target[:, 1] - edge[:, 1]).abs() <= 0.10 + 1e-6).all()
    m = env.sim.mj_model
    for (x, y, _), z in zip(target.cpu().numpy(), edge[:, 2].cpu().numpy()):
        assert height_at(m, x, y) == pytest.approx(z, abs=1e-5)


@pytest.mark.gpu
def test_moving_before_go_terminates(env):
    env.reset()
    robot = env.scene["robot"]
    pose = torch.cat([robot.data.root_link_pos_w, robot.data.root_link_quat_w], dim=-1).clone()
    pose[0, 0] += 0.2
    robot.write_root_link_pose_to_sim(pose[:1], env_ids=torch.tensor([0], device="cuda"))
    env.step(_zero_action(env))
    assert bool(env.termination_manager.get_term("moved_before_go")[0])


@pytest.mark.gpu
def test_belly_contact_terminates(env):
    env.reset()
    robot = env.scene["robot"]
    pose = torch.cat([robot.data.root_link_pos_w, robot.data.root_link_quat_w], dim=-1).clone()
    pose[0, 2] = 0.12  # base 12 cm above the take-off top: the trunk rests on it
    robot.write_root_link_pose_to_sim(pose[:1], env_ids=torch.tensor([0], device="cuda"))
    hit = False
    for _ in range(10):
        env.step(_zero_action(env))
        hit |= bool(env.termination_manager.get_term("failure_contact")[0])
    assert hit


@pytest.mark.gpu
def test_height_grid_sees_both_edges(env):
    env.reset()
    term = env.command_manager.get_term("jump")
    hit_z = env.scene["jump_scan"].data.hit_pos_w[..., 2].cpu().numpy()
    drops = (-term.far_edge_w[:, 2]).cpu().numpy()
    for z, drop in zip(hit_z, drops):
        assert np.isclose(z, 0.0, atol=1e-4).any()     # take-off top
        assert np.isclose(z, -2.0, atol=1e-4).any()    # pit floor
        assert np.isclose(z, -drop, atol=1e-4).any()   # landing


@pytest.mark.gpu
def test_uncertainty_is_zero(env):
    obs, _ = env.reset()
    assert torch.count_nonzero(obs["actor"][:, -275:]) == 0


@pytest.mark.gpu
def test_standing_on_landing_after_go_counts_as_landed(env):
    """A Dog standing on the landing, past the far edge, after go, must register a landing."""
    env.reset()
    term = env.command_manager.get_term("jump")
    robot = env.scene["robot"]
    term.hold_time[:] = 0.0  # go at once: no zero-action creep resets during a hold
    for _ in range(3):
        env.step(_zero_action(env))
    ids = torch.arange(env.num_envs, device="cuda")
    pose = torch.cat([robot.data.root_link_pos_w, robot.data.root_link_quat_w], dim=-1).clone()
    pose[:, 0] = term.target_w[:, 0]
    pose[:, 1] = term.target_w[:, 1]
    pose[:, 2] = term.far_edge_w[:, 2] + 0.33
    pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, torch.zeros_like(robot.data.default_joint_pos), env_ids=ids)
    valid = term.go > 0  # zero-action envs that crept and reset during the hold are skipped
    landed = torch.zeros(env.num_envs, dtype=torch.bool, device="cuda")
    for _ in range(25):
        env.step(_zero_action(env))
        landed |= term.landed
        # Zero-action robots can sag onto a knee ~0.5 s after touchdown; that happens after the
        # landing registers, so a robot is valid if it is still alive when it lands.
        valid &= landed | (env.episode_length_buf > 0)
    assert valid.sum() >= 12
    assert landed[valid].all(), (landed, valid)
