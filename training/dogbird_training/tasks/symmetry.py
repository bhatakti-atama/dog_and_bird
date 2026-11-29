"""Left-right mirror symmetry augmentation for the stand-jump tasks (rsl_rl.extensions.symmetry).

Replaces reward-based symmetry penalties (which created a grounded local optimum) with exact
left-right data augmentation and mirror loss during PPO updates.

Actor observation layout (596):
  0:3     base_ang_vel        [wx, wy, wz]          -> [-wx, +wy, -wz]
  3:6     projected_gravity   [gx, gy, gz]          -> [+gx, -gy, +gz]
  6:10    jump_command        [go, x_b, y_b, yaw_b] -> [+go, +x_b, -y_b, -yaw_b]
  10:22   joint_pos           (FL, FR, RL, RR) x 3  -> swap L<->R, negate hip
  22:34   joint_vel           (FL, FR, RL, RR) x 3  -> swap L<->R, negate hip
  34:46   actions             (FL, FR, RL, RR) x 3  -> swap L<->R, negate hip
  46:321  height_grid         11 (y) x 25 (x)       -> flip y axis
  321:596 height_uncertainty  11 (y) x 25 (x)       -> flip y axis

Critic extra terms (596:605):
  596:599 base_lin_vel        [vx, vy, vz]          -> [+vx, -vy, +vz]
  599:603 foot_contact        [FL, FR, RL, RR]      -> [FR, FL, RR, RL]
  603:605 gap_geometry        [gap_width, drop]     -> unchanged
"""

from __future__ import annotations

import torch

_JOINT_SWAP = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
_JOINT_SIGN = (-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0)
_FOOT_SWAP = (1, 0, 3, 2)
_GRID_NY = 11
_GRID_NX = 25
_GRID_SIZE = _GRID_NY * _GRID_NX


def mirror_joints(x: torch.Tensor) -> torch.Tensor:
    """Mirror a (..., 12) joint or action tensor across the Go2 sagittal plane."""
    sign = x.new_tensor(_JOINT_SIGN)
    return x[..., _JOINT_SWAP] * sign


def mirror_grid(g: torch.Tensor) -> torch.Tensor:
    """Flip the y-axis of a flattened (..., 275) GridPatternCfg(size=(2.4, 1.0), res=0.1) tensor."""
    *lead, n = g.shape
    assert n == _GRID_SIZE, f"expected {_GRID_SIZE} grid rays, got {n}"
    return g.reshape(*lead, _GRID_NY, _GRID_NX).flip(-2).reshape(*lead, n)


def mirror_actor_obs(obs: torch.Tensor) -> torch.Tensor:
    """Mirror a (..., 596) actor observation tensor across the Go2 sagittal plane."""
    out = obs.clone()
    # base_ang_vel: [-wx, +wy, -wz]
    out[..., 0] = -obs[..., 0]
    out[..., 2] = -obs[..., 2]
    # projected_gravity: [+gx, -gy, +gz]
    out[..., 4] = -obs[..., 4]
    # jump_command: [+go, +x_b, -y_b, -yaw_b]
    out[..., 8] = -obs[..., 8]
    out[..., 9] = -obs[..., 9]
    # joint_pos, joint_vel, actions
    out[..., 10:22] = mirror_joints(obs[..., 10:22])
    out[..., 22:34] = mirror_joints(obs[..., 22:34])
    out[..., 34:46] = mirror_joints(obs[..., 34:46])
    # height_grid and height_uncertainty
    out[..., 46:321] = mirror_grid(obs[..., 46:321])
    out[..., 321:596] = mirror_grid(obs[..., 321:596])
    return out


def mirror_critic_obs(obs: torch.Tensor) -> torch.Tensor:
    """Mirror a (..., 605) critic observation tensor across the Go2 sagittal plane."""
    out = obs.clone()
    out[..., :596] = mirror_actor_obs(obs[..., :596])
    # base_lin_vel: [+vx, -vy, +vz]
    out[..., 597] = -obs[..., 597]
    # foot_contact: [FL, FR, RL, RR] -> [FR, FL, RR, RL]
    out[..., 599:603] = obs[..., 599:603][..., _FOOT_SWAP]
    # gap_geometry (603:605) is symmetric
    return out


def stand_jump_symmetry(
    env,
    obs=None,
    actions: torch.Tensor | None = None,
):
    """RSL-RL Symmetry data_augmentation_func for all three DogBird stand-jump stages."""
    del env
    obs_aug = None
    if obs is not None:
        mirrored = obs.clone()
        if "actor" in mirrored.keys():
            mirrored["actor"] = mirror_actor_obs(obs["actor"])
        if "critic" in mirrored.keys():
            mirrored["critic"] = mirror_critic_obs(obs["critic"])
        obs_aug = torch.cat([obs, mirrored], dim=0)

    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat([actions, mirror_joints(actions)], dim=0)

    return obs_aug, actions_aug
