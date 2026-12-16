"""MDP terms for the stand-jump task: the hold-then-go jump command, observations, terminations.

The jump command is the task's state machine. On reset it samples a hold time and a world
landing target past the gap's far edge. Its vector is [go, target_x_b, target_y_b, target_yaw_b]:
go is 0 until the hold time has passed and 1 after, and the target is expressed in the base's
yaw frame, recomputed from the current base pose every time it is read.

It also tracks the spec's jump-success conditions (dogbird_training.jump_rules) as the
episode metric `jump_success`: the Dog lands (all four feet in contact past the far edge),
stays upright and over the landing for STABLE_TIME_S, and then has its base within
TARGET_TOLERANCE_M of the target. Trunk or knee contact ends the episode (failure_contact),
so a successful episode never had one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import wrap_to_pi

from dogbird_training.jump_rules import (
    SETTLE_TIME_S,
    STABLE_TIME_S,
    STILL_SPEED_MAX,
    TARGET_TOLERANCE_M,
    UPRIGHT_MIN,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

FOOT_SITES = ("FL", "FR", "RL", "RR")


def stability_violation(
    upright: torch.Tensor, feet_down: torch.Tensor, speed: torch.Tensor, since_landing: torch.Tensor
) -> torch.Tensor:
    """True where the Dog breaks "stable after landing": tipped over at any time, or, once the
    impact has been absorbed (SETTLE_TIME_S), a foot in the air or the base still moving."""
    settled = since_landing >= SETTLE_TIME_S
    return ~upright | (settled & (~feet_down | (speed >= STILL_SPEED_MAX)))


@dataclass(kw_only=True)
class JumpCommandCfg(CommandTermCfg):
    entity_name: str = "robot"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # once per episode
    hold_time_range: tuple[float, float] = (0.2, 1.0)
    target_past_edge_range: tuple[float, float] = (0.35, 0.55)
    target_lateral_range: tuple[float, float] = (-0.10, 0.10)
    target_yaw_range: tuple[float, float] = (-0.1, 0.1)
    feet_contact_sensor: str = "feet_ground_contact"
    takeoff_length: float = 3.0
    """Sub-terrain geometry (GapDropTerrainCfg), for the near edge and the bounds."""
    subterrain_size: tuple[float, float] = (8.0, 4.0)
    spawn_before_edge: float = 0.5
    target_mode: Literal["far_edge", "spawn"] = "far_edge"
    """"far_edge": the target lies past the (real or virtual) far edge. "spawn": the target is
    the start point, for the vertical jump."""
    require_flight: bool = False
    """A landing counts only after a flight phase (all four feet off the ground after go).
    True on flat ground, where walking would otherwise count."""
    min_flight_rise: float = 0.0
    """With require_flight: the base must also have risen at least this far above its start
    before touchdown. A brief loss of foot contact (a 3 mm "hop") is not a jump."""
    track_failure_contact: bool = False
    """Track trunk/knee contact inside jump_success when failure_contact is not a hard termination."""

    def build(self, env: ManagerBasedRlEnv) -> JumpCommand:
        return JumpCommand(self, env)


class JumpCommand(CommandTerm):
    cfg: JumpCommandCfg

    def __init__(self, cfg: JumpCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.entity_name]
        self.foot_site_ids, _ = self.robot.find_sites(FOOT_SITES, preserve_order=True)
        n, dev = self.num_envs, self.device
        self.hold_time = torch.zeros(n, device=dev)
        self.target_w = torch.zeros(n, 3, device=dev)
        self.target_yaw_w = torch.zeros(n, device=dev)
        self.far_edge_w = torch.zeros(n, 3, device=dev)
        self.spawn_pos_w = torch.zeros(n, 3, device=dev)
        self._need_spawn = torch.ones(n, dtype=torch.bool, device=dev)
        self.landed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.landed_time = torch.zeros(n, device=dev)
        self.stable_since = torch.zeros(n, device=dev)
        self.failed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.succeeded = torch.zeros(n, dtype=torch.bool, device=dev)
        self.just_landed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.just_succeeded = torch.zeros(n, dtype=torch.bool, device=dev)
        self.was_airborne = torch.zeros(n, dtype=torch.bool, device=dev)
        self.airborne = torch.zeros(n, dtype=torch.bool, device=dev)
        self.peak_height = torch.zeros(n, device=dev)
        """Highest base rise above the start pose this episode (m)."""
        self.best_dist = torch.full((n,), float("inf"), device=dev)
        """Closest horizontal distance to target_w reached so far this episode (m)."""
        self.progress_delta = torch.zeros(n, device=dev)
        """New reduction in best_dist on this step (m >= 0), after go and before landing."""
        self.had_failure_contact = torch.zeros(n, dtype=torch.bool, device=dev)
        """True if any trunk/knee contact occurred this episode (keeps jump_success strict even in soft-contact training)."""
        self.freeze_dz = torch.zeros(n, device=dev)
        """Per-episode static vertical freeze-offset (m) for calibrated fused-map synthesis."""
        self.freeze_dx_u = torch.full((n,), 0.5, device=dev)
        """Per-episode uniform [0, 1] draw for longitudinal height-map edge-shift DR."""
        self.metrics["jump_success"] = torch.zeros(n, device=dev)
        self.metrics["landed"] = torch.zeros(n, device=dev)
        self.metrics["peak_height"] = torch.zeros(n, device=dev)

    # --- state -------------------------------------------------------------------------

    @property
    def episode_time(self) -> torch.Tensor:
        return self._env.episode_length_buf.float() * self._env.step_dt

    @property
    def go(self) -> torch.Tensor:
        return (self.episode_time >= self.hold_time).float()

    @property
    def gap_width(self) -> torch.Tensor:
        near_edge_x = self._env.scene.env_origins[:, 0] + self.cfg.spawn_before_edge
        return self.far_edge_w[:, 0] - near_edge_x

    @property
    def drop(self) -> torch.Tensor:
        return -self.far_edge_w[:, 2]

    @property
    def command(self) -> torch.Tensor:
        pos = self.robot.data.root_link_pos_w
        yaw = self.robot.data.heading_w
        d = self.target_w[:, :2] - pos[:, :2]
        c, s = torch.cos(yaw), torch.sin(yaw)
        x_b = c * d[:, 0] + s * d[:, 1]
        y_b = -s * d[:, 0] + c * d[:, 1]
        yaw_b = wrap_to_pi(self.target_yaw_w - yaw)
        return torch.stack([self.go, x_b, y_b, yaw_b], dim=-1)

    def subterrain_bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        """World (x, y) lower and upper corners of each env's sub-terrain."""
        origin = self._env.scene.env_origins[:, :2]
        local_origin = torch.tensor(
            [self.cfg.takeoff_length - self.cfg.spawn_before_edge, self.cfg.subterrain_size[1] / 2],
            device=self.device,
        )
        lo = origin - local_origin
        return lo, lo + torch.tensor(self.cfg.subterrain_size, device=self.device)

    # --- CommandTerm hooks ------------------------------------------------------------

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        dev = self.device
        terrain = self._env.scene.terrain
        edge = terrain.flat_patches["far_edge"][
            terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids], 0
        ]
        self.far_edge_w[env_ids] = edge
        u = lambda r: torch.empty(n, device=dev).uniform_(*r)  # noqa: E731
        self.hold_time[env_ids] = u(self.cfg.hold_time_range)
        self.target_w[env_ids, 0] = edge[:, 0] + u(self.cfg.target_past_edge_range)
        self.target_w[env_ids, 1] = edge[:, 1] + u(self.cfg.target_lateral_range)
        self.target_w[env_ids, 2] = edge[:, 2]
        self.target_yaw_w[env_ids] = u(self.cfg.target_yaw_range)
        self._need_spawn[env_ids] = True
        self.landed[env_ids] = False
        self.failed[env_ids] = False
        self.succeeded[env_ids] = False
        self.landed_time[env_ids] = 0.0
        self.stable_since[env_ids] = 0.0
        self.just_landed[env_ids] = False
        self.just_succeeded[env_ids] = False
        self.was_airborne[env_ids] = False
        self.airborne[env_ids] = False
        self.peak_height[env_ids] = 0.0
        self.best_dist[env_ids] = float("inf")
        self.progress_delta[env_ids] = 0.0
        self.had_failure_contact[env_ids] = False
        self.freeze_dz[env_ids] = torch.randn(n, device=dev)
        self.freeze_dx_u[env_ids] = torch.rand(n, device=dev)
        # Invalidate cached synthesized map so consecutive env.reset() calls never reuse pre-reset obs.
        if hasattr(self._env, "_dogbird_map_synth_cache"):
            self._env._dogbird_map_synth_cache = None

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        # Runs after sim.forward(), so freshly reset envs show their post-reset pose here.
        ids = self._need_spawn.nonzero().flatten()
        if env_ids is not None:
            ids = ids[torch.isin(ids, env_ids)]
        if len(ids) > 0:
            self.spawn_pos_w[ids] = self.robot.data.root_link_pos_w[ids]
            self._need_spawn[ids] = False
            if self.cfg.target_mode == "spawn":
                self.target_w[ids, :2] = self.spawn_pos_w[ids, :2]
                self.target_yaw_w[ids] = self.robot.data.heading_w[ids]
            self.best_dist[ids] = torch.norm(
                self.spawn_pos_w[ids, :2] - self.target_w[ids, :2], dim=-1
            )

    def _update_metrics(self) -> None:
        data = self.robot.data
        t = self.episode_time
        base = data.root_link_pos_w
        feet_x = data.site_pos_w[:, self.foot_site_ids, 0]
        feet_z = data.site_pos_w[:, self.foot_site_ids, 2]
        contact = self._env.scene[self.cfg.feet_contact_sensor].data.found
        feet_down = (contact.reshape(self.num_envs, -1) > 0).all(dim=-1)
        is_step_up = self.far_edge_w[:, 2] > 0.05
        past_edge = (feet_x > self.far_edge_w[:, None, 0]).all(dim=-1) & (
            (~is_step_up) | (feet_z > self.far_edge_w[:, None, 2] - 0.08).all(dim=-1)
        )
        upright = -data.projected_gravity_b[:, 2]

        go = self.go > 0
        self.airborne = (contact.reshape(self.num_envs, -1) == 0).all(dim=-1)
        self.was_airborne |= self.airborne & go
        recorded = ~self._need_spawn
        if self.cfg.track_failure_contact and "failure_contact" in self._env.scene.sensors:
            self.had_failure_contact |= recorded & failure_contact(self._env, "failure_contact")
        rise = torch.where(recorded, base[:, 2] - self.spawn_pos_w[:, 2], torch.zeros_like(t))
        self.peak_height = torch.maximum(self.peak_height, rise)

        dist = torch.norm(base[:, :2] - self.target_w[:, :2], dim=-1)
        active_prog = recorded & go & (~self.landed)
        improved = (self.best_dist - dist).clamp(min=0.0)
        self.progress_delta = torch.where(active_prog, improved, torch.zeros_like(dist))
        self.best_dist = torch.where(active_prog, torch.minimum(self.best_dist, dist), self.best_dist)

        new_land = ~self.landed & feet_down & go
        if self.cfg.target_mode == "far_edge":
            new_land &= past_edge
        if self.cfg.require_flight:
            new_land &= self.was_airborne & (self.peak_height >= self.cfg.min_flight_rise)
        self.landed_time = torch.where(new_land, t, self.landed_time)
        self.landed |= new_land
        self.just_landed = new_land

        open_ = self.landed & ~self.failed & ~self.succeeded
        speed = torch.norm(data.root_link_lin_vel_w, dim=-1)
        is_upright = upright >= UPRIGHT_MIN
        over_landing = (
            torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            if self.cfg.target_mode != "far_edge"
            else (
                (base[:, 0] > self.far_edge_w[:, 0])
                & ((~is_step_up) | (base[:, 2] > self.far_edge_w[:, 2] + 0.10))
            )
        )
        hard_fail = ~is_upright | ~over_landing
        self.failed |= open_ & hard_fail

        still = is_upright & over_landing & feet_down & (speed < STILL_SPEED_MAX)
        self.stable_since = torch.where(new_land | ~self.landed | ~still, t, self.stable_since)
        done_window = open_ & ~hard_fail & still & (t - self.stable_since >= STABLE_TIME_S)
        dist = torch.norm(base[:, :2] - self.target_w[:, :2], dim=-1)
        newly_succeeded = done_window & (dist <= TARGET_TOLERANCE_M) & (~self.had_failure_contact)
        self.just_succeeded = newly_succeeded & ~self.succeeded
        self.succeeded |= newly_succeeded
        self.failed |= done_window & ((dist > TARGET_TOLERANCE_M) | self.had_failure_contact)

        self.metrics["jump_success"] = self.succeeded.float()
        self.metrics["landed"] = self.landed.float()
        self.metrics["peak_height"] = self.peak_height


# --- observations ----------------------------------------------------------------------


def height_uncertainty(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Per-cell map uncertainty. A perfect map has none: zeros, one per height-grid ray.

    Plan 5 fills this from the fused map's variance; the input exists now so the policy's
    ONNX interface does not change between Plan 2 and Plan 5.
    """
    sensor = env.scene[sensor_name]
    return torch.zeros_like(sensor.data.distances)


def _compute_synthesized_map(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    calibration_path: str | None = None,
    ray_z_offset: float = 0.0,
    edge_shift_x_range: tuple[float, float] = (0.0, 0.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (hgrid, unc) once per env step so both obs terms share the same noise/holes."""
    cache = getattr(env, "_dogbird_map_synth_cache", None)
    step = int(env.common_step_counter)
    if cache is not None and cache["step"] == step and cache["sensor"] == sensor_name:
        return cache["hgrid"], cache["unc"]

    from dogbird_training.map_synthesis import apply_fused_map_synthesis, load_map_synthesis_cfg

    cfg = getattr(env, "_dogbird_map_synth_cfg", None)
    if cfg is None:
        cfg = load_map_synthesis_cfg(calibration_path)
        env._dogbird_map_synth_cfg = cfg

    sensor = env.scene[sensor_name]
    term: JumpCommand = env.command_manager.get_term(command_name)
    raw_dist = sensor.data.distances
    # When scan_center is mounted ray_z_offset above base_link (e.g. 1.0 m to stay above step-up
    # ledges), subtract ray_z_offset from valid hits so hgrid == (base_z - elev) / 5.0 identically.
    if ray_z_offset > 0.0:
        distances = torch.where(raw_dist >= 0.0, (raw_dist - ray_z_offset).clamp(min=0.0), raw_dist)
        max_dist = float(sensor.cfg.max_distance) - ray_z_offset
    else:
        distances = raw_dist
        max_dist = float(sensor.cfg.max_distance)
    ray_x = sensor.data.hit_pos_w[..., 0]
    near_edge_x = env.scene.env_origins[:, 0] + term.cfg.spawn_before_edge
    far_edge_x = term.far_edge_w[:, 0]

    shift_x: torch.Tensor | None = None
    if edge_shift_x_range[0] != 0.0 or edge_shift_x_range[1] != 0.0:
        lo, hi = edge_shift_x_range
        shift_x = lo + (hi - lo) * term.freeze_dx_u

    hgrid, unc = apply_fused_map_synthesis(
        distances=distances,
        ray_world_x=ray_x,
        near_edge_x=near_edge_x,
        far_edge_x=far_edge_x,
        cfg=cfg,
        max_distance=max_dist,
        freeze_dz=term.freeze_dz * cfg.freeze_pose_z_std_m,
        edge_shift_x_m=shift_x,
    )
    env._dogbird_map_synth_cache = {"step": step, "sensor": sensor_name, "hgrid": hgrid, "unc": unc}
    return hgrid, unc


def clean_offset_height_scan(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    ray_z_offset: float = 1.0,
) -> torch.Tensor:
    """Privileged clean height scan normalized identically to envs_mdp.height_scan with ray_z_offset subtracted."""
    sensor = env.scene[sensor_name]
    raw_dist = sensor.data.distances
    max_dist = float(sensor.cfg.max_distance) - ray_z_offset
    valid = (raw_dist >= 0.0) & (raw_dist < float(sensor.cfg.max_distance) - 1e-4)
    norm = ((raw_dist - ray_z_offset) / max_dist).clamp(0.0, 1.0)
    return torch.where(valid, norm, torch.ones_like(norm))


def synthesized_height_grid(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "jump",
    calibration_path: str | None = None,
    ray_z_offset: float = 0.0,
    edge_shift_x_range: tuple[float, float] = (0.0, 0.0),
) -> torch.Tensor:
    """Plan 5/8/10a actor height grid with calibrated Dog/Bird noise, cliff smearing, edge-shift DR, and holes."""
    return _compute_synthesized_map(
        env,
        sensor_name,
        command_name,
        calibration_path,
        ray_z_offset=ray_z_offset,
        edge_shift_x_range=edge_shift_x_range,
    )[0]


def synthesized_height_uncertainty(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "jump",
    calibration_path: str | None = None,
    ray_z_offset: float = 0.0,
    edge_shift_x_range: tuple[float, float] = (0.0, 0.0),
) -> torch.Tensor:
    """Plan 5/8/10a actor height uncertainty matching PolicyRunner: clamp(sigma, 0, 1) / 1.0 unknown."""
    return _compute_synthesized_map(
        env,
        sensor_name,
        command_name,
        calibration_path,
        ray_z_offset=ray_z_offset,
        edge_shift_x_range=edge_shift_x_range,
    )[1]


def gap_geometry(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Privileged (critic only): this env's true [gap_width, drop]."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    return torch.stack([term.gap_width, term.drop], dim=-1)


# --- terminations ----------------------------------------------------------------------


def failure_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Any trunk or knee contact with the terrain, at any force, in any physics substep.

    `found` covers the last substep; the force history covers every substep of the step.
    """
    data = env.scene[sensor_name].data
    hit = (data.found > 0).reshape(env.num_envs, -1).any(dim=-1)
    if data.force_history is not None:
        hist = torch.norm(data.force_history, dim=-1).reshape(env.num_envs, -1)
        hit |= (hist > 0).any(dim=-1)
    return hit


def moved_before_go(env: ManagerBasedRlEnv, command_name: str, max_dist: float = 0.10) -> torch.Tensor:
    term: JumpCommand = env.command_manager.get_term(command_name)
    pos = term.robot.data.root_link_pos_w
    moved = torch.norm(pos[:, :2] - term.spawn_pos_w[:, :2], dim=-1) > max_dist
    return moved & (term.go == 0) & ~term._need_spawn


def out_of_bounds(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    term: JumpCommand = env.command_manager.get_term(command_name)
    xy = term.robot.data.root_link_pos_w[:, :2]
    lo, hi = term.subterrain_bounds()
    return ((xy < lo) | (xy > hi)).any(dim=-1)


def in_pit(env: ManagerBasedRlEnv, command_name: str, min_z: float = -0.80) -> torch.Tensor:
    """Terminates once the base falls well below the lowest landing (-0.40 m) into the pit."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    return term.robot.data.root_link_pos_w[:, 2] < min_z


def failure_contact_penalty(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """1.0 on any step with trunk or knee contact, for soft-contact curriculum training."""
    return failure_contact(env, sensor_name).float()


# --- rewards ---------------------------------------------------------------------------


def best_progress(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """High-water-mark progress toward target (m >= 0): only rewards beating closest distance so far.

    Conservative / un-farmable: oscillating forward and backward on the takeoff platform earns 0.
    """
    term: JumpCommand = env.command_manager.get_term(command_name)
    return term.progress_delta


def air_progress(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """High-water-mark progress toward target while all four feet are off the ground (m >= 0)."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    return term.progress_delta * term.airborne.float()


def toward_target_speed(env: ManagerBasedRlEnv, command_name: str, max_speed: float = 1.5) -> torch.Tensor:
    """After go and before landing: base velocity along the direction to the target, in [0, max_speed]."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    return _speed_toward_target(term, max_speed) * term.go * (~term.landed).float()


def flight_kernel(
    foot_contact: torch.Tensor, go: torch.Tensor, landed: torch.Tensor, speed_toward: torch.Tensor
) -> torch.Tensor:
    """Speed toward the target while all four feet are off the ground, after go, before landing.

    Weighted by speed so that hopping in place earns nothing (check 8 farmed a pure flight term).
    """
    airborne = (foot_contact.reshape(foot_contact.shape[0], -1) == 0).all(dim=-1)
    return airborne.float() * go * (~landed).float() * speed_toward


def _speed_toward_target(term: "JumpCommand", max_speed: float) -> torch.Tensor:
    data = term.robot.data
    d = term.target_w[:, :2] - data.root_link_pos_w[:, :2]
    u = d / torch.norm(d, dim=-1, keepdim=True).clamp(min=1e-6)
    return (data.root_link_lin_vel_w[:, :2] * u).sum(-1).clamp(0.0, max_speed)


def flight(env: ManagerBasedRlEnv, command_name: str, max_speed: float = 1.5) -> torch.Tensor:
    term: JumpCommand = env.command_manager.get_term(command_name)
    contact = env.scene[term.cfg.feet_contact_sensor].data.found
    return flight_kernel(contact, term.go, term.landed, _speed_toward_target(term, max_speed))


def air_height_kernel(
    rise: torch.Tensor, airborne: torch.Tensor, go: torch.Tensor, landed: torch.Tensor
) -> torch.Tensor:
    """Base rise above the start (>= 0) while all four feet are off the ground, after go, before landing."""
    return rise.clamp(min=0.0) * airborne.float() * go * (~landed).float()


def air_height(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    term: JumpCommand = env.command_manager.get_term(command_name)
    rise = term.robot.data.root_link_pos_w[:, 2] - term.spawn_pos_w[:, 2]
    return air_height_kernel(rise, term.airborne, term.go, term.landed)


def hold_still(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """While go = 0: base linear and angular speed squared (allows joint compensation for gravity)."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    data = term.robot.data
    motion = (data.root_link_lin_vel_w ** 2).sum(-1) + (data.root_link_ang_vel_w ** 2).sum(-1)
    return motion * (1.0 - term.go)


def settle_kernel(
    lin_vel: torch.Tensor,
    ang_vel: torch.Tensor,
    landed: torch.Tensor,
    std: float = 0.5,
    coarse_std: float = 1.2,
) -> torch.Tensor:
    """After landing: multi-scale exp(-(|v|^2 + 0.25 |w|^2) / std^2) in [0, 1]; 0 before landing.

    The coarse scale pulls fast landings down into the fine stillness basin. Bounded and positive
    on purpose: a squared-speed penalty (vertical_v3) made ending the episode cheaper than landing.
    """
    motion = (lin_vel ** 2).sum(-1) + 0.25 * (ang_vel ** 2).sum(-1)
    fine = torch.exp(-motion / std ** 2)
    coarse = torch.exp(-motion / coarse_std ** 2)
    return 0.5 * (fine + coarse) * landed.float()


def settle(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    term: JumpCommand = env.command_manager.get_term(command_name)
    data = term.robot.data
    return settle_kernel(data.root_link_lin_vel_w, data.root_link_ang_vel_w, term.landed)


def leg_symmetry_kernel(
    joint_pos: torch.Tensor, fine_std: float = 0.22, coarse_std: float = 0.85
) -> torch.Tensor:
    """Multi-scale exp(-mean_sq / std^2) on left-right mirrored Go2 joint pairs.

    Go2 joint order per leg: (hip, thigh, calf) for FL(0..2), FR(3..5), RL(6..8), RR(9..11).
    Hip roll joints are opposite-signed across left/right; thigh & calf joints share sign.
    """
    diffs = torch.stack(
        [
            joint_pos[..., 0] + joint_pos[..., 3],
            joint_pos[..., 6] + joint_pos[..., 9],
            joint_pos[..., 1] - joint_pos[..., 4],
            joint_pos[..., 2] - joint_pos[..., 5],
            joint_pos[..., 7] - joint_pos[..., 10],
            joint_pos[..., 8] - joint_pos[..., 11],
        ],
        dim=-1,
    )
    mean_sq = (diffs ** 2).mean(dim=-1)
    fine = torch.exp(-mean_sq / fine_std ** 2)
    coarse = torch.exp(-mean_sq / coarse_std ** 2)
    return 0.5 * (fine + coarse)


def leg_symmetry(
    env: ManagerBasedRlEnv, command_name: str, fine_std: float = 0.22, coarse_std: float = 0.85
) -> torch.Tensor:
    """Left-right mirror synchronization across all phases of the jump."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    return leg_symmetry_kernel(term.robot.data.joint_pos, fine_std=fine_std, coarse_std=coarse_std)


def hip_neutral(
    env: ManagerBasedRlEnv, command_name: str, fine_std: float = 0.20, coarse_std: float = 0.65
) -> torch.Tensor:
    """Keep hip abduction/adduction joints (indices 0, 3, 6, 9) near default to prevent leg splay."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    data = term.robot.data
    hip_idx = (0, 3, 6, 9)
    hip_err = ((data.joint_pos[:, hip_idx] - data.default_joint_pos[:, hip_idx]) ** 2).mean(dim=-1)
    fine = torch.exp(-hip_err / fine_std ** 2)
    coarse = torch.exp(-hip_err / coarse_std ** 2)
    return 0.5 * (fine + coarse)


def stand_pose_kernel(
    joint_pos: torch.Tensor,
    default_joint_pos: torch.Tensor,
    active: torch.Tensor,
    fine_std: float = 0.28,
    coarse_std: float = 0.80,
) -> torch.Tensor:
    """Multi-scale exp(-mean(dq^2) / std^2) toward default standing pose when active.

    fine_std=0.28 rad leaves slack for uneven rough-cell foot placement in later stages
    while still pulling cleanly out of splayed landing squats (~0.6 rad RMS).
    """
    mean_sq = ((joint_pos - default_joint_pos) ** 2).mean(dim=-1)
    fine = torch.exp(-mean_sq / fine_std ** 2)
    coarse = torch.exp(-mean_sq / coarse_std ** 2)
    return active.float() * 0.5 * (fine + coarse)


def stand_pose(
    env: ManagerBasedRlEnv, command_name: str, fine_std: float = 0.28, coarse_std: float = 0.80
) -> torch.Tensor:
    """Clean default standing pose while waiting before go and after landing with all four feet down."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    data = term.robot.data
    contact = env.scene[term.cfg.feet_contact_sensor].data.found
    feet_down = (contact.reshape(env.num_envs, -1) > 0).all(dim=-1)
    active = (term.go <= 0) | (term.landed & feet_down)
    return stand_pose_kernel(
        data.joint_pos, data.default_joint_pos, active, fine_std=fine_std, coarse_std=coarse_std
    )


def post_land_target(env: ManagerBasedRlEnv, command_name: str, std: float = 0.20) -> torch.Tensor:
    """After landing: exp(-dist / std) while upright, guiding the Dog to stay at the target."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    data = term.robot.data
    dist = torch.norm(data.root_link_pos_w[:, :2] - term.target_w[:, :2], dim=-1)
    upright = (-data.projected_gravity_b[:, 2] >= UPRIGHT_MIN).float()
    return term.landed.float() * upright * torch.exp(-dist / std)


def success_bonus(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """1 on the step jump_success first becomes True (settled for STABLE_TIME_S at target)."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    return term.just_succeeded.float()


def landed_bonus(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """1 on the step the Dog first lands: all four feet in contact past the far edge."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    return term.just_landed.float()


def landed_height_kernel(just_landed: torch.Tensor, peak_height: torch.Tensor) -> torch.Tensor:
    """On the landing step: the jump's peak base rise (m); 0 otherwise."""
    return just_landed.float() * peak_height


def landed_height(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    term: JumpCommand = env.command_manager.get_term(command_name)
    return landed_height_kernel(term.just_landed, term.peak_height)


def at_target(
    env: ManagerBasedRlEnv,
    command_name: str,
    max_speed: float = STILL_SPEED_MAX,
    max_ang_speed: float = 0.5,
) -> torch.Tensor:
    """After landing: all four feet down, base within target tolerance, upright, and nearly still."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    data = term.robot.data
    contact = env.scene[term.cfg.feet_contact_sensor].data.found
    feet_down = (contact.reshape(env.num_envs, -1) > 0).all(dim=-1)
    dist = torch.norm(data.root_link_pos_w[:, :2] - term.target_w[:, :2], dim=-1)
    upright = -data.projected_gravity_b[:, 2] >= UPRIGHT_MIN
    slow = (torch.norm(data.root_link_lin_vel_w, dim=-1) < max_speed) & (
        torch.norm(data.root_link_ang_vel_w, dim=-1) < max_ang_speed
    )
    return (term.landed & feet_down & (dist <= TARGET_TOLERANCE_M) & upright & slow).float()


def feet_planted(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """After landing: fraction of feet in contact + bonus for all 4 planted (prevents 3-leg rough-rubble stalls)."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    contact = env.scene[term.cfg.feet_contact_sensor].data.found.reshape(env.num_envs, -1) > 0
    frac = contact.float().mean(dim=-1)
    all4 = contact.all(dim=-1).float()
    return term.landed.float() * (0.5 * frac + 0.5 * all4)


# --- curriculum ------------------------------------------------------------------------


def jump_level_moves(success: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Up a gap level after a successful jump, down after any other episode end."""
    return success.clone(), ~success


def terrain_levels_jump(env: ManagerBasedRlEnv, env_ids: torch.Tensor, command_name: str) -> torch.Tensor:
    """Gap curriculum. Runs at the start of a reset, before the command forgets the episode."""
    terrain = env.scene.terrain
    term: JumpCommand = env.command_manager.get_term(command_name)
    up, down = jump_level_moves(term.succeeded[env_ids])
    if env.common_step_counter == 0:  # initial reset: respect max_init_terrain_level
        up, down = torch.zeros_like(up), torch.zeros_like(down)
    terrain.update_env_origins(env_ids, up, down)
    return torch.mean(terrain.terrain_levels.float())



def mechanical_power_excess(
    env: ManagerBasedRlEnv,
    asset_name: str = "robot",
    limit_w: float = 2600.0,
) -> torch.Tensor:
    """Excess total mechanical power above limit_w (in kW), penalizing peaks near Go2's 3000 W ceiling."""
    robot = env.scene[asset_name]
    tau = robot.data.actuator_force
    qd = robot.data.joint_vel
    power_w = (tau * qd).abs().sum(dim=-1)
    return torch.clamp(power_w - limit_w, min=0.0) * 1.0e-3


def base_height_l2(
    env: ManagerBasedRlEnv,
    target_height: float = 0.33,
    asset_name: str = "robot",
    crouch_mult: float = 2.5,
) -> torch.Tensor:
    """Squared height error relative to env origin z + target_height (extra penalty for crouching below target)."""
    robot = env.scene[asset_name]
    rel_z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    err = rel_z - target_height
    scale = torch.where(err < 0.0, crouch_mult, 1.0)
    return scale * (err ** 2)


def approach_base_height_l2(
    env: ManagerBasedRlEnv,
    command_name: str = "jump",
    target_height: float = 0.33,
    edge_clearance_m: float = 0.45,
    crouch_mult: float = 3.0,
) -> torch.Tensor:
    """Enforce upright running height during the run-up approach (> edge_clearance_m before cliff), off during leap."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    pos_w = term.robot.data.root_link_pos_w
    near_edge_x = env.scene.env_origins[:, 0] + term.cfg.spawn_before_edge
    in_approach = (~term.landed) & (pos_w[:, 0] < near_edge_x - edge_clearance_m)
    rel_z = pos_w[:, 2] - env.scene.env_origins[:, 2]
    err = rel_z - target_height
    scale = torch.where(err < 0.0, crouch_mult, 1.0)
    return in_approach.float() * scale * (err ** 2)


def approach_upright_pose(
    env: ManagerBasedRlEnv,
    command_name: str = "jump",
    target_height: float = 0.33,
    edge_clearance_m: float = 0.45,
    height_std: float = 0.05,
    tilt_std: float = 0.15,
) -> torch.Tensor:
    """Positive reward for running tall (z ≈ 0.33 m) and flat (minimal roll/pitch wobble) during the approach."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    data = term.robot.data
    pos_w = data.root_link_pos_w
    near_edge_x = env.scene.env_origins[:, 0] + term.cfg.spawn_before_edge
    in_approach = (~term.landed) & (pos_w[:, 0] < near_edge_x - edge_clearance_m)
    rel_z = pos_w[:, 2] - env.scene.env_origins[:, 2]
    h_term = torch.exp(-((rel_z - target_height) / height_std) ** 2)
    tilt_sq = data.projected_gravity_b[:, 0] ** 2 + data.projected_gravity_b[:, 1] ** 2
    t_term = torch.exp(-tilt_sq / (tilt_std ** 2))
    return in_approach.float() * h_term * t_term


def approach_flat_orientation_l2(
    env: ManagerBasedRlEnv,
    command_name: str = "jump",
    edge_clearance_m: float = 0.45,
) -> torch.Tensor:
    """Strongly penalize roll/pitch tilt (e.g. nose-up wheelie) during the run-up approach."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    data = term.robot.data
    pos_w = data.root_link_pos_w
    near_edge_x = env.scene.env_origins[:, 0] + term.cfg.spawn_before_edge
    in_approach = (~term.landed) & (pos_w[:, 0] < near_edge_x - edge_clearance_m)
    tilt_sq = data.projected_gravity_b[:, 0] ** 2 + data.projected_gravity_b[:, 1] ** 2
    return in_approach.float() * tilt_sq


def crouch_in_approach(
    env: ManagerBasedRlEnv,
    command_name: str = "jump",
    min_height_m: float = 0.24,
    edge_clearance_m: float = 0.55,
) -> torch.Tensor:
    """Hard termination if Go2 crouches below min_height_m during the run-up approach (> edge_clearance_m before edge)."""
    term: JumpCommand = env.command_manager.get_term(command_name)
    pos_w = term.robot.data.root_link_pos_w
    near_edge_x = env.scene.env_origins[:, 0] + term.cfg.spawn_before_edge
    in_approach = (term.go > 0.5) & (~term.landed) & (pos_w[:, 0] < near_edge_x - edge_clearance_m)
    rel_z = pos_w[:, 2] - env.scene.env_origins[:, 2]
    return in_approach & (rel_z < min_height_m)


from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg  # noqa: E402


@dataclass(kw_only=True)
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    """JointPositionAction with configurable per-episode integer tick delay (50 Hz control ticks)."""

    delay_steps_range: tuple[int, int] = (0, 2)

    def build(self, env: ManagerBasedRlEnv) -> DelayedJointPositionAction:
        return DelayedJointPositionAction(self, env)


class DelayedJointPositionAction(JointPositionAction):
    """Applies a per-environment ring-buffer action delay while keeping raw_action = commanded action."""

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        lo, hi = int(cfg.delay_steps_range[0]), int(cfg.delay_steps_range[1])
        if lo < 0 or hi < lo:
            raise ValueError(f"Invalid delay_steps_range: {cfg.delay_steps_range}")
        self._min_delay = lo
        self._max_delay = hi
        self._history = torch.zeros(
            self.num_envs, self._max_delay + 1, self.action_dim, device=self.device, dtype=torch.float32
        )
        self._env_delay = torch.full((self.num_envs,), lo, device=self.device, dtype=torch.long)
        self._env_arange = torch.arange(self.num_envs, device=self.device, dtype=torch.long)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._history.zero_()
            if self._max_delay > self._min_delay:
                self._env_delay.random_(self._min_delay, self._max_delay + 1)
            else:
                self._env_delay.fill_(self._min_delay)
        else:
            self._history[env_ids] = 0.0
            if isinstance(env_ids, slice):
                n = self._env_delay[env_ids].shape[0]
            else:
                n = len(env_ids)
            if self._max_delay > self._min_delay:
                self._env_delay[env_ids] = torch.randint(
                    self._min_delay, self._max_delay + 1, (n,), device=self.device, dtype=torch.long
                )
            else:
                self._env_delay[env_ids] = self._min_delay

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        if self._max_delay > 0:
            self._history[:, 1:, :] = self._history[:, :-1, :].clone()
            self._history[:, 0, :] = actions
            delayed = self._history[self._env_arange, self._env_delay, :]
        else:
            delayed = actions
        self._processed_actions = delayed * self._scale + self._offset
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions,
                min=self._clip[:, :, 0],
                max=self._clip[:, :, 1],
            )
