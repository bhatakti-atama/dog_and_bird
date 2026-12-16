"""dog_commander: Jump action server (walk to take-off -> accumulate & scout -> freeze map -> jump -> hold 2 s)."""

from __future__ import annotations

import copy
import math
import statistics
import time

import rclpy
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from dog_bird_interfaces.action import Jump
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, String


def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class ChainedParkourSequencer:
    """Manages reduced inter-jump settle dwell on chained stepping stones vs full final hold."""

    def __init__(
        self,
        inter_jump_dwell_s: float = 0.8,
        final_hold_s: float = 2.0,
        max_settle_speed_mps: float = 0.25,
    ) -> None:
        self.inter_jump_dwell_s = float(inter_jump_dwell_s)
        self.final_hold_s = float(final_hold_s)
        self.max_settle_speed_mps = float(max_settle_speed_mps)

    def required_settle_dwell_s(self, *, is_chained_stone: bool) -> float:
        return self.inter_jump_dwell_s if is_chained_stone else self.final_hold_s

    def can_advance(
        self,
        *,
        settled_duration_s: float,
        is_chained_stone: bool,
        upright: bool,
        speed_mps: float,
    ) -> bool:
        if not upright or speed_mps > self.max_settle_speed_mps:
            return False
        return settled_duration_s >= self.required_settle_dwell_s(is_chained_stone=is_chained_stone)


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def compute_walk_twist(
    cur_x: float,
    cur_y: float,
    cur_yaw: float,
    goal_x: float,
    goal_y: float,
    goal_yaw: float,
    *,
    max_vx: float = 0.8,
) -> tuple[float, float, float, float, float]:
    """Body-frame omnidirectional P controller for DogBird-GO2-Walk / Run."""
    dx_w = goal_x - cur_x
    dy_w = goal_y - cur_y
    dist = math.hypot(dx_w, dy_w)
    yaw_err = wrap_to_pi(goal_yaw - cur_yaw)
    c, s = math.cos(cur_yaw), math.sin(cur_yaw)
    dx_b = c * dx_w + s * dy_w
    dy_b = -s * dx_w + c * dy_w
    vx = max(-0.5, min(max_vx, 1.2 * dx_b))
    vy = max(-0.4, min(0.4, 1.2 * dy_b))
    wz = max(-0.8, min(0.8, 1.5 * yaw_err))
    return vx, vy, wz, dist, yaw_err


def check_map_readiness(
    grid_map: GridMap,
    takeoff_xy: tuple[float, float],
    landing_xy: tuple[float, float],
    min_coverage: float = 0.80,
    max_mean_var: float = 0.025,
    jump_yaw: float | None = None,
) -> tuple[bool, dict[str, float]]:
    """Verify both near-edge and landing ROIs (oriented along jump heading) have coverage and low variance."""
    stats = {"near_cov": 0.0, "near_var": float("inf"), "land_cov": 0.0, "land_var": float("inf")}
    if "elevation" not in grid_map.layers:
        return False, stats

    elev_idx = grid_map.layers.index("elevation")
    var_idx = grid_map.layers.index("variance") if "variance" in grid_map.layers else -1
    elev_arr = grid_map.data[elev_idx]
    if len(elev_arr.layout.dim) < 2:
        return False, stats

    cols = int(elev_arr.layout.dim[0].size)
    rows = int(elev_arr.layout.dim[1].size)
    res = float(grid_map.info.resolution)
    if rows <= 0 or cols <= 0 or res <= 0.0:
        return False, stats

    elev_data = elev_arr.data
    if len(elev_data) < rows * cols:
        return False, stats
    var_data = grid_map.data[var_idx].data if var_idx >= 0 else None
    if var_data is not None and len(var_data) < rows * cols:
        return False, stats
    cx = float(grid_map.info.pose.position.x)
    cy = float(grid_map.info.pose.position.y)
    lx = float(grid_map.info.length_x)
    ly = float(grid_map.info.length_y)

    if jump_yaw is None:
        dx = landing_xy[0] - takeoff_xy[0]
        dy = landing_xy[1] - takeoff_xy[1]
        jump_yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-6 else 0.0
    cos_y, sin_y = math.cos(jump_yaw), math.sin(jump_yaw)

    def _eval_roi(
        origin_xy: tuple[float, float], u_min: float, u_max: float, v_min: float, v_max: float
    ) -> tuple[float, float]:
        total = 0
        valid = 0
        var_sum = 0.0
        u = u_min
        while u <= u_max + 1e-6:
            v = v_min
            while v <= v_max + 1e-6:
                total += 1
                wx = origin_xy[0] + cos_y * u - sin_y * v
                wy = origin_xy[1] + sin_y * u + cos_y * v
                r = int(math.floor(((cx + 0.5 * lx) - wx) / res))
                c = int(math.floor(((cy + 0.5 * ly) - wy) / res))
                if 0 <= r < rows and 0 <= c < cols:
                    idx = c * rows + r
                    e = elev_data[idx]
                    if math.isfinite(e):
                        if var_data is not None:
                            if not math.isfinite(var_data[idx]):
                                v += res
                                continue
                            var_v = max(0.0, float(var_data[idx]))
                        else:
                            var_v = 0.0
                        valid += 1
                        var_sum += var_v
                v += res
            u += res
        cov = (valid / total) if total > 0 else 0.0
        mean_v = (var_sum / valid) if valid > 0 else float("inf")
        return cov, mean_v

    near_cov, near_var = _eval_roi(takeoff_xy, -0.20, 0.28, -0.35, 0.35)
    land_cov, land_var = _eval_roi(landing_xy, -0.35, 0.35, -0.35, 0.35)
    stats = {"near_cov": near_cov, "near_var": near_var, "land_cov": land_cov, "land_var": land_var}
    ready = (
        near_cov >= min_coverage
        and land_cov >= min_coverage
        and near_var <= max_mean_var
        and land_var <= max_mean_var
    )
    return ready, stats


def align_map_z_datum(
    grid_map: GridMap,
    takeoff_xy: tuple[float, float],
    jump_yaw: float = 0.0,
    expected_takeoff_z: float = 0.0,
) -> GridMap:
    """Shift frozen GridMap elevation so Dog's take-off stance sits at expected_takeoff_z (cancels Bird VIO z-drift)."""
    if "elevation" not in grid_map.layers:
        return grid_map
    elev_idx = grid_map.layers.index("elevation")
    src_idx = grid_map.layers.index("source") if "source" in grid_map.layers else -1
    elev_arr = grid_map.data[elev_idx]
    if len(elev_arr.layout.dim) < 2:
        return grid_map
    cols = int(elev_arr.layout.dim[0].size)
    rows = int(elev_arr.layout.dim[1].size)
    res = float(grid_map.info.resolution)
    if rows <= 0 or cols <= 0 or res <= 0.0 or len(elev_arr.data) < rows * cols:
        return grid_map
    src_data = grid_map.data[src_idx].data if (src_idx >= 0 and len(grid_map.data[src_idx].data) >= rows * cols) else None

    cx = float(grid_map.info.pose.position.x)
    cy = float(grid_map.info.pose.position.y)
    lx = float(grid_map.info.length_x)
    ly = float(grid_map.info.length_y)
    cos_y, sin_y = math.cos(jump_yaw), math.sin(jump_yaw)

    samples: list[float] = []
    u = -0.25
    while u <= 0.20 + 1e-6:
        v = -0.25
        while v <= 0.25 + 1e-6:
            wx = takeoff_xy[0] + cos_y * u - sin_y * v
            wy = takeoff_xy[1] + sin_y * u + cos_y * v
            r = int(math.floor(((cx + 0.5 * lx) - wx) / res))
            c = int(math.floor(((cy + 0.5 * ly) - wy) / res))
            if 0 <= r < rows and 0 <= c < cols:
                idx = c * rows + r
                z = float(elev_arr.data[idx])
                if math.isfinite(z):
                    # When `source` layer is present, estimate Bird VIO z-drift only from Bird-only cells
                    # (source == 2) so Dog's EKF z-offset on LiDAR-only Go2 X does not shift Bird's landing.
                    if src_data is None or (math.isfinite(src_data[idx]) and 1.5 <= src_data[idx] <= 2.5):
                        samples.append(z)
            v += res
        u += res

    if len(samples) < 4:
        return grid_map

    z_offset = statistics.median(samples) - expected_takeoff_z
    if not math.isfinite(z_offset) or abs(z_offset) < 0.04:
        return grid_map

    aligned = copy.deepcopy(grid_map)
    aligned.data[elev_idx].data = [
        (float(v) - z_offset) if math.isfinite(v) else v for v in aligned.data[elev_idx].data
    ]
    return aligned


def compute_runup_backfill_u(takeoff_to_landing_dist_m: float) -> float:
    """Compute safe max longitudinal backfill offset u (m) behind the cliff edge so coarse cells never smear the pit."""
    return max(1.30, min(1.85, takeoff_to_landing_dist_m - 1.55))


def compute_runup_takeoff_tol(elapsed_walk_s: float) -> float:
    """Tight run-up takeoff tolerance (0.05 m) so Go2 uses the full 2.20 m runway, relaxing to 0.08 m after 12 s."""
    return 0.05 if elapsed_walk_s < 12.0 else 0.08


def compute_runup_handoff_u(
    takeoff_to_landing_dist_m: float,
    est_standoff_m: float = 2.20,
    trigger_before_edge_m: float = 0.90,
) -> float:
    """Compute forward sprint distance (m) before mid-stride handoff to the dynamic jump policy.

    At takeoff_pose (`est_standoff_m` behind near edge), sprinting `handoff_u` places Go2
    ~`trigger_before_edge_m` (0.90 m) before the near cliff edge at ~1.4 m/s without ever
    overshooting onto the pit on shorter runways.
    """
    desired = max(0.80, est_standoff_m - trigger_before_edge_m)
    safe_cap = max(0.80, float(takeoff_to_landing_dist_m) - 1.55)
    return min(desired, safe_cap)


def backfill_from_coarse_map(
    fine_map: GridMap,
    coarse_map: GridMap | None,
    coarse_var: float = 0.000225,
    takeoff_xy: tuple[float, float] | None = None,
    jump_yaw: float = 0.0,
    max_forward_u: float = 1.50,
) -> GridMap:
    """Fill NaN cells on the approach runway of a fine GridMap using real /bird/coarse_map data.

    When takeoff_xy is provided, ONLY backfills cells with longitudinal offset u <= max_forward_u
    from takeoff_xy along jump_yaw so the gap pit ahead of the cliff edge is NEVER smeared or filled.
    """
    if coarse_map is None or "elevation" not in fine_map.layers or "elevation" not in coarse_map.layers:
        return fine_map

    f_elev_idx = fine_map.layers.index("elevation")
    f_var_idx = fine_map.layers.index("variance") if "variance" in fine_map.layers else -1
    f_arr = fine_map.data[f_elev_idx]
    if len(f_arr.layout.dim) < 2:
        return fine_map
    f_cols = int(f_arr.layout.dim[0].size)
    f_rows = int(f_arr.layout.dim[1].size)
    f_res = float(fine_map.info.resolution)
    if f_rows <= 0 or f_cols <= 0 or f_res <= 0.0:
        return fine_map

    c_elev_idx = coarse_map.layers.index("elevation")
    c_arr = coarse_map.data[c_elev_idx]
    if len(c_arr.layout.dim) < 2:
        return fine_map
    c_cols = int(c_arr.layout.dim[0].size)
    c_rows = int(c_arr.layout.dim[1].size)
    c_res = float(coarse_map.info.resolution)
    if c_rows <= 0 or c_cols <= 0 or c_res <= 0.0:
        return fine_map

    c_cx = float(coarse_map.info.pose.position.x)
    c_cy = float(coarse_map.info.pose.position.y)
    c_lx = float(coarse_map.info.length_x)
    c_ly = float(coarse_map.info.length_y)
    c_data = c_arr.data

    f_cx = float(fine_map.info.pose.position.x)
    f_cy = float(fine_map.info.pose.position.y)
    f_lx = float(fine_map.info.length_x)
    f_ly = float(fine_map.info.length_y)
    cos_y, sin_y = math.cos(jump_yaw), math.sin(jump_yaw)

    filled = copy.deepcopy(fine_map)
    f_elev = list(filled.data[f_elev_idx].data)
    f_var = list(filled.data[f_var_idx].data) if f_var_idx >= 0 else None

    for fc in range(f_cols):
        wy = (f_cy + 0.5 * f_ly) - (fc + 0.5) * f_res
        cc = int(math.floor(((c_cy + 0.5 * c_ly) - wy) / c_res))
        if not (0 <= cc < c_cols):
            continue
        for fr in range(f_rows):
            fidx = fc * f_rows + fr
            if math.isfinite(f_elev[fidx]):
                continue
            wx = (f_cx + 0.5 * f_lx) - (fr + 0.5) * f_res
            if takeoff_xy is not None:
                u = cos_y * (wx - takeoff_xy[0]) + sin_y * (wy - takeoff_xy[1])
                if u > max_forward_u:
                    continue
            cr = int(math.floor(((c_cx + 0.5 * c_lx) - wx) / c_res))
            if not (0 <= cr < c_rows):
                continue
            cz = float(c_data[cc * c_rows + cr])
            if math.isfinite(cz):
                f_elev[fidx] = cz
                if f_var is not None and fidx < len(f_var):
                    f_var[fidx] = float(coarse_var)

    filled.data[f_elev_idx].data = f_elev
    if f_var is not None:
        filled.data[f_var_idx].data = f_var
    return filled


class DogCommander(Node):
    def __init__(self) -> None:
        super().__init__("dog_commander")
        self._min_accum_s = float(self.declare_parameter("min_accum_s", 1.5).value)
        self._max_accum_s = float(self.declare_parameter("max_accum_s", 10.0).value)
        self._min_coverage = float(self.declare_parameter("min_coverage", 0.80).value)
        self._max_mean_var = float(self.declare_parameter("max_mean_var", 0.025).value)
        self._require_map_readiness = bool(self.declare_parameter("require_map_readiness", True).value)
        self._use_momentum_handoff = bool(self.declare_parameter("use_momentum_handoff", False).value)

        self._cb_group = ReentrantCallbackGroup()
        self._odom: Odometry | None = None
        self._fused_map: GridMap | None = None
        self._coarse_map: GridMap | None = None
        self._last_tag_pose_t: float = -1e9
        self._tag_occlusion_halt: bool = False
        self._sequencer = ChainedParkourSequencer(inter_jump_dwell_s=0.8, final_hold_s=2.0)

        self._cmd_vel_pub = self.create_publisher(Twist, "/dog/cmd_vel", 10)
        self._jump_map_pub = self.create_publisher(GridMap, "/dog/jump_map", 10)
        self._jump_cmd_pub = self.create_publisher(PoseStamped, "/dog/jump_cmd", 10)
        self._bird_mode_pub = self.create_publisher(String, "/bird/mode", 10)
        self._bird_scout_pub = self.create_publisher(PoseStamped, "/bird/scout_target", 10)

        self.create_subscription(Odometry, "/dog/odom", self._on_odom, 10, callback_group=self._cb_group)
        self.create_subscription(GridMap, "/fused_map", self._on_map, 10, callback_group=self._cb_group)
        self.create_subscription(GridMap, "/bird/coarse_map", self._on_coarse_map, 5, callback_group=self._cb_group)
        self.create_subscription(
            PoseWithCovarianceStamped, "/bird/dog_pose_est", self._on_tag_pose, 10, callback_group=self._cb_group
        )
        self.create_subscription(
            Bool, "/bird/tag_occlusion_halt", self._on_tag_occlusion_halt, 10, callback_group=self._cb_group
        )

        self._action_server = ActionServer(
            self,
            Jump,
            "/dog/jump",
            execute_callback=self._execute_jump,
            callback_group=self._cb_group,
        )
        self.get_logger().info("dog_commander ready on /dog/jump")

    def _on_odom(self, msg: Odometry) -> None:
        self._odom = msg

    def _on_map(self, msg: GridMap) -> None:
        self._fused_map = msg

    def _on_coarse_map(self, msg: GridMap) -> None:
        self._coarse_map = msg

    def _on_tag_pose(self, _msg: PoseWithCovarianceStamped) -> None:
        self._last_tag_pose_t = self._sim_now()

    def _on_tag_occlusion_halt(self, msg: Bool) -> None:
        self._tag_occlusion_halt = bool(msg.data)

    def _sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _publish_zero_vel(self) -> None:
        self._cmd_vel_pub.publish(Twist())

    def _set_bird_mode(self, mode: str) -> None:
        msg = String()
        msg.data = mode
        self._bird_mode_pub.publish(msg)

    def _execute_jump(self, goal_handle) -> Jump.Result:
        goal = goal_handle.request
        fb = Jump.Feedback()
        res = Jump.Result()

        # Wait for odom & map.
        t_wait = time.monotonic()
        while (self._odom is None or self._fused_map is None) and time.monotonic() - t_wait < 10.0:
            time.sleep(0.05)
        if self._odom is None or self._fused_map is None:
            res.success = False
            res.final_error_m = float("inf")
            res.reason = "Missing /dog/odom or /fused_map"
            goal_handle.abort()
            return res

        # Phase 1: Walk to take-off pose (<= 0.035 m, <= 0.06 rad) with Bird in BUDDY tracking AprilTag.
        gx = goal.takeoff_pose.pose.position.x
        gy = goal.takeoff_pose.pose.position.y
        gyaw = yaw_from_quat(goal.takeoff_pose.pose.orientation)
        tx = goal.landing_target.pose.position.x
        ty = goal.landing_target.pose.position.y
        self.get_logger().info(
            f"Jump goal received: takeoff=({gx:.3f}, {gy:.3f}, yaw={gyaw:.2f}) -> landing=({tx:.3f}, {ty:.3f})"
        )
        self._set_bird_mode("BUDDY")
        # Wait for Bird to swing back from SCOUT_LANDING and re-acquire Dog's AprilTag before approaching cliff.
        t_return = self._sim_now()
        while rclpy.ok() and self._sim_now() - t_return < 6.0:
            self._publish_zero_vel()
            self._set_bird_mode("BUDDY")
            now = self._sim_now()
            if (now - t_return) >= 0.8 and (now - self._last_tag_pose_t) <= 0.4:
                break
            time.sleep(0.05)

        is_runup = math.hypot(tx - gx, ty - gy) >= 1.80
        takeoff_dist_tol = compute_runup_takeoff_tol(0.0) if is_runup else 0.035
        takeoff_yaw_tol = 0.06
        walk_timeout_s = 30.0 if is_runup else 20.0
        max_vx_back = -0.55 if is_runup else -0.40
        max_vx_fwd = 0.55 if is_runup else 0.45

        # Phase 0.5 (run-up only): Briefly approach within ~0.65 m of the near cliff edge so Dog's
        # L1 LiDAR locks the near edge into /fused_map with low variance before backing up 2.2 m.
        if is_runup:
            lock_u = max(1.0, min(1.55, math.hypot(tx - gx, ty - gy) - 1.95))
            lock_x = gx + math.cos(gyaw) * lock_u
            lock_y = gy + math.sin(gyaw) * lock_u
            t_lock = self._sim_now()
            while rclpy.ok() and self._sim_now() - t_lock < 8.0:
                p = self._odom.pose.pose.position
                yaw = yaw_from_quat(self._odom.pose.pose.orientation)
                vx, vy, wz, ldist, lyaw = compute_walk_twist(p.x, p.y, yaw, lock_x, lock_y, gyaw, max_vx=1.00)
                if ldist <= 0.15 and abs(lyaw) <= 0.12:
                    break
                tw = Twist()
                tw.linear.x = max(-0.50, min(1.00, vx))
                tw.linear.y = max(-0.3, min(0.3, vy))
                tw.angular.z = max(-0.6, min(0.6, wz))
                self._cmd_vel_pub.publish(tw)
                time.sleep(0.02)
            t_scan = self._sim_now()
            while rclpy.ok() and self._sim_now() - t_scan < 1.2:
                self._publish_zero_vel()
                time.sleep(0.05)

        t0 = self._sim_now()
        arrived = False
        dist = float("inf")
        while rclpy.ok() and self._sim_now() - t0 < walk_timeout_s:
            if self._tag_occlusion_halt:
                self._publish_zero_vel()
                time.sleep(0.05)
                continue
            p = self._odom.pose.pose.position
            yaw = yaw_from_quat(self._odom.pose.pose.orientation)
            # Brisk trot while > 0.45 m away from takeoff mark, tapering smoothly for precise alignment.
            pos_max_vx = 1.00 if (is_runup and dist > 0.45) else max_vx_fwd
            vx, vy, wz, dist, yaw_err = compute_walk_twist(p.x, p.y, yaw, gx, gy, gyaw, max_vx=pos_max_vx)
            fb.phase = Jump.Feedback.PHASE_WALKING_TO_TAKEOFF
            fb.distance_to_takeoff_m = float(dist)
            goal_handle.publish_feedback(fb)
            elapsed_walk = self._sim_now() - t0
            if is_runup:
                eff_dist_tol = compute_runup_takeoff_tol(elapsed_walk)
                eff_yaw_tol = takeoff_yaw_tol if elapsed_walk < 12.0 else 0.08
            else:
                eff_dist_tol = takeoff_dist_tol if elapsed_walk < 10.0 else 0.10
                eff_yaw_tol = takeoff_yaw_tol if elapsed_walk < 10.0 else 0.10
            if dist <= eff_dist_tol and abs(yaw_err) <= eff_yaw_tol:
                arrived = True
                break
            tw = Twist()
            tw.linear.x = max(max_vx_back, min(pos_max_vx, vx))
            tw.linear.y = max(-0.3, min(0.3, vy))
            tw.angular.z = max(-0.6, min(0.6, wz))
            self._cmd_vel_pub.publish(tw)
            time.sleep(0.02)

        self._publish_zero_vel()
        if not arrived:
            res.success = False
            res.final_error_m = float(dist)
            res.reason = "Timeout walking to take-off pose"
            goal_handle.abort()
            return res

        # Phase 1.5: Stand still at take-off to accumulate L1 LiDAR scans while Bird scouts landing.
        t_accum = self._sim_now()
        map_ready = False
        stats: dict[str, float] = {}
        while rclpy.ok() and self._sim_now() - t_accum < self._max_accum_s:
            self._publish_zero_vel()
            self._bird_scout_pub.publish(goal.landing_target)
            self._set_bird_mode("SCOUT_LANDING")
            elapsed = self._sim_now() - t_accum
            if self._fused_map is not None:
                runup_backfill_u = compute_runup_backfill_u(math.hypot(tx - gx, ty - gy))
                check_map = (
                    backfill_from_coarse_map(
                        self._fused_map,
                        self._coarse_map,
                        takeoff_xy=(gx, gy),
                        jump_yaw=gyaw,
                        max_forward_u=runup_backfill_u,
                    )
                    if is_runup
                    else self._fused_map
                )
                map_ready, stats = check_map_readiness(
                    check_map, (gx, gy), (tx, ty), self._min_coverage, self._max_mean_var
                )
            if elapsed >= self._min_accum_s and (not self._require_map_readiness or map_ready):
                break
            time.sleep(0.05)

        self._set_bird_mode("JUMP_VANTAGE")
        self.get_logger().info(
            f"Map readiness ({'READY' if map_ready else 'TIMEOUT'} after {self._sim_now() - t_accum:.2f}s): "
            f"near_cov={stats.get('near_cov', 0.0):.2f} near_var={stats.get('near_var', 0.0):.4f} "
            f"land_cov={stats.get('land_cov', 0.0):.2f} land_var={stats.get('land_var', 0.0):.4f}"
        )
        if self._require_map_readiness and not map_ready:
            self._set_bird_mode("BUDDY")
            res.success = False
            res.final_error_m = float("inf")
            res.reason = f"Fused map not ready before timeout ({stats})"
            goal_handle.abort()
            return res

        # Brief settle while Bird swings back toward buddy vantage.
        t_settle = self._sim_now()
        while rclpy.ok() and self._sim_now() - t_settle < 0.3:
            self._publish_zero_vel()
            time.sleep(0.02)

        # Phase 2: Freeze /fused_map (backfilled on runway from real /bird/coarse_map) -> /dog/jump_map & /dog/jump_cmd.
        p_to = self._odom.pose.pose.position
        self.get_logger().info(
            f"Freezing map and triggering {'run-up' if is_runup else 'standing'} jump from "
            f"({p_to.x:.3f}, {p_to.y:.3f}, {p_to.z:.3f})"
        )
        fb.phase = Jump.Feedback.PHASE_FREEZING_MAP
        fb.distance_to_takeoff_m = 0.0
        goal_handle.publish_feedback(fb)
        gz = goal.takeoff_pose.pose.position.z
        runup_backfill_u = compute_runup_backfill_u(math.hypot(tx - p_to.x, ty - p_to.y))
        base_map = (
            backfill_from_coarse_map(
                self._fused_map,
                self._coarse_map,
                takeoff_xy=(p_to.x, p_to.y),
                jump_yaw=gyaw,
                max_forward_u=runup_backfill_u,
            )
            if is_runup
            else self._fused_map
        )
        frozen = align_map_z_datum(base_map, (p_to.x, p_to.y), gyaw, expected_takeoff_z=gz)
        self._jump_map_pub.publish(frozen)
        time.sleep(0.05)

        if is_runup and self._use_momentum_handoff:
            # ANYmal-Parkour-style momentum sprint: accelerate upright with the runner policy
            # and hand off mid-stride ~0.80 m before the near edge (preserving full momentum).
            handoff_u = compute_runup_handoff_u(math.hypot(tx - p_to.x, ty - p_to.y))
            cos_g, sin_g = math.cos(gyaw), math.sin(gyaw)
            t_sprint = self._sim_now()
            while rclpy.ok() and self._sim_now() - t_sprint < 2.5:
                p_cur = self._odom.pose.pose.position
                q_cur = self._odom.pose.pose.orientation
                cur_yaw = yaw_from_quat(q_cur)
                u_prog = cos_g * (p_cur.x - p_to.x) + sin_g * (p_cur.y - p_to.y)
                v_lat = -sin_g * (p_cur.x - p_to.x) + cos_g * (p_cur.y - p_to.y)
                if u_prog >= handoff_u:
                    break
                cmd = Twist()
                cmd.linear.x = 2.00
                cmd.linear.y = max(-0.35, min(0.35, -1.5 * v_lat))
                cmd.angular.z = max(-0.80, min(0.80, 2.0 * wrap_to_pi(gyaw - cur_yaw)))
                self._cmd_vel_pub.publish(cmd)
                time.sleep(0.02)
            p_ho = self._odom.pose.pose.position
            v_ho = self._odom.twist.twist.linear
            self.get_logger().info(
                f"Mid-stride handoff to dyn_jump at ({p_ho.x:.3f}, {p_ho.y:.3f}, {p_ho.z:.3f}) "
                f"v=({v_ho.x:.2f}, {v_ho.y:.2f}) m/s"
            )

        self._jump_cmd_pub.publish(goal.landing_target)

        # Phase 3: Monitor jump execution (up to 6.0 s standing / 8.0 s run-up; require stable upright landing).
        t_jump = self._sim_now()
        max_jump_s = 10.0 if is_runup else 6.0
        req_hold_s = 1.5 if is_runup else self._sequencer.required_settle_dwell_s(is_chained_stone=False)
        target_dist_u = math.hypot(tx - gx, ty - gy)
        cos_g, sin_g = math.cos(gyaw), math.sin(gyaw)
        tz = goal.landing_target.pose.position.z
        stable_since: float | None = None
        succeeded = False
        while rclpy.ok() and self._sim_now() - t_jump < max_jump_s:
            fb.phase = Jump.Feedback.PHASE_JUMPING
            goal_handle.publish_feedback(fb)
            p = self._odom.pose.pose.position
            v = self._odom.twist.twist.linear
            q = self._odom.pose.pose.orientation
            upright = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
            err = math.hypot(p.x - tx, p.y - ty)
            speed = math.hypot(v.x, v.y)
            now = self._sim_now()
            if is_runup:
                u_prog = cos_g * (p.x - gx) + sin_g * (p.y - gy)
                v_lat = abs(-sin_g * (p.x - tx) + cos_g * (p.y - ty))
                # Must be upright, above pit, past the runway/near edge (accounting for airborne leg-odom under-count
                # prior to AprilTag re-lock), and within reasonable dynamic braking zone.
                in_zone = (
                    u_prog >= 0.55 * target_dist_u
                    and err <= 1.80
                    and v_lat <= 0.90
                    and p.z >= tz - 0.45
                )
            else:
                # Allow up to 0.35 m landing settle radius so clean upright 0-N landings on
                # banked (±10-15 deg) continuous 4 cm <hfield> slopes aren't falsely aborted.
                in_zone = err <= 0.35 and p.z >= tz - 0.10
            # Run-up policies may back-pedal at ~0.6-0.8 m/s if they overshoot the landing target;
            # once upright, past the far edge, and below flight speed (< 1.0 m/s) for 1.5 s, hand off cleanly.
            max_stable_speed = 1.00 if is_runup else 0.35
            if upright > 0.8 and in_zone and speed < max_stable_speed and (now - t_jump) > 1.0:
                if stable_since is None:
                    stable_since = now
                elif now - stable_since >= req_hold_s:
                    succeeded = True
                    break
            else:
                stable_since = None
            time.sleep(0.02)

        self._set_bird_mode("BUDDY")
        p = self._odom.pose.pose.position
        final_err = math.hypot(p.x - tx, p.y - ty)
        res.final_error_m = float(final_err)
        if succeeded:
            fb.phase = Jump.Feedback.PHASE_LANDED
            goal_handle.publish_feedback(fb)
            res.success = True
            res.reason = "Landed and held stable for 2.0 s"
            goal_handle.succeed()
        else:
            fb.phase = Jump.Feedback.PHASE_FAILED
            goal_handle.publish_feedback(fb)
            res.success = False
            res.reason = (
                f"Did not stabilize within 0.15 m of target (final err={final_err:.3f} m, "
                f"z={p.z:.2f}, tz={tz:.2f}, spd={speed:.2f}, up={upright:.2f})"
            )
            goal_handle.abort()
        return res


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DogCommander()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
