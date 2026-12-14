"""mission_manager: Stage 4 autonomous mission orchestrator (SURVEY -> RANK -> FOLLOW -> SCOUT -> REFUSE/JUMP -> TARGET)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import threading

import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from dog_bird_interfaces.action import Jump
from dog_bird_interfaces.msg import RouteDecision
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import Odometry, Path as NavPath
from std_msgs.msg import String
from visualization_msgs.msg import Marker

from dog_bird_planner.dog_commander import compute_walk_twist, wrap_to_pi, yaw_from_quat
from dog_bird_planner.envelope import JumpEnvelope
from dog_bird_planner.gap_analyzer import GapAssessment, assess_gap_from_grid_map
from dog_bird_planner.route_planner import (
    CandidateRoute,
    MissionConfig,
    compute_survey_waypoints,
    detect_gap_ahead,
    find_safe_detour_index,
    rank_routes,
)


class MissionState(str, Enum):
    WAIT_FOR_LOCK = "WAIT_FOR_LOCK"
    SURVEY = "SURVEY"
    RETURN_FROM_SURVEY = "RETURN_FROM_SURVEY"
    RANK_ROUTES = "RANK_ROUTES"
    FOLLOW_ROUTE = "FOLLOW_ROUTE"
    SCOUT_GAP = "SCOUT_GAP"
    EXECUTING_JUMP = "EXECUTING_JUMP"
    MISSION_COMPLETE = "MISSION_COMPLETE"
    MISSION_INFEASIBLE = "MISSION_INFEASIBLE"


@dataclass
class MissionStepOutput:
    state: MissionState
    dog_cmd_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (vx, vy, wz)
    bird_mode: str = "BUDDY"
    bird_survey_target: tuple[float, float, float, float] | None = None
    bird_scout_target: tuple[float, float, float, float] | None = None
    anchor_center: tuple[float, float] | None = None
    route_decision: tuple[str, str, float, float, float, int, str] | None = None
    jump_goal: tuple[tuple[float, float, float, float], tuple[float, float, float, float]] | None = None
    active_route_changed: bool = False


class MissionStateMachine:
    """Pure, deterministic Stage 4 mission FSM decoupled from rclpy for unit testing."""

    def __init__(
        self,
        mission: MissionConfig,
        envelope: JumpEnvelope,
        *,
        target_tolerance_m: float = 0.40,
        survey_dwell_s: float = 1.5,
        scout_dwell_s: float = 6.8,
        width_margin_m: float = 0.0,
        max_follow_vx: float = 0.55,
        enable_runup: bool = False,
    ) -> None:
        self.mission = mission
        self.envelope = envelope
        self.target_tolerance_m = target_tolerance_m
        self.survey_dwell_s = survey_dwell_s
        self.scout_dwell_s = scout_dwell_s
        self.width_margin_m = width_margin_m
        self.max_follow_vx = max(0.30, float(max_follow_vx))
        self.enable_runup = bool(enable_runup)

        self.state = MissionState.WAIT_FOR_LOCK
        self.survey_wps = compute_survey_waypoints(mission)
        self.survey_idx = 0
        self._survey_arrived_t: float | None = None
        self._survey_wp_start_t: float | None = None

        self.refused_ids: set[str] = set()
        self.active_route: CandidateRoute | None = None
        self.prev_route: CandidateRoute | None = None
        self.wp_idx = 0
        self.crossed_segments: set[tuple[str, int]] = set()
        self._gap_counter = 0

        self._pending_gap_xy: tuple[float, float] = (0.0, 0.0)
        self._pending_gap_yaw: float = 0.0
        self._pending_gap_id: str = ""
        self._scout_start_t: float = 0.0
        self._last_jump_end_t: float = -10.0
        self._jump_dispatched = False

    def step(
        self,
        now_s: float,
        dog_xyz_yaw: tuple[float, float, float, float] | None,
        dog_cov_xx: float,
        bird_xyz: tuple[float, float, float] | None,
        coarse_map: GridMap | None,
        fused_map: GridMap | None,
        *,
        jump_result: tuple[bool, bool] | None = None,  # (done, success)
    ) -> MissionStepOutput:
        if self.state in (MissionState.MISSION_COMPLETE, MissionState.MISSION_INFEASIBLE):
            return MissionStepOutput(state=self.state, bird_mode="BUDDY")

        if bird_xyz is None or dog_xyz_yaw is None:
            return MissionStepOutput(state=self.state, bird_mode="HOVER")

        dx, dy, dz, dyaw = dog_xyz_yaw
        bx, by, bz = bird_xyz

        if self.state == MissionState.WAIT_FOR_LOCK:
            if dog_cov_xx < 0.25:
                self.state = MissionState.SURVEY
                self.survey_idx = 0
                self._survey_arrived_t = None
                self._survey_wp_start_t = now_s
                return MissionStepOutput(
                    state=self.state,
                    bird_mode="SURVEY",
                    bird_survey_target=self.survey_wps[0],
                )
            return MissionStepOutput(state=self.state, bird_mode="BUDDY")

        if self.state == MissionState.SURVEY:
            wp = self.survey_wps[self.survey_idx]
            dist = math.sqrt((bx - wp[0]) ** 2 + (by - wp[1]) ** 2 + (bz - wp[2]) ** 2)
            if self._survey_wp_start_t is None:
                self._survey_wp_start_t = now_s
            if dist <= 0.45:
                if self._survey_arrived_t is None:
                    self._survey_arrived_t = now_s
            timed_out = (now_s - self._survey_wp_start_t) >= 12.0
            dwelled = self._survey_arrived_t is not None and (now_s - self._survey_arrived_t) >= self.survey_dwell_s
            if dwelled or timed_out:
                self.survey_idx += 1
                self._survey_arrived_t = None
                self._survey_wp_start_t = now_s
                if self.survey_idx >= len(self.survey_wps):
                    self.state = MissionState.RETURN_FROM_SURVEY
                    return MissionStepOutput(state=self.state, bird_mode="BUDDY")
                wp = self.survey_wps[self.survey_idx]
            return MissionStepOutput(state=self.state, bird_mode="SURVEY", bird_survey_target=wp)

        if self.state == MissionState.RETURN_FROM_SURVEY:
            if bz <= 2.35 and dog_cov_xx < 0.25:
                self.state = MissionState.RANK_ROUTES
            return MissionStepOutput(state=self.state, bird_mode="BUDDY")

        if self.state == MissionState.RANK_ROUTES:
            ranked = rank_routes(self.mission.routes, coarse_map, self.refused_ids)
            if not ranked:
                self.state = MissionState.MISSION_INFEASIBLE
                return MissionStepOutput(
                    state=self.state,
                    bird_mode="BUDDY",
                    route_decision=(
                        "none",
                        "all",
                        0.0,
                        0.0,
                        0.0,
                        RouteDecision.DECISION_INFEASIBLE,
                        "All candidate routes refused; mission infeasible",
                    ),
                )
            new_route = ranked[0]
            if self.prev_route is not None and self.prev_route.id != new_route.id:
                self.wp_idx = find_safe_detour_index((dx, dy), self.prev_route, new_route)
            else:
                self.wp_idx = 1 if len(new_route.waypoints) > 1 else 0
            self.active_route = new_route
            self.state = MissionState.FOLLOW_ROUTE
            return MissionStepOutput(state=self.state, bird_mode="BUDDY", active_route_changed=True)

        if self.state == MissionState.FOLLOW_ROUTE:
            assert self.active_route is not None
            tx, ty, tz, _ = self.mission.target_xyz_yaw
            # Ground elevation under Dog is approx dz - 0.30 m; require 3D arrival when target sits on an elevated ledge.
            dog_ground_z = dz - 0.30
            if math.hypot(dx - tx, dy - ty) <= self.target_tolerance_m and (dog_ground_z >= tz - 0.14):
                self.state = MissionState.MISSION_COMPLETE
                return MissionStepOutput(state=self.state, dog_cmd_vel=(0.0, 0.0, 0.0), bird_mode="BUDDY")

            # Advance through reached waypoints.
            while self.wp_idx < len(self.active_route.waypoints) - 1:
                wx, wy = self.active_route.waypoints[self.wp_idx]
                if math.hypot(wx - dx, wy - dy) <= 0.25:
                    self.wp_idx += 1
                else:
                    break

            # Detect upcoming gap along active route using coarse map (triggering close-up fine scout).
            seg_key = (self.active_route.id, self.wp_idx)
            if seg_key not in self.crossed_segments and (now_s - self._last_jump_end_t) >= 2.5:
                lookahead = 1.40 + max(0.0, self.max_follow_vx - 0.55) * 0.8
                found, gap_xy, cross_yaw = detect_gap_ahead(
                    coarse_map, (dx, dy), self.active_route, self.wp_idx, lookahead_m=lookahead
                )
                if found:
                    self._gap_counter += 1
                    self._pending_gap_xy = gap_xy
                    self._pending_gap_yaw = cross_yaw
                    self._pending_gap_id = f"{self.active_route.id}_gap_{self._gap_counter}"
                    self._scout_start_t = now_s
                    self.state = MissionState.SCOUT_GAP
                    anchor_xy = (
                        round((gap_xy[0] + 0.20 * math.cos(cross_yaw)) / 0.05) * 0.05,
                        round((gap_xy[1] + 0.20 * math.sin(cross_yaw)) / 0.05) * 0.05,
                    )
                    scout_tgt = (
                        gap_xy[0] + 0.55 * math.cos(cross_yaw),
                        gap_xy[1] + 0.55 * math.sin(cross_yaw),
                        dz - 0.55,
                        cross_yaw,
                    )
                    return MissionStepOutput(
                        state=self.state,
                        dog_cmd_vel=(0.0, 0.0, 0.0),
                        bird_mode="SCOUT_LANDING",
                        bird_scout_target=scout_tgt,
                        anchor_center=anchor_xy,
                    )

            # Walk smoothly toward current waypoint (slow down on sharp turns so Bird keeps AprilTag lock).
            wx, wy = self.active_route.waypoints[self.wp_idx]
            goal_yaw = math.atan2(wy - dy, wx - dx) if math.hypot(wx - dx, wy - dy) > 0.15 else dyaw
            vx, vy, wz, _, yaw_err = compute_walk_twist(
                dx, dy, dyaw, wx, wy, goal_yaw, max_vx=self.max_follow_vx
            )
            if abs(yaw_err) > 0.45:
                vx *= 0.25
                vy *= 0.25
            vx = max(-0.4, min(self.max_follow_vx, vx))
            vy = max(-0.3, min(0.3, vy))
            wz = max(-0.55, min(0.55, wz))
            return MissionStepOutput(state=self.state, dog_cmd_vel=(vx, vy, wz), bird_mode="BUDDY")

        if self.state == MissionState.SCOUT_GAP:
            assert self.active_route is not None
            scout_tgt = (
                self._pending_gap_xy[0] + 0.55 * math.cos(self._pending_gap_yaw),
                self._pending_gap_xy[1] + 0.55 * math.sin(self._pending_gap_yaw),
                dz - 0.55,
                self._pending_gap_yaw,
            )
            if (now_s - self._scout_start_t) < self.scout_dwell_s:
                return MissionStepOutput(
                    state=self.state,
                    dog_cmd_vel=(0.0, 0.0, 0.0),
                    bird_mode="SCOUT_LANDING",
                    bird_scout_target=scout_tgt,
                )

            assessment: GapAssessment = assess_gap_from_grid_map(
                fused_map,
                (dx, dy),
                self._pending_gap_yaw,
                self.envelope,
                coarse_map=coarse_map,
                width_margin_m=self.width_margin_m,
                allow_runup=self.enable_runup,
            )
            dec_tuple = (
                self.active_route.id,
                self._pending_gap_id,
                assessment.measured_width_m,
                assessment.measured_drop_m,
                assessment.foothold_score,
                assessment.decision,
                assessment.reason,
            )
            if assessment.decision == RouteDecision.DECISION_JUMP and assessment.takeoff_pose and assessment.landing_target:
                self.state = MissionState.EXECUTING_JUMP
                self._jump_dispatched = True
                return MissionStepOutput(
                    state=self.state,
                    dog_cmd_vel=(0.0, 0.0, 0.0),
                    bird_mode="BUDDY",
                    route_decision=dec_tuple,
                    jump_goal=(assessment.takeoff_pose, assessment.landing_target),
                )

            # Coarse-map false positive: high-res fine map confirmed no gap edge ahead -> resume walking.
            if "No gap edge detected" in assessment.reason:
                self._last_jump_end_t = now_s
                self.state = MissionState.FOLLOW_ROUTE
                return MissionStepOutput(
                    state=self.state,
                    dog_cmd_vel=(0.0, 0.0, 0.0),
                    bird_mode="BUDDY",
                )

            # Refused -> blacklist active route and re-rank remaining routes.
            self.refused_ids.add(self.active_route.id)
            self.prev_route = self.active_route
            self.active_route = None
            self.state = MissionState.RANK_ROUTES
            return MissionStepOutput(
                state=self.state,
                dog_cmd_vel=(0.0, 0.0, 0.0),
                bird_mode="BUDDY",
                route_decision=dec_tuple,
            )

        if self.state == MissionState.EXECUTING_JUMP:
            if jump_result is not None and jump_result[0]:
                self._jump_dispatched = False
                if jump_result[1] and self.active_route is not None:
                    self.crossed_segments.add((self.active_route.id, self.wp_idx))
                    # Advance past any pre-gap waypoints now behind Dog along the route.
                    wps = self.active_route.waypoints
                    while self.wp_idx < len(wps) - 1:
                        cx, cy = wps[self.wp_idx]
                        nx, ny = wps[self.wp_idx + 1]
                        seg_dx, seg_dy = nx - cx, ny - cy
                        if (seg_dx * (dx - cx) + seg_dy * (dy - cy)) > 0.0:
                            self.crossed_segments.add((self.active_route.id, self.wp_idx))
                            self.wp_idx += 1
                        else:
                            break
                    self._last_jump_end_t = now_s
                    self.state = MissionState.FOLLOW_ROUTE
                else:
                    if self.active_route is not None:
                        self.refused_ids.add(self.active_route.id)
                        self.prev_route = self.active_route
                        self.active_route = None
                    self.state = MissionState.RANK_ROUTES
            return MissionStepOutput(state=self.state, dog_cmd_vel=(0.0, 0.0, 0.0), bird_mode="BUDDY")

        return MissionStepOutput(state=self.state, bird_mode="BUDDY")


def _quat_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


def _make_pose_stamped(frame_id: str, stamp, xyz_yaw: tuple[float, float, float, float]) -> PoseStamped:
    msg = PoseStamped()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.pose.position.x = float(xyz_yaw[0])
    msg.pose.position.y = float(xyz_yaw[1])
    msg.pose.position.z = float(xyz_yaw[2])
    qx, qy, qz, qw = _quat_from_yaw(xyz_yaw[3])
    msg.pose.orientation.x = qx
    msg.pose.orientation.y = qy
    msg.pose.orientation.z = qz
    msg.pose.orientation.w = qw
    return msg


class MissionManagerNode(Node):
    def __init__(self) -> None:
        super().__init__("mission_manager")
        mission_yaml = str(self.declare_parameter("mission_yaml", "").value)
        envelope_yaml = str(self.declare_parameter("envelope_yaml", "").value)
        target_tol = float(self.declare_parameter("target_tolerance_m", 0.40).value)
        survey_dwell = float(self.declare_parameter("survey_dwell_s", 1.5).value)
        scout_dwell = float(self.declare_parameter("scout_dwell_s", 6.8).value)
        width_margin = float(self.declare_parameter("width_margin_m", 0.0).value)
        max_follow_vx = float(self.declare_parameter("max_follow_vx", 0.55).value)
        enable_runup = bool(self.declare_parameter("enable_runup", False).value)

        if not mission_yaml or not Path(mission_yaml).is_file():
            raise RuntimeError(f"mission_manager: missing mission_yaml '{mission_yaml}'")
        if not envelope_yaml or not Path(envelope_yaml).is_file():
            raise RuntimeError(f"mission_manager: missing envelope_yaml '{envelope_yaml}'")

        self._mission = MissionConfig.from_yaml(mission_yaml)
        self._envelope = JumpEnvelope.from_yaml(envelope_yaml)
        self._fsm = MissionStateMachine(
            self._mission,
            self._envelope,
            target_tolerance_m=target_tol,
            survey_dwell_s=survey_dwell,
            scout_dwell_s=scout_dwell,
            width_margin_m=width_margin,
            max_follow_vx=max_follow_vx,
            enable_runup=enable_runup,
        )

        self._cb_group = ReentrantCallbackGroup()
        self._timer_group = MutuallyExclusiveCallbackGroup()
        self._lock = threading.Lock()
        self._dog_odom: Odometry | None = None
        self._bird_odom: Odometry | None = None
        self._coarse_map: GridMap | None = None
        self._fused_map: GridMap | None = None
        self._jump_future = None
        self._jump_result: tuple[bool, bool] | None = None
        self._last_state: MissionState | None = None
        self._last_decision_text = "SURVEY"

        self._dog_vel_pub = self.create_publisher(Twist, "/dog/cmd_vel", 10)
        self._bird_mode_pub = self.create_publisher(String, "/bird/mode", 10)
        self._bird_survey_pub = self.create_publisher(PoseStamped, "/bird/survey_target", 10)
        self._bird_scout_pub = self.create_publisher(PoseStamped, "/bird/scout_target", 10)
        self._anchor_pub = self.create_publisher(PointStamped, "/fusion/anchor_center", 10)
        self._decision_pub = self.create_publisher(RouteDecision, "/planner/route_decision", 10)
        self._route_pub = self.create_publisher(NavPath, "/planner/active_route", 10)
        self._target_pub = self.create_publisher(PoseStamped, "/mission/target", 10)
        self._state_pub = self.create_publisher(String, "/mission/state", 10)
        self._marker_pub = self.create_publisher(Marker, "/planner/decision_marker", 10)

        self.create_subscription(Odometry, "/dog/odom", self._on_dog_odom, 10, callback_group=self._cb_group)
        self.create_subscription(Odometry, "/bird/odom", self._on_bird_odom, 10, callback_group=self._cb_group)
        self.create_subscription(GridMap, "/bird/coarse_map", self._on_coarse_map, 10, callback_group=self._cb_group)
        self.create_subscription(GridMap, "/fused_map", self._on_fused_map, 10, callback_group=self._cb_group)

        self._jump_client = ActionClient(self, Jump, "/dog/jump", callback_group=self._cb_group)
        self.create_timer(0.10, self._on_timer, callback_group=self._timer_group)
        self.get_logger().info(
            f"mission_manager started (mission={self._mission.mission_id}, routes={[r.id for r in self._mission.routes]})"
        )

    def _on_dog_odom(self, msg: Odometry) -> None:
        self._dog_odom = msg

    def _on_bird_odom(self, msg: Odometry) -> None:
        self._bird_odom = msg

    def _on_coarse_map(self, msg: GridMap) -> None:
        self._coarse_map = msg

    def _on_fused_map(self, msg: GridMap) -> None:
        self._fused_map = msg

    def _sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _publish_active_route(self, route: CandidateRoute, stamp) -> None:
        path = NavPath()
        path.header.frame_id = self._mission.frame_id
        path.header.stamp = stamp
        for wx, wy in route.waypoints:
            path.poses.append(_make_pose_stamped(self._mission.frame_id, stamp, (wx, wy, 0.05, 0.0)))
        self._route_pub.publish(path)

    def _publish_marker(self, text: str, stamp) -> None:
        m = Marker()
        m.header.frame_id = self._mission.frame_id
        m.header.stamp = stamp
        m.ns = "mission_decision"
        m.id = 0
        m.type = Marker.TEXT_VIEW_FACING
        m.action = Marker.ADD
        m.pose.position.x = self._mission.target_xyz_yaw[0] * 0.5
        m.pose.position.y = 0.0
        m.pose.position.z = 2.6
        m.scale.z = 0.35
        m.color.r = 1.0
        m.color.g = 0.95
        m.color.b = 0.2
        m.color.a = 1.0
        m.text = text
        self._marker_pub.publish(m)

    def _send_jump_goal(
        self,
        takeoff_pose: tuple[float, float, float, float],
        landing_target: tuple[float, float, float, float],
        stamp,
    ) -> None:
        if not self._jump_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().error("mission_manager: /dog/jump action server unavailable")
            self._jump_result = (True, False)
            return
        goal = Jump.Goal()
        goal.takeoff_pose = _make_pose_stamped(self._mission.frame_id, stamp, takeoff_pose)
        goal.landing_target = _make_pose_stamped(self._mission.frame_id, stamp, landing_target)
        self._jump_result = None
        send_future = self._jump_client.send_goal_async(goal)
        send_future.add_done_callback(self._on_jump_goal_response)

    def _on_jump_goal_response(self, future) -> None:
        goal_handle = future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("mission_manager: /dog/jump goal rejected")
            self._jump_result = (True, False)
            return
        res_future = goal_handle.get_result_async()
        res_future.add_done_callback(self._on_jump_result)

    def _on_jump_result(self, future) -> None:
        wrapped = future.result()
        ok = bool(wrapped is not None and wrapped.result.success)
        reason = wrapped.result.reason if wrapped is not None else "no result"
        self.get_logger().info(f"mission_manager: /dog/jump finished (success={ok}, reason={reason})")
        with self._lock:
            self._jump_result = (True, ok)

    def _on_timer(self) -> None:
        now_s = self._sim_now()
        stamp = self.get_clock().now().to_msg()
        self._target_pub.publish(_make_pose_stamped(self._mission.frame_id, stamp, self._mission.target_xyz_yaw))

        dog_xyz_yaw = None
        dog_cov_xx = float("inf")
        if self._dog_odom is not None:
            p = self._dog_odom.pose.pose.position
            dog_xyz_yaw = (p.x, p.y, p.z, yaw_from_quat(self._dog_odom.pose.pose.orientation))
            dog_cov_xx = float(self._dog_odom.pose.covariance[0])

        bird_xyz = None
        if self._bird_odom is not None:
            bp = self._bird_odom.pose.pose.position
            bird_xyz = (bp.x, bp.y, bp.z)

        with self._lock:
            out = self._fsm.step(
                now_s,
                dog_xyz_yaw,
                dog_cov_xx,
                bird_xyz,
                self._coarse_map,
                self._fused_map,
                jump_result=self._jump_result,
            )
            if self._jump_result is not None and self._fsm.state != MissionState.EXECUTING_JUMP:
                self._jump_result = None

        if out.state != self._last_state:
            self.get_logger().info(f"mission_manager state: {self._last_state} -> {out.state.value}")
            self._last_state = out.state

        st_msg = String()
        st_msg.data = out.state.value
        self._state_pub.publish(st_msg)

        if out.active_route_changed and self._fsm.active_route is not None:
            self._publish_active_route(self._fsm.active_route, stamp)

        if out.anchor_center is not None:
            self._fused_map = None  # drop stale pre-reanchor fine map
            pt = PointStamped()
            pt.header.frame_id = self._mission.frame_id
            pt.header.stamp = stamp
            pt.point.x = float(out.anchor_center[0])
            pt.point.y = float(out.anchor_center[1])
            pt.point.z = 0.0
            self._anchor_pub.publish(pt)

        if out.route_decision is not None:
            rid, gid, w, d, fh, dec, reason = out.route_decision
            rd = RouteDecision()
            rd.header.frame_id = self._mission.frame_id
            rd.header.stamp = stamp
            rd.route_id = rid
            rd.gap_id = gid
            rd.measured_width_m = float(w)
            rd.measured_drop_m = float(d)
            rd.foothold_score = float(fh)
            rd.decision = int(dec)
            rd.reason = reason
            self._decision_pub.publish(rd)
            label = {
                RouteDecision.DECISION_JUMP: "JUMP",
                RouteDecision.DECISION_REFUSE: "REFUSE",
                RouteDecision.DECISION_INFEASIBLE: "INFEASIBLE",
            }.get(dec, str(dec))
            self._last_decision_text = f"{label} {rid} ({w:.2f}m, drop {d:.2f}m): {reason}"
            self.get_logger().info(f"RouteDecision: {self._last_decision_text}")

        self._publish_marker(f"[{out.state.value}] {self._last_decision_text}", stamp)

        if out.jump_goal is not None:
            self._send_jump_goal(out.jump_goal[0], out.jump_goal[1], stamp)

        # During EXECUTING_JUMP, dog_commander owns /dog/cmd_vel and /bird/mode.
        if out.state != MissionState.EXECUTING_JUMP:
            if out.bird_survey_target is not None:
                self._bird_survey_pub.publish(_make_pose_stamped(self._mission.frame_id, stamp, out.bird_survey_target))
            if out.bird_scout_target is not None:
                self._bird_scout_pub.publish(_make_pose_stamped(self._mission.frame_id, stamp, out.bird_scout_target))
            bm = String()
            bm.data = out.bird_mode
            self._bird_mode_pub.publish(bm)

            tw = Twist()
            tw.linear.x = float(out.dog_cmd_vel[0])
            tw.linear.y = float(out.dog_cmd_vel[1])
            tw.angular.z = float(out.dog_cmd_vel[2])
            self._dog_vel_pub.publish(tw)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionManagerNode()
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
