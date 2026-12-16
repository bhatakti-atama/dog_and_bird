"""Fine-map gap measurement, foothold scoring, and jump-or-refuse planner (zero hardcoded terrain)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics

from dog_bird_interfaces.msg import RouteDecision
from grid_map_msgs.msg import GridMap

from dog_bird_planner.envelope import JumpEnvelope


@dataclass(frozen=True)
class GapAssessment:
    measured_width_m: float
    measured_drop_m: float
    measured_roughness_m: float
    foothold_score: float
    decision: int  # RouteDecision.DECISION_JUMP or DECISION_REFUSE
    reason: str
    takeoff_pose: tuple[float, float, float, float] | None  # (x, y, z, yaw)
    landing_target: tuple[float, float, float, float] | None  # (x, y, z, yaw)
    runway_length_m: float = 0.0
    hurdle_height_m: float = 0.0
    use_runup: bool = False
    measured_bank_deg: float = 0.0
    is_chained_stone: bool = False


class GridMapAccessor:
    """Fast O(1) world-coordinate lookup matching C++ PolicyRunner & elevation_fusion_node layout."""

    def __init__(self, msg: GridMap | None) -> None:
        self.valid = False
        if msg is None or "elevation" not in msg.layers:
            return
        elev_idx = msg.layers.index("elevation")
        var_idx = msg.layers.index("variance") if "variance" in msg.layers else -1
        elev_arr = msg.data[elev_idx]
        if len(elev_arr.layout.dim) < 2:
            return
        self.cols = int(elev_arr.layout.dim[0].size)
        self.rows = int(elev_arr.layout.dim[1].size)
        self.res = float(msg.info.resolution)
        if self.rows <= 0 or self.cols <= 0 or self.res <= 0.0:
            return
        self.elev = elev_arr.data
        if len(self.elev) < self.rows * self.cols:
            return
        self.var = msg.data[var_idx].data if var_idx >= 0 and len(msg.data[var_idx].data) >= self.rows * self.cols else None
        self.cx = float(msg.info.pose.position.x)
        self.cy = float(msg.info.pose.position.y)
        self.lx = float(msg.info.length_x)
        self.ly = float(msg.info.length_y)
        self.valid = True

    def lookup(self, wx: float, wy: float) -> tuple[bool, float, float]:
        """Return (is_valid, elevation_m, variance_m2) at world (wx, wy)."""
        if not self.valid:
            return False, float("nan"), float("inf")
        r = int(math.floor(((self.cx + 0.5 * self.lx) - wx) / self.res))
        c = int(math.floor(((self.cy + 0.5 * self.ly) - wy) / self.res))
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return False, float("nan"), float("inf")
        idx = c * self.rows + r
        e = float(self.elev[idx])
        if not math.isfinite(e):
            return False, float("nan"), float("inf")
        v = float(self.var[idx]) if self.var is not None else 0.0
        if not math.isfinite(v):
            return False, float("nan"), float("inf")
        return True, e, max(0.0, v)


def _to_world(origin_xy: tuple[float, float], yaw: float, u: float, v: float) -> tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return origin_xy[0] + c * u - s * v, origin_xy[1] + s * u + c * v


def assess_gap_from_grid_map(
    grid_map: GridMap,
    dog_xy: tuple[float, float],
    jump_yaw: float,
    envelope: JumpEnvelope,
    *,
    coarse_map: GridMap | None = None,
    scan_max_u: float = 3.6,
    takeoff_standoff_m: float = 0.24,
    landing_offset_m: float = 0.40,
    min_foothold_score: float = 0.45,
    max_mean_var: float = 0.025,
    width_margin_m: float = 0.0,
    allow_runup: bool = True,
) -> GapAssessment:
    """Measure gap geometry & foothold quality purely from a fine GridMap and decide JUMP vs REFUSE."""
    acc = GridMapAccessor(grid_map)
    coarse_acc = GridMapAccessor(coarse_map) if coarse_map is not None else None
    if not acc.valid:
        return GapAssessment(0.0, 0.0, 0.0, 0.0, RouteDecision.DECISION_REFUSE, "Invalid or empty GridMap", None, None)

    step = max(0.05, acc.res)

    # 1. Estimate near-plateau elevation around Dog's current position (u in [-0.20, 0.30], v in [-0.30, 0.30]).
    near_zs: list[float] = []
    u = -0.20
    while u <= 0.30 + 1e-6:
        v = -0.30
        while v <= 0.30 + 1e-6:
            ok, z, _ = acc.lookup(*_to_world(dog_xy, jump_yaw, u, v))
            if ok:
                near_zs.append(z)
            v += step
        u += step
    if len(near_zs) < 6:
        return GapAssessment(
            0.0, 0.0, 0.0, 0.0, RouteDecision.DECISION_REFUSE, "Insufficient near-plateau elevation data", None, None
        )
    z_near = statistics.median(near_zs)

    # 2. Scan longitudinal profile from u = 0.10 to scan_max_u to locate drop-down gap OR step-up ledge.
    v_samples = [round(-0.30 + i * step, 4) for i in range(int(round(0.60 / step)) + 1)]
    us: list[float] = []
    slice_is_near: list[bool] = []
    slice_is_far: list[bool] = []
    slice_is_step_up: list[bool] = []

    u = 0.10
    while u <= scan_max_u + 1e-6:
        near_ok = 0
        far_ok = 0
        up_ok = 0
        for v in v_samples:
            ok, z, _ = acc.lookup(*_to_world(dog_xy, jump_yaw, u, v))
            if ok:
                if z_near - 0.09 <= z <= z_near + 0.10:
                    near_ok += 1
                if z_near - 0.48 <= z <= z_near + 0.22:
                    far_ok += 1
                if z >= z_near + 0.11:
                    up_ok += 1
        us.append(u)
        slice_is_near.append(near_ok >= 0.5 * len(v_samples))
        slice_is_far.append(far_ok >= 0.6 * len(v_samples))
        slice_is_step_up.append(up_ok >= 0.5 * len(v_samples))
        u += step

    min_run = max(3, int(round(0.25 / step)))
    near_edge_idx: int | None = None
    for i, u_val in enumerate(us):
        if u_val >= 0.25 and not slice_is_near[i]:
            near_edge_idx = i
            break
    if near_edge_idx is None:
        return GapAssessment(
            0.0, 0.0, 0.0, 0.0, RouteDecision.DECISION_REFUSE, "No gap edge detected ahead in fine map", None, None
        )
    u_near = us[near_edge_idx] - 0.5 * step

    # Check if this obstacle is a step-up ledge (elevated surface starting at or right after near_edge_idx).
    step_up_idx: int | None = None
    for i in range(near_edge_idx, len(us) - min_run + 1):
        if all(slice_is_step_up[i : i + min_run]):
            step_up_idx = i
            break

    is_step_up = False
    if step_up_idx is not None and (us[step_up_idx] - us[near_edge_idx]) <= 0.35:
        is_step_up = True
        u_far = us[step_up_idx] - 0.5 * step
        measured_width = max(0.0, u_far - u_near)
        # Flush vertical step-up risers can span 1-3 transitional 5 cm grid cells without any pit.
        has_pit = False
        for u_chk in us[near_edge_idx:step_up_idx]:
            for v in v_samples:
                ok_p, zp, _ = acc.lookup(*_to_world(dog_xy, jump_yaw, u_chk, v))
                if ok_p and zp < z_near - 0.10:
                    has_pit = True
                    break
            if has_pit:
                break
        if measured_width < 0.08 or (not has_pit and measured_width <= 0.26):
            measured_width = 0.0
    else:
        far_edge_idx: int | None = None
        win = min_run + 1
        for i in range(near_edge_idx + 1, len(us) - win + 1):
            if slice_is_far[i] and sum(slice_is_far[i : i + win]) >= (min_run - 1):
                far_edge_idx = i
                break
        if far_edge_idx is None:
            return GapAssessment(
                scan_max_u - u_near,
                0.0,
                0.0,
                0.0,
                RouteDecision.DECISION_REFUSE,
                f"No far landing detected within {scan_max_u - u_near:.2f} m of near edge",
                None,
                None,
            )
        u_far = us[far_edge_idx] - 0.5 * step
        measured_width = max(0.0, u_far - u_near)

    # 2b. Measure optional far-side occluder hurdle height right at u_far (median-filtered against stereo noise).
    lip_zs: list[float] = []
    u_lip = u_far
    while u_lip <= u_far + 0.22 + 1e-6:
        for v in (-0.15, 0.0, 0.15):
            ok_l, zl, _ = acc.lookup(*_to_world(dog_xy, jump_yaw, u_lip, v))
            if ok_l:
                lip_zs.append(zl)
        u_lip += step
    prelim_hurdle = (
        max(0.0, statistics.median(lip_zs) - z_near)
        if (len(lip_zs) >= 6 and not is_step_up)
        else 0.0
    )

    # 2c. Detect bounded stepping stone (second pit drop within 0.75..1.65 m past u_far).
    is_chained_stone = False
    stone_length_m: float | None = None
    if not is_step_up:
        u_chk = u_far + 0.30
        pit_streak = 0
        while u_chk <= min(scan_max_u, u_far + 1.65) + 1e-6:
            pit_cnt = 0
            valid_cnt = 0
            for v in (-0.15, 0.0, 0.15):
                ok_s, zs_val, _ = acc.lookup(*_to_world(dog_xy, jump_yaw, u_chk, v))
                if ok_s:
                    valid_cnt += 1
                    if zs_val < z_near - 0.85:
                        pit_cnt += 1
            if valid_cnt > 0 and pit_cnt >= 0.6 * valid_cnt:
                pit_streak += 1
                if pit_streak >= 2:
                    stone_length_m = max(0.60, (u_chk - step) - u_far)
                    is_chained_stone = True
                    break
            else:
                pit_streak = 0
            u_chk += step

    # 3. Evaluate candidate 0.70 m x 0.70 m foothold patches across lateral offsets v_cand.
    eff_landing_offset = 0.42 if is_step_up else (landing_offset_m + (0.45 if prelim_hurdle > 0.06 else 0.0))
    if is_chained_stone and stone_length_m is not None:
        eff_landing_offset = min(eff_landing_offset, max(0.32, 0.5 * stone_length_m))
    eff_standoff = 0.42 if is_step_up else takeoff_standoff_m
    u_land_center = u_far + eff_landing_offset
    best_cand: tuple[float, float, float, float, float, float] | None = None  # (rank, score, v_cand, z_land, rough, bank_deg)

    for v_cand in (0.0, -0.20, 0.20, -0.40, 0.40):
        zs: list[float] = []
        dvs: list[float] = []
        vs: list[float] = []
        total = 0
        du = -0.35
        while du <= 0.35 + 1e-6:
            dv = -0.35
            while dv <= 0.35 + 1e-6:
                total += 1
                ok, z, var = acc.lookup(*_to_world(dog_xy, jump_yaw, u_land_center + du, v_cand + dv))
                if ok and z >= z_near - 0.75:
                    zs.append(z)
                    dvs.append(dv)
                    vs.append(var)
                dv += step
            du += step

        cov = (len(zs) / total) if total > 0 else 0.0
        if cov < 0.65 or len(zs) < 10:
            continue
        z_land = statistics.median(zs)
        mean_var = sum(vs) / len(vs)

        # Estimate transverse bank slope (dz / dv) so clean ±15 deg banked slabs are not misclassified as rubble.
        mean_dv = sum(dvs) / len(dvs)
        mean_z = sum(zs) / len(zs)
        denom = sum((d - mean_dv) ** 2 for d in dvs)
        slope_v = (sum((d - mean_dv) * (z - mean_z) for d, z in zip(dvs, zs)) / denom) if denom > 1e-6 else 0.0
        bank_deg = math.degrees(math.atan(slope_v))
        if abs(bank_deg) > 16.5:
            continue

        # Robust trimmed roughness (p10..p90) on bank-detrended elevations:
        # for uniform [-a, +a] rubble, p90 - p10 = 1.6 * a.
        detrended = sorted(z - slope_v * d for z, d in zip(zs, dvs))
        n = len(detrended)
        q10 = detrended[int(0.10 * (n - 1))]
        q90 = detrended[int(0.90 * (n - 1))]
        sigma_meas = math.sqrt(mean_var)
        roughness = max(0.0, (q90 - q10) / 1.6 - 0.5 * sigma_meas)

        var_term = max(0.0, 1.0 - mean_var / max_mean_var)
        rough_term = max(0.0, 1.0 - roughness / 0.08)
        score = cov * (0.65 * rough_term + 0.35 * var_term)
        # Small centerline preference (0.04 per m) so Dog only sidesteps when a lateral patch is genuinely flatter.
        rank_score = score - 0.04 * abs(v_cand)
        cand = (rank_score, score, v_cand, z_land, roughness, bank_deg)
        if best_cand is None or cand[0] > best_cand[0]:
            best_cand = cand

    if best_cand is None:
        return GapAssessment(
            measured_width,
            0.0,
            0.0,
            0.0,
            RouteDecision.DECISION_REFUSE,
            "Insufficient foothold coverage on far landing",
            None,
            None,
        )

    _, foothold_score, v_best, z_land, roughness, bank_deg = best_cand
    measured_drop = z_near - z_land

    # 3b. Measure available unobstructed approach runway behind u_near (for run-up parkour dispatch).
    # Fall back to Bird's real surveyed coarse_map when the gap-anchored fine map does not extend 2.5 m behind u_near.
    runway_length = 0.0
    u_back = u_near - step
    while u_back >= u_near - 3.0 - 1e-6:
        ok_cnt = 0
        for v in v_samples:
            wx, wy = _to_world(dog_xy, jump_yaw, u_back, v_best + v)
            ok_r, zr, _ = acc.lookup(wx, wy)
            if not ok_r and coarse_acc is not None and coarse_acc.valid:
                ok_r, zr, _ = coarse_acc.lookup(wx, wy)
            if ok_r and (z_near - 0.12 <= zr <= z_near + 0.12):
                ok_cnt += 1
        if ok_cnt >= 0.5 * len(v_samples):
            runway_length = u_near - u_back
            u_back -= step
        else:
            break

    # 3c. Measure optional far-side occluder hurdle height right at u_far (median-filtered against stereo noise).
    lip_zs: list[float] = []
    u_lip = u_far
    while u_lip <= u_far + 0.22 + 1e-6:
        for v in (-0.15, 0.0, 0.15):
            ok_l, zl, _ = acc.lookup(*_to_world(dog_xy, jump_yaw, u_lip, v_best + v))
            if ok_l:
                lip_zs.append(zl)
        u_lip += step
    hurdle_height = 0.0
    if len(lip_zs) >= 6 and not is_step_up:
        lip_top = statistics.median(lip_zs)
        ref_z = max(z_near, z_land)
        hurdle_height = max(0.0, lip_top - ref_z)

    # 4. Compare against standing envelope first; fall back to dynamic run-up envelope if runway >= 1.6 m.
    use_runup = False
    ok_env = False
    env_reason = ""
    if hurdle_height <= 0.06:
        ok_env, env_reason = envelope.is_jumpable(
            measured_width, measured_drop, roughness, width_margin_m=width_margin_m
        )
    else:
        env_reason = f"Hurdle height {hurdle_height:.2f} m > 0.06 m exceeds standing jump clearance"
    if not ok_env and allow_runup:
        ok_ru, ru_reason = envelope.can_runup_jump(
            measured_width,
            measured_drop,
            roughness,
            runway_length,
            hurdle_m=hurdle_height,
            width_margin_m=width_margin_m,
        )
        if ok_ru:
            ok_env = True
            use_runup = True
            env_reason = ru_reason
        elif not env_reason:
            env_reason = ru_reason

    if not ok_env:
        return GapAssessment(
            measured_width,
            measured_drop,
            roughness,
            foothold_score,
            RouteDecision.DECISION_REFUSE,
            env_reason,
            None,
            None,
            runway_length_m=runway_length,
            hurdle_height_m=hurdle_height,
            use_runup=False,
        )
    if foothold_score < min_foothold_score:
        return GapAssessment(
            measured_width,
            measured_drop,
            roughness,
            foothold_score,
            RouteDecision.DECISION_REFUSE,
            f"Foothold score {foothold_score:.2f} < min {min_foothold_score:.2f}",
            None,
            None,
            runway_length_m=runway_length,
            hurdle_height_m=hurdle_height,
            use_runup=False,
        )

    if use_runup:
        runup_standoff = min(2.20, max(1.6, runway_length - 0.25))
        to_u = u_near - runup_standoff
        # Stay near trained target_past_edge_range while keeping rear feet clear of the 0.20 m hurdle lip.
        land_u = u_far + (0.68 if hurdle_height > 0.06 else 0.55)
    else:
        to_u = u_near - eff_standoff
        land_u = u_land_center
    to_x, to_y = _to_world(dog_xy, jump_yaw, to_u, v_best)
    la_x, la_y = _to_world(dog_xy, jump_yaw, land_u, v_best)
    return GapAssessment(
        measured_width_m=measured_width,
        measured_drop_m=measured_drop,
        measured_roughness_m=roughness,
        foothold_score=foothold_score,
        decision=RouteDecision.DECISION_JUMP,
        reason=env_reason,
        takeoff_pose=(to_x, to_y, z_near, jump_yaw),
        landing_target=(la_x, la_y, z_land, jump_yaw),
        runway_length_m=runway_length,
        hurdle_height_m=hurdle_height,
        use_runup=use_runup,
        measured_bank_deg=bank_deg,
        is_chained_stone=is_chained_stone,
    )
