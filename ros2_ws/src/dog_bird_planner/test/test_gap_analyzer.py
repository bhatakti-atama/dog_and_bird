"""Unit tests for JumpEnvelope loader and fine-map GapAnalyzer (Plan 6 Task 4)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import random

import pytest
from dog_bird_interfaces.msg import RouteDecision
from grid_map_msgs.msg import GridMap
from std_msgs.msg import Float32MultiArray, MultiArrayDimension

from dog_bird_planner.envelope import JumpEnvelope
from dog_bird_planner.gap_analyzer import assess_gap_from_grid_map

REPO_ROOT = Path(__file__).resolve().parents[4]
ENVELOPE_YAML = REPO_ROOT / "config" / "jump_envelope.yaml"


def _make_gap_grid_map(
    *,
    gap_width: float,
    drop: float,
    roughness: float = 0.0,
    near_edge_x: float = 4.0,
    center_y: float = -3.0,
    yaw: float = 0.0,
    var_val: float = 0.0004,
    rough_left_only: bool = False,
    seed: int = 7,
) -> GridMap:
    """Build a synthetic 5 cm fine GridMap for a gap oriented along `yaw`."""
    rng = random.Random(seed)
    res = 0.05
    lx, ly = 6.0, 6.0
    cx, cy = near_edge_x + 0.5, center_y
    rows = int(round(lx / res))
    cols = int(round(ly / res))
    elev = [float("nan")] * (rows * cols)
    var = [float("nan")] * (rows * cols)

    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    ox, oy = near_edge_x, center_y
    for c in range(cols):
        wy = (cy + 0.5 * ly) - (c + 0.5) * res
        for r in range(rows):
            wx = (cx + 0.5 * lx) - (r + 0.5) * res
            dx, dy = wx - ox, wy - oy
            u = cos_y * dx + sin_y * dy
            v = -sin_y * dx + cos_y * dy
            if -2.0 <= u <= 0.0 and -1.5 <= v <= 1.5:
                elev[c * rows + r] = 0.0
                var[c * rows + r] = var_val
            elif gap_width <= u <= 2.2 and -1.5 <= v <= 1.5:
                r_amp = roughness
                if rough_left_only:
                    r_amp = 0.07 if v > 0.0 else 0.005
                # Quantize rubble into 20 cm cells matching Stage 3/4 scenes.
                cell_key = (int(math.floor(u / 0.20)), int(math.floor(v / 0.20)))
                cell_rng = random.Random(hash((seed, cell_key)))
                dz = cell_rng.uniform(-r_amp, r_amp) if r_amp > 0.0 else 0.0
                elev[c * rows + r] = -drop + dz + rng.gauss(0.0, math.sqrt(var_val) * 0.3)
                var[c * rows + r] = var_val

    msg = GridMap()
    msg.info.resolution = res
    msg.info.length_x = lx
    msg.info.length_y = ly
    msg.info.pose.position.x = cx
    msg.info.pose.position.y = cy
    msg.layers = ["elevation", "variance"]

    def _arr(vals):
        a = Float32MultiArray()
        a.layout.dim = [
            MultiArrayDimension(label="column_index", size=cols, stride=rows * cols),
            MultiArrayDimension(label="row_index", size=rows, stride=rows),
        ]
        a.data = vals
        return a

    msg.data = [_arr(elev), _arr(var)]
    return msg


def test_envelope_loads_plan5_yaml_and_checks_boundaries():
    env = JumpEnvelope.from_yaml(ENVELOPE_YAML)
    assert env.robot == "go2_edu"

    # Inside Plan 5 measured >=90% envelope (Gap B: 0.45 m, 0.25 m drop, 0.02 m rough).
    ok, _ = env.is_jumpable(0.45, 0.25, 0.02)
    assert ok

    # Outside width (Gap A: 0.80 m > 0.50 m max).
    ok_wide, reason_wide = env.is_jumpable(0.80, 0.25, 0.02)
    assert not ok_wide
    assert "width" in reason_wide.lower()

    # Outside roughness (0.06 m rubble -> max_gap = 0.0).
    ok_rough, _ = env.is_jumpable(0.40, 0.25, 0.06)
    assert not ok_rough

    # Step-up (negative drop) refused.
    ok_stepup, _ = env.is_jumpable(0.30, -0.10, 0.0)
    assert not ok_stepup


def test_measures_gap_purely_from_fine_grid_map():
    env = JumpEnvelope.from_yaml(ENVELOPE_YAML)

    # 1. Jumpable rough Gap B (0.45 m, 0.25 m drop, 0.02 m rough).
    gm_b = _make_gap_grid_map(gap_width=0.45, drop=0.25, roughness=0.02)
    res_b = assess_gap_from_grid_map(gm_b, dog_xy=(3.20, -3.0), jump_yaw=0.0, envelope=env)
    assert res_b.decision == RouteDecision.DECISION_JUMP, res_b
    assert abs(res_b.measured_width_m - 0.45) <= 0.06, res_b
    assert abs(res_b.measured_drop_m - 0.25) <= 0.04, res_b
    assert res_b.takeoff_pose is not None and res_b.landing_target is not None
    assert abs(res_b.takeoff_pose[0] - 3.76) <= 0.08
    assert abs(res_b.landing_target[0] - 4.85) <= 0.08

    # 2. Unjumpable wide Gap A (1.30 m > 1.00 m run-up max, 0.25 m drop, 0.02 m rough) -> REFUSE.
    gm_a = _make_gap_grid_map(gap_width=1.30, drop=0.25, roughness=0.02)
    res_a = assess_gap_from_grid_map(gm_a, dog_xy=(3.20, -3.0), jump_yaw=0.0, envelope=env)
    assert res_a.decision == RouteDecision.DECISION_REFUSE, res_a
    assert abs(res_a.measured_width_m - 1.30) <= 0.06, res_a
    assert res_a.takeoff_pose is None


def test_picks_flattest_lateral_foothold_patch():
    env = JumpEnvelope.from_yaml(ENVELOPE_YAML)
    gm = _make_gap_grid_map(gap_width=0.45, drop=0.25, roughness=0.02, rough_left_only=True)
    res = assess_gap_from_grid_map(gm, dog_xy=(3.20, -3.0), jump_yaw=0.0, envelope=env)
    assert res.decision == RouteDecision.DECISION_JUMP, res
    assert res.landing_target is not None
    # Left (+Y) side is 0.07 m rough, right (-Y) side is smooth -> target shifts toward -Y (v < 0).
    assert res.landing_target[1] < -3.05, res


def test_rotated_gap_heading_measurement():
    env = JumpEnvelope.from_yaml(ENVELOPE_YAML)
    yaw = math.pi / 2.0  # +Y jump
    gm = _make_gap_grid_map(gap_width=0.45, drop=0.25, roughness=0.01, near_edge_x=2.0, center_y=2.0, yaw=yaw)
    res = assess_gap_from_grid_map(gm, dog_xy=(2.0, 1.2), jump_yaw=yaw, envelope=env)
    assert res.decision == RouteDecision.DECISION_JUMP, res
    assert abs(res.measured_width_m - 0.45) <= 0.06
    assert res.takeoff_pose is not None and res.landing_target is not None
    assert abs(res.takeoff_pose[1] - 1.76) <= 0.08
    assert abs(res.landing_target[1] - 2.85) <= 0.08


def test_real_stage3_npz_map_assesses_as_jumpable():
    import numpy as np

    real_maps_dir = Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data"))) / "real_maps"
    stage3_maps = sorted(real_maps_dir.glob("*stage3*.npz"))
    if not stage3_maps:
        pytest.skip("No local Stage 3 real_maps/*.npz available")

    d = np.load(stage3_maps[-1])
    elev = d["elevation"]
    var = d["variance"]
    rows, cols = elev.shape
    msg = GridMap()
    msg.info.resolution = float(d["resolution"])
    msg.info.length_x = float(d["length_x"])
    msg.info.length_y = float(d["length_y"])
    msg.info.pose.position.x = float(d["center_x"])
    msg.info.pose.position.y = float(d["center_y"])
    msg.layers = ["elevation", "variance"]

    def _arr(mat):
        a = Float32MultiArray()
        a.layout.dim = [
            MultiArrayDimension(label="column_index", size=cols, stride=rows * cols),
            MultiArrayDimension(label="row_index", size=rows, stride=rows),
        ]
        # GridMap stores column-major: index = c * rows + r
        a.data = [float(v) for v in mat.T.ravel()]
        return a

    msg.data = [_arr(elev), _arr(var)]
    env = JumpEnvelope.from_yaml(ENVELOPE_YAML)
    res = assess_gap_from_grid_map(msg, dog_xy=(3.55, 2.0), jump_yaw=0.0, envelope=env)
    assert abs(res.measured_width_m - 0.50) <= 0.12, res
    assert abs(res.measured_drop_m - 0.25) <= 0.08, res
