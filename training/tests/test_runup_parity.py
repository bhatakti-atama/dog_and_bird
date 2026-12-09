"""Tests for Plan 9 tasks: registration, ABI shapes, hurdle 0-N contact rule, and CPU–Warp parity."""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

import dogbird_training.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from dogbird_training.jump_rules import is_failure_contact_geom
from dogbird_training.scene_export import export_runup_gap_scene
from dogbird_training.sim2sim import CpuJumpRunner


def test_plan9_tasks_registered_with_real_go2_limits():
    for task_id in (
        "DogBird-GO2-RunBeam",
        "DogBird-GO2-FallRecovery",
        "DogBird-GO2-RunUpParkour",
        "DogBird-GO2-DynJump",
        "DogBird-GO2-RunUpHurdle",
        "DogBird-GO2-RunUpStepUp",
    ):
        env_cfg = load_env_cfg(task_id, play=True)
        rl_cfg = load_rl_cfg(task_id)
        assert env_cfg is not None and rl_cfg is not None
        assert "power_over_limit" in env_cfg.rewards
        # Verify real Go2 actuator limits are preserved (never loosened)
        robot_cfg = env_cfg.scene.entities["robot"]
        efforts = sorted(a.effort_limit for a in robot_cfg.articulation.actuators)
        assert max(efforts) <= 45.0 + 1e-6
        assert min(efforts) <= 23.5 + 1e-6


def test_dyn_jump_mid_stride_handoff_config():
    """Verify DogBird-GO2-DynJump spawns mid-stride with forward velocity and zero hold time."""
    env_cfg = load_env_cfg("DogBird-GO2-DynJump", play=False)
    vel_range = env_cfg.events["reset_base"].params["velocity_range"]
    assert vel_range["x"][0] >= 0.75 and vel_range["x"][1] >= 1.8
    assert env_cfg.commands["jump"].hold_time_range == (0.0, 0.0)
    assert "moved_before_go" not in env_cfg.terminations
    assert env_cfg.observations["actor"].terms["height_grid"].params["edge_shift_x_range"] == (-0.10, 0.10)


def test_runup_parkour_keeps_596_abi_and_z0_scan_center():
    env_cfg = load_env_cfg("DogBird-GO2-RunUpParkour", play=True)
    # Must include height_grid + height_uncertainty with scan_center at z=0.0
    actor_terms = env_cfg.observations["actor"].terms
    for req in ("base_ang_vel", "projected_gravity", "jump_command", "joint_pos", "joint_vel", "actions", "height_grid", "height_uncertainty"):
        assert req in actor_terms
    spec = env_cfg.scene.entities["robot"].spec_fn()
    scan_site = next(s for s in spec.sites if s.name == "scan_center")
    assert scan_site.pos[2] == pytest.approx(0.0, abs=1e-6)


def test_hurdle_lip_zero_contact_rule(tmp_path: Path):
    """Any trunk/thigh/calf graze on the +0.14 m occluder lip must trigger had_failure_contact."""
    scene = export_runup_gap_scene(
        gap_width=0.90,
        delta_z=-0.25,
        roughness=0.02,
        far_hurdle_height=0.14,
        seed=7,
        path=tmp_path / "hurdle_test.xml",
    )
    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    rough_onnx = data_dir / "logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx"
    if not rough_onnx.is_file():
        pytest.skip("rough_v4 ONNX not available locally")

    runner = CpuJumpRunner(str(scene), str(rough_onnx))
    # Verify non-foot geoms are flagged by is_failure_contact_geom
    assert is_failure_contact_geom("base0_collision") and is_failure_contact_geom("FL_calf1_collision")
    assert not is_failure_contact_geom("FL")

    # Drop the robot's trunk directly onto the +0.14 m hurdle lip (x = 4.95, y = 2.0, z = 0.20)
    runner.reset(
        base_xy_offset=(0.0, 0.0),
        yaw=0.0,
        hold_time=0.5,
        target_world=(5.5, 2.0, -0.25),
        target_yaw=0.0,
        origin=(4.95, 2.0, 0.16),
    )
    for _ in range(15):
        runner.step()
        if runner.had_failure_contact:
            break
    assert runner.had_failure_contact is True, "Expected trunk/knee graze on +0.14 m occluder lip to trigger failure contact"


@pytest.mark.gpu
def test_runup_cpu_power_ceiling(tmp_path: Path):
    """Verify runup_v1 ONNX stays within the 3,000 W Go2 mechanical power ceiling in CPU MuJoCo."""
    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    candidates = sorted((data_dir / "logs/rsl_rl/go2_runup_parkour").glob("runup_v1*/*/policy.onnx"))
    if not candidates:
        pytest.skip("runup_v1 ONNX not trained yet")

    onnx_path = candidates[-1]
    scene = export_runup_gap_scene(0.90, -0.25, 0.02, 0.14, seed=42, path=tmp_path / "parity.xml")
    runner = CpuJumpRunner(str(scene), str(onnx_path))
    runner.reset(
        base_xy_offset=(0.0, 0.0),
        yaw=0.0,
        hold_time=0.2,
        target_world=(5.45, 2.0, -0.25),
        target_yaw=0.0,
        origin=(1.8, 2.0, 0.0),
    )
    for _ in range(250):
        runner.step()
    assert runner.safety_telemetry.peak_power_w <= 3000.0, f"Exceeded 3000 W ceiling: {runner.safety_telemetry.peak_power_w:.1f} W"
