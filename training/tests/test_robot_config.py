import math, pytest
from dogbird_training.robot_config import load_robot_config, group_for_joint, DEFAULT_ROBOT_CONFIG

# Joint ranges are Unitree's go2_description URDF values (radians), in degrees rounded
# outward at 4 decimals. Thighs differ front and rear in Unitree's convention.

def test_loads_spec_values():
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    assert cfg.joints["hip"].torque_nm == 23.5
    assert cfg.joints["thigh_front"].torque_nm == 23.5
    assert cfg.joints["thigh_rear"].torque_nm == 23.5
    assert cfg.joints["calf"].torque_nm == 45.0
    assert cfg.joints["hip"].range_deg == (-60.0002, 60.0002)
    assert cfg.joints["thigh_front"].range_deg == (-90.0003, 200.0024)
    assert cfg.joints["thigh_rear"].range_deg == (-30.0001, 260.0026)
    assert cfg.joints["calf"].range_deg == (-156.0, -48.0)

def test_group_for_joint():
    assert group_for_joint("FL_hip_joint") == "hip"
    assert group_for_joint("FR_thigh_joint") == "thigh_front"
    assert group_for_joint("RL_thigh_joint") == "thigh_rear"
    assert group_for_joint("RR_calf_joint") == "calf"
    assert group_for_joint("floating_base") is None

def test_rejects_empty_range(tmp_path):
    bad = DEFAULT_ROBOT_CONFIG.read_text().replace("[-60.0002, 60.0002]", "[60.0002, -60.0002]")
    assert bad != DEFAULT_ROBOT_CONFIG.read_text()
    p = tmp_path / "bad.yaml"; p.write_text(bad)
    with pytest.raises(ValueError, match="hip"):
        load_robot_config(p)

def test_unitree_actuators_do_not_exceed_config():
    from src.assets.robots.unitree_go2 import go2_constants as gc
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    for actuator_name, groups in (("HIP", ["hip"]), ("THIGH", ["thigh_front", "thigh_rear"]),
                                  ("CALF", ["calf"])):
        actuator = getattr(gc, f"GO2_ACTUATOR_{actuator_name}")
        for group in groups:
            assert actuator.effort_limit <= cfg.joints[group].torque_nm, group

def test_model_joint_ranges_within_config():
    import mujoco
    from dogbird_training.robot_config import REPO_ROOT
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    m = mujoco.MjModel.from_xml_path(str(REPO_ROOT / cfg.model_xml))
    checked = 0
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        group = group_for_joint(name)
        if group is None: continue
        lo, hi = (math.radians(v) for v in cfg.joints[group].range_deg)
        assert m.jnt_range[j][0] >= lo - 1e-6 and m.jnt_range[j][1] <= hi + 1e-6, name
        checked += 1
    assert checked == 12

# Velocity limits: go2_description URDF <limit velocity=...> (rad/s), checked 2026-11-28.
def test_velocity_limits_match_urdf():
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    assert cfg.joints["hip"].velocity_rad_s == 30.1
    assert cfg.joints["thigh_front"].velocity_rad_s == 30.1
    assert cfg.joints["thigh_rear"].velocity_rad_s == 30.1
    assert cfg.joints["calf"].velocity_rad_s == 15.70

def test_missing_velocity_limit_rejected(tmp_path):
    text = DEFAULT_ROBOT_CONFIG.read_text()
    lines = text.splitlines(keepends=True)
    # Drop the calf group's velocity line only.
    calf_at = next(i for i, l in enumerate(lines) if l.strip().startswith("calf:"))
    vel_at = next(i for i in range(calf_at, len(lines)) if "velocity_rad_s" in lines[i])
    bad = "".join(lines[:vel_at] + lines[vel_at + 1:])
    p = tmp_path / "bad.yaml"; p.write_text(bad)
    with pytest.raises(ValueError, match="calf"):
        load_robot_config(p)


def test_sensor_mounts_populated():
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    for name in ("lidar_l1", "depth_d435i", "front_rgb"):
        assert name in cfg.sensor_mounts, f"missing sensor mount {name}"
        m = cfg.sensor_mounts[name]
        assert m["parent_body"] == "base_link"
        pos = m["pos"]
        quat = m["quat"]
        assert isinstance(pos, list) and len(pos) == 3
        assert isinstance(quat, list) and len(quat) == 4
        norm = math.sqrt(sum(float(v) ** 2 for v in quat))
        assert abs(norm - 1.0) < 1e-4, f"{name} quat not unit-norm: {norm}"
