"""The built Go2 (what training simulates) must never exceed the robot config's limits."""
import math

import mujoco
import numpy as np
import pytest

from dogbird_training.robot_config import DEFAULT_ROBOT_CONFIG, group_for_joint, load_robot_config


def _built():
    from mjlab.entity.entity import Entity
    from dogbird_training.robot import go2_entity_cfg
    entity = Entity(go2_entity_cfg())
    return entity, entity.spec.compile()


def test_built_actuators_within_config():
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    entity, model = _built()
    from mjlab.actuator.dc_actuator import DcMotorActuatorCfg
    seen = set()
    for act in entity.actuators:
        assert isinstance(act.cfg, DcMotorActuatorCfg), type(act.cfg)
        for name in act.target_names:
            lim = cfg.joints[group_for_joint(name)]
            assert act.cfg.effort_limit <= lim.torque_nm, name
            assert act.cfg.saturation_effort == pytest.approx(2.0 * lim.torque_nm), name
            assert act.cfg.velocity_limit <= lim.velocity_rad_s, name
            seen.add(name)
    assert len(seen) == 12
    # The compiled motor actuators' force range must not exceed the config either.
    for i in range(model.nu):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[i, 0])
        torque = cfg.joints[group_for_joint(jname)].torque_nm
        for rng, limited in ((model.actuator_forcerange[i], model.actuator_forcelimited[i]),
                             (model.actuator_ctrlrange[i], model.actuator_ctrllimited[i])):
            if limited:
                assert max(abs(rng[0]), abs(rng[1])) <= torque + 1e-9, jname


def test_built_joint_ranges_within_config():
    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    _, model = _built()
    checked = 0
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        group = group_for_joint(name)
        if group is None:
            continue
        lo, hi = (math.radians(v) for v in cfg.joints[group].range_deg)
        assert model.jnt_limited[j], name
        assert model.jnt_range[j, 0] >= lo - 1e-9 and model.jnt_range[j, 1] <= hi + 1e-9, name
        checked += 1
    assert checked == 12


@pytest.mark.gpu
def test_torque_falls_to_zero_at_velocity_limit():
    """Drive each joint hard toward its target and check the torque the built actuator gives."""
    import torch
    from mjlab.actuator.actuator import ActuatorCmd
    from mjlab.envs import ManagerBasedRlEnv
    from dogbird_training.robot import go2_entity_cfg
    from dogbird_training.tasks.gap_smoke import gap_smoke_env_cfg

    cfg = load_robot_config(DEFAULT_ROBOT_CONFIG)
    env_cfg = gap_smoke_env_cfg()
    env_cfg.scene.num_envs = 1
    env_cfg.scene.entities = {"robot": go2_entity_cfg()}
    env = ManagerBasedRlEnv(env_cfg, device="cuda")
    try:
        robot = env.scene["robot"]
        for act in robot.actuators:
            n = len(act.target_names)
            lims = [cfg.joints[group_for_joint(t)] for t in act.target_names]
            tau = torch.tensor([l.torque_nm for l in lims], device="cuda")
            vlim = torch.tensor([l.velocity_rad_s for l in lims], device="cuda")
            zeros = torch.zeros(1, n, device="cuda")
            for frac, bound in (
                (0.0, tau),
                (0.5, tau + 1e-3),
                (0.75, 0.5 * tau + 1e-3),
                (1.0, torch.full_like(tau, 1e-3)),
            ):
                # Joint at 0 rad moving forward at frac * v_lim; target 10 rad ahead (huge error).
                cmd = ActuatorCmd(position_target=zeros + 10.0, velocity_target=zeros,
                                  effort_target=zeros, pos=zeros, vel=(frac * vlim)[None])
                out = act.compute(cmd)[0]
                assert (out <= bound + 1e-4).all(), (act.target_names, frac, out, bound)
                if frac in (0.0, 0.5):
                    assert torch.allclose(out, tau), (act.target_names, frac, out)
    finally:
        env.close()
