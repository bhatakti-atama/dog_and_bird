import pytest, torch

def test_task_registered():
    import mjlab.tasks, src.tasks, dogbird_training.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks
    assert "DogBird-GO2-GapSmoke" in list_tasks()

def test_env_cfg_uses_gap_terrain():
    from dogbird_training.tasks.gap_smoke import gap_smoke_env_cfg
    from dogbird_training.terrains import GapDropTerrainCfg
    cfg = gap_smoke_env_cfg()
    subs = cfg.scene.terrain.terrain_generator.sub_terrains
    assert list(subs) == ["gap_drop"] and isinstance(subs["gap_drop"], GapDropTerrainCfg)

@pytest.mark.gpu
def test_env_steps_without_nan():
    from dogbird_training.tasks.gap_smoke import gap_smoke_env_cfg
    from mjlab.envs import ManagerBasedRlEnv
    cfg = gap_smoke_env_cfg(); cfg.scene.num_envs = 16
    env = ManagerBasedRlEnv(cfg, device="cuda")
    obs, _ = env.reset()
    for _ in range(20):
        obs, rew, term, trunc, _ = env.step(torch.zeros(env.action_space.shape, device="cuda"))
    assert torch.isfinite(rew).all()
    env.close()

@pytest.mark.gpu
def test_terrain_scan_sees_gap():
    from dogbird_training.tasks.gap_smoke import gap_smoke_env_cfg
    from mjlab.envs import ManagerBasedRlEnv
    cfg = gap_smoke_env_cfg(); cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cuda"); env.reset()
    scan = env.scene.sensors["terrain_scan"].data
    assert (scan.distances.max(dim=-1).values - scan.distances.min(dim=-1).values > 0.05).any()
    env.close()
