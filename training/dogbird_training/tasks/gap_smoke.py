"""DogBird-GO2-GapSmoke: Unitree's Go2 rough-terrain velocity task on our gap terrain.

A pipeline smoke test, not the jump policy: the reward stays Unitree's velocity reward.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from src.tasks.velocity.config.go2.env_cfgs import unitree_go2_rough_env_cfg
from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_ppo_runner_cfg
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from dogbird_training.terrains import GapDropTerrainCfg

TASK_ID = "DogBird-GO2-GapSmoke"


def gap_smoke_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = unitree_go2_rough_env_cfg(play=play)
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 4.0),
        num_rows=6,
        curriculum=True,
        sub_terrains={"gap_drop": GapDropTerrainCfg()},
    )
    return cfg


register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=gap_smoke_env_cfg(),
    play_env_cfg=gap_smoke_env_cfg(play=True),
    rl_cfg=unitree_go2_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
