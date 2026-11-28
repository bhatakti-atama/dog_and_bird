"""Terrain and sensor variants of DogBird-GO2-GapSmoke, for the GPU-memory experiment.

Importing this module registers one mjlab task per variant: DogBird-GO2-Mem-<name>.
"""

from __future__ import annotations

from dataclasses import replace

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_ppo_runner_cfg
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from dogbird_training.tasks.gap_smoke import gap_smoke_env_cfg
from dogbird_training.terrains import GapDropTerrainCfg


def _variant(foothold_cell: float = 0.10, num_rows: int = 6, roughness=(0.0, 0.08),
             contact_sensor_maxmatch: int | None = None):
    def make(play: bool = False):
        cfg = gap_smoke_env_cfg(play=play)
        gen = cfg.scene.terrain.terrain_generator
        gen.num_rows = num_rows
        gen.sub_terrains = {
            "gap_drop": replace(GapDropTerrainCfg(), foothold_cell=foothold_cell,
                                roughness_range=roughness)
        }
        if contact_sensor_maxmatch is not None:
            cfg.sim.contact_sensor_maxmatch = contact_sensor_maxmatch
        return cfg
    return make


VARIANTS = {
    "cell10_rows6": _variant(),  # the original Plan 1 default (10 cm cells)
    "cell20_rows6": _variant(foothold_cell=0.20),  # = DogBird-GO2-GapSmoke since the 20 cm switch
    "cell40_rows6": _variant(foothold_cell=0.40),
    # One landing box per patch (cell larger than the landing): the geom-count control.
    "flatland_rows6": _variant(foothold_cell=10.0, roughness=(0.0, 0.0)),
    "cell10_rows3": _variant(num_rows=3),
    "cell10_rows6_maxmatch64": _variant(contact_sensor_maxmatch=64),
}

for _name, _make in VARIANTS.items():
    register_mjlab_task(
        task_id=f"DogBird-GO2-Mem-{_name}",
        env_cfg=_make(),
        play_env_cfg=_make(play=True),
        rl_cfg=unitree_go2_ppo_runner_cfg(),
        runner_cls=VelocityOnPolicyRunner,
    )
