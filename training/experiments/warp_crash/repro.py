"""Minimal reproducer for the intermittent MuJoCo Warp crash on the 10 cm gap terrain.

Builds the gap task with 10 cm landing cells (~11,000 box geoms) at 512 envs, resets, and steps.
About 1 run in 4 dies with "Warp CUDA error 700: an illegal memory access", inside the ray-cast
sensor's BVH work (kernel `_ray_bvh`, or the mesh BVH build in `create_render_context`).

Run from training/third_party/unitree_rl_mjlab, repeatedly (each run is a fresh process):

    uv run --project ../.. python ../../experiments/warp_crash/repro.py
    uv run --project ../.. python ../../experiments/warp_crash/repro.py --cell 0.20   # control

Options:
    --cell        landing cell size in metres (default 0.10, the crashing case)
    --no-graph    disable mjlab's CUDA graph capture (still crashes)
    --verify      check every kernel launch (wp.config.verify_cuda; needs --no-graph)
    --bvh lbvh    build mesh BVHs with lbvh instead of mujoco_warp's hard-coded cubql (still crashes)
"""

import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--cell", type=float, default=0.10)
parser.add_argument("--envs", type=int, default=512)
parser.add_argument("--no-graph", action="store_true")
parser.add_argument("--verify", action="store_true")
parser.add_argument("--bvh", default=None, help="override mesh BVH constructor, e.g. lbvh")
args = parser.parse_args()

import warp as wp  # noqa: E402

if args.verify:
    wp.config.verify_cuda = True
if args.no_graph:
    from mjlab.sim.sim import Simulation
    Simulation._should_use_cuda_graph = lambda self: False
if args.bvh:
    from mujoco_warp._src import bvh
    _mesh, _hf = bvh.build_mesh_bvh, bvh.build_hfield_bvh
    bvh.build_mesh_bvh = lambda mjm, mid, constructor="sah", **k: _mesh(mjm, mid, constructor=args.bvh, **k)
    bvh.build_hfield_bvh = lambda mjm, hid, constructor="sah", **k: _hf(mjm, hid, constructor=args.bvh, **k)

from dataclasses import replace  # noqa: E402

import torch  # noqa: E402
import mjlab.tasks, src.tasks  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dogbird_training.tasks.gap_smoke import gap_smoke_env_cfg  # noqa: E402
from dogbird_training.terrains import GapDropTerrainCfg  # noqa: E402

cfg = gap_smoke_env_cfg()
cfg.scene.num_envs = args.envs
cfg.scene.terrain.terrain_generator.sub_terrains = {
    "gap_drop": replace(GapDropTerrainCfg(), foothold_cell=args.cell)}
env = ManagerBasedRlEnv(cfg, device="cuda")
env.reset()
for _ in range(20):
    env.step(torch.zeros(env.action_space.shape, device="cuda"))
torch.cuda.synchronize()
scan = env.scene.sensors["terrain_scan"].data.distances
print(f"REPRO_OK cell={args.cell} ngeom={env.sim.mj_model.ngeom} scan=[{float(scan.min()):.3f}, {float(scan.max()):.3f}]")
env.close()
