"""Plan 5 Task 3: Benchmark 10 cm vs 20 cm rough-landing VRAM, throughput, constraint headroom & Warp stability."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

PROBE_CODE = r"""
import json, sys, time
from dataclasses import asdict, replace
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from src.tasks.velocity.rl import VelocityOnPolicyRunner
from dogbird_training.tasks.stand_jump import stand_jump_rough_env_cfg, stand_jump_rl_cfg, stand_jump_terrain

cell = float(sys.argv[1])
cols = int(sys.argv[2])
num_envs = int(sys.argv[3])
njmax = int(sys.argv[4])
nconmax = int(sys.argv[5])
iters = int(sys.argv[6])
seed = int(sys.argv[7])

cfg = stand_jump_rough_env_cfg(play=False)
cfg.scene.num_envs = num_envs
cfg.sim.njmax = njmax
cfg.sim.nconmax = nconmax
cfg.scene.terrain.terrain_generator.num_rows = 8
cfg.scene.terrain.terrain_generator.num_cols = cols
cfg.scene.terrain.terrain_generator.seed = seed
lip_by_col = (0.0, 0.05, 0.0, 0.07)
cfg.scene.terrain.terrain_generator.sub_terrains = {
    f"gap_drop_{i}": stand_jump_terrain(
        gap_width_range=(0.10, 0.80),
        random_drop_max_by_difficulty=None,
        roughness_range=(0.0, 0.08),
        foothold_cell=cell,
        far_lip_height=lip_by_col[i % len(lip_by_col)],
        clamp_far_lip_to_drop=True,
        clamp_roughness_to_drop=True,
        rubble_patch_size=(1.8, 1.8),
    )
    for i in range(cols)
}
env = ManagerBasedRlEnv(cfg, device="cuda")
ngeom = int(env.sim.mj_model.ngeom)
rl = stand_jump_rl_cfg("go2_rough_bench")
rl.max_iterations = iters
rl.save_interval = 999999
vec = RslRlVecEnvWrapper(env, clip_actions=rl.clip_actions)
runner = VelocityOnPolicyRunner(vec, asdict(rl), log_dir=None, device="cuda")
t0 = time.perf_counter()
runner.learn(num_learning_iterations=iters, init_at_random_ep_len=True)
dt = time.perf_counter() - t0
# Read max active constraints/contacts from Warp data
nefc_max = int(env.sim.wp_data.nefc.numpy().max()) if hasattr(env.sim.wp_data, "nefc") else -1
nacon = int(env.sim.wp_data.nacon.numpy()[0]) if hasattr(env.sim.wp_data, "nacon") else -1
env.close()
print("RESULT_JSON:" + json.dumps({
    "ngeom": ngeom,
    "elapsed_s": round(dt, 2),
    "iter_s": round(dt / iters, 3),
    "steps_per_s": int((num_envs * 24 * iters) / dt),
    "nefc_max": nefc_max,
    "nacon": nacon,
}))
"""


def _query_gpu_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.strip().splitlines()[0])


def run_probe(cell: float, cols: int, num_envs: int, njmax: int, nconmax: int, iters: int, seed: int = 0) -> dict:
    peak = {"mib": _query_gpu_mib()}
    stop = threading.Event()

    def _poll():
        while not stop.is_set():
            try:
                m = _query_gpu_mib()
                if m > peak["mib"]:
                    peak["mib"] = m
            except Exception:
                pass
            time.sleep(0.25)

    t = threading.Thread(target=_poll, daemon=True)
    t.start()
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                PROBE_CODE,
                str(cell),
                str(cols),
                str(num_envs),
                str(njmax),
                str(nconmax),
                str(iters),
                str(seed),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
    finally:
        stop.set()
        t.join(timeout=1.0)

    res = {
        "cell": cell,
        "cols": cols,
        "num_envs": num_envs,
        "njmax": njmax,
        "nconmax": nconmax,
        "iters": iters,
        "seed": seed,
        "rc": proc.returncode,
        "peak_mib": peak["mib"],
    }
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT_JSON:"):
                res.update(json.loads(line[len("RESULT_JSON:") :]))
    else:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
        res["error"] = " | ".join(tail)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["matrix", "stability10"], default="matrix")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--njmax", type=int, default=300)
    ap.add_argument("--nconmax", type=int, default=24)
    args = ap.parse_args()

    base_mib = _query_gpu_mib()
    print(f"Desktop baseline VRAM: {base_mib} MiB")

    if args.mode == "matrix":
        configs = [
            # 20 cm cells
            (0.20, 4, 2048, 300, 24, 30),
            (0.20, 4, 4096, 300, 24, 30),
            (0.20, 4, 4096, 600, 32, 30),
            # 10 cm cells
            (0.10, 4, 1024, 300, 24, 30),
            (0.10, 4, 2048, 300, 24, 30),
            (0.10, 4, 4096, 300, 24, 30),
            (0.10, 2, 2048, 300, 24, 30),
            (0.10, 2, 4096, 300, 24, 30),
        ]
        for cell, cols, nenv, nj, nc, it in configs:
            r = run_probe(cell, cols, nenv, nj, nc, it, seed=0)
            print(json.dumps(r), flush=True)
    else:
        for s in range(5):
            r = run_probe(0.10, args.cols, args.num_envs, args.njmax, args.nconmax, 100, seed=s)
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
