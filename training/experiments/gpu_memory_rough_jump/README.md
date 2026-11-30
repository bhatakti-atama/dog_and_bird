# Rough-Landing GPU Memory & Cell-Size Benchmark (`10 cm` vs `20 cm`)

- **Date:** 2026-11-30
- **Hardware:** NVIDIA RTX 3080 (10 GB), desktop baseline `1403 MiB`
- **Script:** [bench.py](bench.py)
- **Key optimization:** Added `rubble_patch_size = (1.8, 1.8)` to `GapDropTerrainCfg` so only the active landing + scan zone (`1.8 m × 1.8 m`) is subdivided into fine rubble boxes while the unused outer apron is 3 flat boxes (~5.5× fewer geoms than subdividing the entire `5 m × 4 m` landing).

## Measurements (`num_rows = 8`, `ccd_iterations = 50`, `30` iterations/probe)

| `foothold_cell` | `cols` | `ngeom` | `num_envs` | `njmax` / `nconmax` | Peak VRAM (whole card) | `iter_s` | Throughput | `nefc_max` | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **0.20 m** | **4** | **2,518** | **2048** | **300 / 24** | **5,455 MiB** | **1.125 s** | **43,695 steps/s** | **24 / 300** | **PASS (selected)** |
| 0.20 m | 4 | 2,518 | 4096 | 300 / 24 | 8,845 MiB | — | — | — | NaN (`std >= 0`) |
| 0.20 m | 4 | 2,518 | 4096 | 600 / 32 | 7,249 MiB | — | — | — | Warp CUDA error 700 |
| 0.10 m | 4 | 9,664 | 1024 | 300 / 24 | 6,816 MiB | 1.225 s | 20,063 steps/s | 19 / 300 | PASS (2.2× slower) |
| 0.10 m | 4 | 9,664 | 2048 | 300 / 24 | 9,612 MiB | 2.185 s | 22,498 steps/s | 24 / 300 | PASS (only 0.4 GB headroom, 2× slower) |
| 0.10 m | 4 | 9,664 | 4096 | 300 / 24 | 9,762 MiB | — | — | — | CUDA OOM |
| 0.10 m | 2 | ~4,900 | 2048 | 300 / 24 | 7,099 MiB | — | — | — | NaN (`std >= 0`) |
| 0.10 m | 2 | ~4,900 | 4096 | 300 / 24 | 8,930 MiB | — | — | — | Warp CUDA error 700 |

## Decision

Keep **`foothold_cell = 0.20 m`** with **`rubble_patch_size = (1.8, 1.8)`**, **`num_rows = 8`**, **`num_cols = 4`**, **`num_envs = 2048`**, **`njmax = 300`**, **`nconmax = 24`**:
- `rubble_patch_size = (1.8, 1.8)` doubled `20 cm` capacity from Plan 1's `1024` envs (`6.8 GB`) to **`2048` envs (`5.46 GB`, `4.5 GB` headroom)** at **`43.7k steps/s`**.
- `10 cm` cells now *fit* at `1024` envs (`6.82 GB`) and `2048` envs (`9.61 GB`), but are **2× slower** (`20–22k steps/s`) because MuJoCo Warp's ray-cast BVH scales with the 4× higher geom count (`9,664` vs `2,518`), and `10 cm` at `2048` envs leaves only `0.4 GB` VRAM headroom (below our `1.5 GB` safety margin).
