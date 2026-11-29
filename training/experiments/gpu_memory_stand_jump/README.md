# GPU memory: DogBird-GO2-StandJump (Plan 2, Task 4)

Measured 2026-11-28 on the RTX 3080 (10 GB), 50 training iterations each, with
`measure.sh 1024 2048 4096`. Peak is whole-card memory (desktop baseline 1687 MiB).
Logs: `run_<num_envs>.log`.

| num_envs | Result | Peak GPU memory (whole card) | Mean iteration time |
| --- | --- | --- | --- |
| **1024** | **50 iterations completed** | **6104 MiB** | **0.388 s** |
| 2048 | Warp CUDA out of memory (CUDA graph launch) | 9794 MiB at failure | – |
| 4096 | Warp CUDA out of memory during setup | – | – |

**Default: 1024** (≥ 1 GB free; 2048 does not fit).

Compared with Plan 1's `DogBird-GO2-GapSmoke` at 1024 envs (6.8 GB, 0.65 s per iteration):
flat landings as one box (300 terrain geoms instead of ~2,800) saved about 0.7 GB and made
iterations 40% faster, but did not double the env count. This confirms Plan 1's finding
that most memory comes from the rough-task setup itself (constraint reservation
`njmax = 1500`, contact buffers), not the terrain. Lowering `njmax` (with an overflow check)
is the remaining lever if more envs are ever needed.
