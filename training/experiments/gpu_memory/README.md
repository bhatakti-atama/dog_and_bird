# GPU-memory experiment: what limits num_envs on the gap terrain?

- **Date:** 2026-11-27 to 2026-11-28
- **Machine:** RTX 3080, 10 GB
- **Stack:** mjlab 1.6.0, mujoco-warp 3.11.0, warp-lang 1.19.0
- **Result:** the gap terrain's default landing cell changed from **10 cm to 20 cm**, and
  the default training size went from **512 to 1024 envs**.

## Why we ran it

Plan 1 Task 4 found that `DogBird-GO2-GapSmoke` fitted only 512 environments: 2048 and 1024 ran
out of memory. Unitree's flat task fits 2048 in 2.5 GB. Plan 2 needs to know what drives the
cost before training jumps at scale.

## Method

`run.py` takes each variant in `variants.py` (plus Unitree's own rough task). It records the
compiled model (geom count, the Warp broadphase it chose, contact and constraint buffer
sizes). Then it runs 20 training iterations at 512, 1024, 2048 and 4096 envs, stopping at the
first out-of-memory, and records the card's peak memory and the mean iteration time.
`watch_progress.sh` gives a live view. Results are in `results/`.

```bash
cd training/third_party/unitree_rl_mjlab
uv run --project ../.. python ../../experiments/gpu_memory/run.py --out results.csv
uv run --project ../.. python ../../experiments/gpu_memory/run.py \
  --tasks DogBird-GO2-Mem-cell10_rows6 --repeats 3 --out results_cell10_repeats.csv
```

## Results

Peak memory is for the whole card; the desktop alone uses about 1.6 GB. ✗ means out of memory.

| Variant | Geoms | Broadphase | 512 envs | 1024 envs | 2048 envs |
| --- | --- | --- | --- | --- | --- |
| 10 cm cells, 6 rows (old default) | 11,068 | SAP_SEGMENTED | 6.7 GB, 0.57 s/it | ✗ | – |
| 10 cm cells, contact-sensor maxmatch 64 | 11,068 | SAP_SEGMENTED | 6.7 GB, 0.55 s/it | ✗ | – |
| 10 cm cells, 3 rows | 5,542 | NXN | 5.1 GB, 0.55 s/it | 7.8 GB, 0.80 s/it | ✗ |
| **20 cm cells, 6 rows (new default)** | **2,848** | NXN | 4.6 GB, 0.47 s/it | **7.0 GB, 0.65 s/it** | ✗ |
| 40 cm cells, 6 rows | 778 | NXN | 4.1 GB, 0.41 s/it | 6.0 GB, 0.50 s/it | ✗ |
| Flat landing (one box per patch) | 74 | NXN | 4.0 GB, 0.38 s/it | 5.9 GB, 0.46 s/it | 9.4 GB, 0.59 s/it |
| Unitree flat task (reference) | 57 | NXN | – | – | 2.5 GB, 0.42 s/it |
| Unitree rough task (reference) | 610 | NXN | crashed at start (NaN observations, upstream), after reaching 6.6 GB | – | – |

`DogBird-GO2-GapSmoke` on the new 20 cm default, run at 1024 envs for 100 iterations: 6.8 GB
peak, 0.65 s per iteration, no crash.

## What the results show

1. **Geom count costs memory and speed, but it isn't the main cost.** More boxes means more
   memory and slower iterations. Above about 250,000 candidate geom pairs, Warp switches from
   the all-pairs broadphase (`NXN`) to a sort-based one (`SAP_SEGMENTED`); only the 10 cm 6-row
   strip crossed that line.
2. **The main cost is the rough-terrain task setup, not our terrain.** Even a flat landing
   caps at 2048 envs (9.4 GB), against 2.5 GB for Unitree's flat task. Unitree's own rough
   terrain was in the same range, 6.6 GB at 512 envs, before it crashed.
3. **The contact-sensor limit doesn't matter:** maxmatch 500 vs 64 made no difference.
4. **Still untested:** the two remaining differences between the rough and flat task setups:
   - `njmax = 1500` constraints reserved per world, against 300 in the flat task;
   - the two terrain-scanning sensors (`terrain_scan`, a ray cast, and `foot_height_scan`).

   Lowering `njmax` may unlock 2048 envs, but it risks silently dropping contacts on rough
   landings, so test it with an overflow check.

## The intermittent crash found along the way

The 10 cm terrain also crashes intermittently with "Warp CUDA error 700: an illegal memory
access". The crash is in the ray-cast sensor's BVH code, and the 20 cm terrain never crashed in
13 runs. See [../warp_crash/README.md](../warp_crash/README.md).

## Decision

The default `foothold_cell` is now 0.20 m: 422 to 502 boxes per patch, depending on
difficulty. `tests/test_terrains.py` pins both the default and a budget of at most 520 boxes per
patch, so the terrain can't drift back. Each foot still lands on its own random-height cell
(the Go2's foot is about 4.4 cm across); the landing just varies less finely than with 10 cm
cells.
