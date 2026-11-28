# Intermittent "Warp CUDA error 700: illegal memory access" on the 10 cm gap terrain

- **Date:** 2026-11-28
- **Stack:** mjlab 1.6.0, mujoco-warp 3.11.0, warp-lang 1.19.0, torch 2.9.1+cu128
- **GPU:** RTX 3080 (sm_86, memory pool enabled), driver 13.2
- **Status:** the trigger is narrowed down and worked around by the 20 cm default; the exact
  bug is unknown. Draft upstream report: [UPSTREAM_ISSUE_DRAFT.md](UPSTREAM_ISSUE_DRAFT.md),
  not filed yet.

## Symptom

At random, about 1 run in 4, an environment with the 10 cm landing (about 11,000 box geoms) at
512 envs dies during setup or the first reset with:

```
Warp CUDA error 700: an illegal memory access was encountered (in function wp_memcpy_d2h ...)
```

Sometimes the first line is instead `Warp error: cuBQL BVH build failed: std::bad_alloc`.
One run hung instead of crashing. It happened in the test suite, in training, and in
`repro.py`.

## Evidence

| Test | Crashes |
| --- | --- |
| 10 cm terrain, all runs so far (tests, training, reproducer) | about 8 in 33 |
| 10 cm, mesh BVHs built with `lbvh` instead of `cubql` | 2 in 8, plus 1 hang (cubql in the same A/B: 2 in 8) |
| 10 cm, mjlab CUDA graphs disabled, `verify_cuda` on | 2 in 10 |
| **20 cm terrain (2,848 geoms)** | **0 in 13** |
| Unitree flat task (no ray-cast sensor) | 0, in every run |

With `verify_cuda`, one crash was caught at the faulting launch:

```
RuntimeError: Error launching kernel: _ray_bvh on device cuda:0: Warp CUDA error 700
  mjlab/sim/sim.py sense -> raycast_sensor.raycast_kernel -> mujoco_warp/_src/ray.py rays
```

Every other crash surfaced inside `mujoco_warp.create_render_context` → `bvh.build_mesh_bvh`.
mjlab calls that while building or rebuilding the ray-cast sensor's render context: at scene
setup, and again in `Simulation.expand_model_fields` after startup domain randomization. Native
BVH builds are invisible to `verify_cuda`.

## What it is not

- **Not mjlab's CUDA graphs:** it still crashes with graphs disabled.
- **Not the cuBQL constructor**, which mujoco-warp 3.11 hard-codes in
  `create_render_context` (`constructor = "cubql"`, io.py:3951): it crashes at the same rate
  with `lbvh`. The "cuBQL build failed: std::bad_alloc" message is a downstream symptom.
- **Not Warp's SAH depth overflow ([NVIDIA/warp #1991](https://github.com/NVIDIA/warp/issues/1991)):**
  warp 1.19.0 already caps SAH leaves at depth 31 (`bvh.cpp:533`), and mujoco-warp queries
  from each world's group root.
- **Not the grouped-LBVH overflow ([NVIDIA/warp #2013](https://github.com/NVIDIA/warp/issues/2013), open):**
  mujoco-warp builds the scene BVH with `"sah"` and only ever refits it.
- **Not the tiled-query overflow ([NVIDIA/warp #2181](https://github.com/NVIDIA/warp/issues/2181)):**
  `_ray_bvh` uses the non-tiled `wp.bvh_query_ray`.

Still open, though unconfirmed:
- **The 3.11 solver gap noted in [mujoco_warp #1711](https://github.com/google-deepmind/mujoco_warp/issues/1711):**
  `_update_gradient_JTDAJ_dense_tiled*` doesn't clamp `nefc` to `njmax`, and `nefc` keeps
  counting past `njmax`. No overflow warning was ever printed, though.
- **Startup domain randomization:** mjlab 1.5.2 and 1.5.3 fixed similar CUDA 700 crashes there
  ([changelog](https://mujocolab.github.io/mjlab/main/source/changelog.html)).

## Workaround in this repo

- **20 cm landing cells** (`GapDropTerrainCfg.foothold_cell = 0.20`): no crash in 13 runs.
- **Checkpoints and resume** for long training runs, in case it turns up rarely anyway.
- **If finer roughness is ever needed:** replace the ray-cast height scan with a direct
  height-map lookup, which avoids `_ray_bvh` entirely.

## Reproduce

```bash
cd training/third_party/unitree_rl_mjlab
for i in $(seq 8); do uv run --project ../.. python ../../experiments/warp_crash/repro.py; done
# Variants: --cell 0.20 (control, no crash), --no-graph, --no-graph --verify, --bvh lbvh
```

Each run prints `REPRO_OK ...` or dies with the CUDA 700 error.
