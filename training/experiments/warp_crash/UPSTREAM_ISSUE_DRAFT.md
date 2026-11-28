# Draft issue for google-deepmind/mujoco_warp (NOT FILED)

**Title:** Intermittent CUDA error 700 in `_ray_bvh` / `create_render_context` with ~11k box geoms × 512 worlds (3.11.0)

---

**Summary**

With mjlab 1.6.0, about 1 run in 4 that builds an environment with many box geoms (about
11,000 per world, 512 worlds) and a mjlab `RayCastSensor` dies with "Warp CUDA error 700: an
illegal memory access". With `wp.config.verify_cuda = True` and CUDA graphs disabled, the
faulting launch was `_ray_bvh` (from `mujoco_warp._src.ray.rays`). In the other crashes the
error first surfaced in `create_render_context` → `bvh.build_mesh_bvh` (a memcpy, or
"cuBQL BVH build failed: std::bad_alloc"). The same scene with about 2,800 geoms didn't crash
in 13 runs.

**Environment**

- mujoco-warp 3.11.0, warp-lang 1.19.0, mujoco 3.11.0, mjlab 1.6.0, torch 2.9.1+cu128
- RTX 3080 (sm_86, memory pool enabled), driver 13.2, CUDA toolkit 13.4 (from Warp's banner)
- Single process, single GPU, Linux (Pop!_OS 24.04)

**Scene**

A 6-row terrain strip of axis-aligned boxes: a grid of 10 cm landing cells, so 11,068 geoms in
total including the robot. Robot: Unitree Go2, from `unitree_rl_mjlab`. There's one mjlab
`RayCastSensor` (a terrain height scan on `base_link`). Warp chooses the `SAP_SEGMENTED`
broadphase, with `njmax=1500`.

**What we ruled out**

- It still crashes with mjlab's CUDA graph capture disabled.
- It still crashes with mesh BVHs built with `lbvh` instead of the hard-coded `"cubql"`
  (io.py:3951), at the same rate (2 in 8 each).
- Warp 1.19.0 includes the SAH depth cap from NVIDIA/warp#1991, and queries start at
  `group_root[worldid]`.
- The scene BVH is built with `"sah"` and only refit, so NVIDIA/warp#2013 (grouped LBVH) doesn't
  apply.

**Reproducer**

A standalone script is available. It needs mjlab and unitree_rl_mjlab, and builds the scene
above at 512 envs, resets, and takes 20 steps. About 25% of fresh runs crash. We can share it,
or reduce it further to pure mujoco-warp if that's useful.

**Questions**

1. Is a scene BVH over about 5.7 M primitives (11k geoms × 512 groups) within the supported
   range for `_ray_bvh`?
2. Could the unclamped `nefc` in `_update_gradient_JTDAJ_dense_tiled*` (mentioned in #1711)
   cause this in 3.11.0, even without an overflow warning being printed?
