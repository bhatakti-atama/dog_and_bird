# Stage 2b Gate Evaluation: `elevation_mapping_cupy` vs Custom C++ `grid_map`

- **Date:** 2026-11-30
- **Spec requirement:** [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md) & [07-perception-fusion-planning.md](../specs/2026-11-27-bird-guided-blind-jump/07-perception-fusion-planning.md) ("Test existing models first, then build our own")
- **Candidate:** `leggedrobotics/elevation_mapping_cupy` (`ros2` / Jazzy branch)
- **Host:** Ubuntu 24.04 / Pop!_OS 24.04, ROS 2 Jazzy, Python 3.12.3, RTX 3080 (10 GB, driver 595.104.02)

## Gate Criteria & Measured Results

| # | Criterion | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Clean native ROS 2 Jazzy install/build without polluting system Python 3.12 or missing CUDA toolkit | **FAIL** | `apt-cache search elevation-mapping` returns no Jazzy binary package. `which nvcc` → absent (`NO_NVCC`), no `nvidia-cuda-*` apt packages installed, `python3 -c "import cupy"` → `ModuleNotFoundError`. Upstream `ros2` branch requires `pip install "numpy<2.0.0" simple-parsing cupy-cuda12x` into system Python 3.12 (Ubuntu 24.04 PEP 668 externally-managed env) plus building from source against CUDA 12 headers. |
| 2 | Multi-input variance fusion in a fixed, gap-anchored `map` frame with per-cell `source` layer | **PARTIAL** | `elevation_mapping_cupy` uses a robot-centric scrolling window (`track_frame`) and lacks a native per-cell `source` layer, requiring 3 separate GPU instances (Dog-only, Bird-only, fused) to derive `source` and ablation maps. |
| 3 | Coexistence with `mujoco_sim_node` 4-camera EGL rendering on RTX 3080 (10 GB) at `RTF ≥ 0.90×` | **BLOCKED (by #1)** | Not executed because Criterion 1 failed. Furthermore, 3 CuPy GPU instances compete for the 10 GB VRAM budget, whereas a `10 m × 6 m @ 0.05 m` (`200 × 120 = 24,000` cells) C++ `grid_map` node runs in `< 1 ms` on CPU with `0 MiB` VRAM. |

## Available Native Alternatives Verified on Host

- `ros-jazzy-grid-map-core 2.2.2`
- `ros-jazzy-grid-map-ros 2.2.2`
- `ros-jazzy-grid-map-msgs 2.2.2`
- `ros-jazzy-grid-map-rviz-plugin 2.2.2`
- `ros-jazzy-pcl-conversions 2.6.5`
- `ros-jazzy-tf2-sensor-msgs 0.36.23`

## Verdict

**FAIL on Criterion 1 → Switch immediately to the approved spec fallback:** custom C++ `rclcpp_components` fusion node (`elevation_fusion_node`) built directly on `grid_map_core` / `grid_map_ros` in `dog_bird_perception`.
