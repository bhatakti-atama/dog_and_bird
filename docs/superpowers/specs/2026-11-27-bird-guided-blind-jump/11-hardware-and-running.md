# Hardware and how to run things

Part of the [Bird-Guided Blind Jump design](README.md).

**The machine (checked 2026-11-27)**

| Part | Spec |
| --- | --- |
| CPU | AMD Ryzen 5 7600: 6 cores / 12 threads, up to 5.1 GHz, AVX-512 |
| RAM | 30 GB, plus 20 GB swap (zram plus a swap partition) |
| GPU | NVIDIA RTX 3080, 10 GB; driver 595, which supports CUDA 13.2 |
| Disk | System NVMe, about 125 GB free after cleanup. An unmounted 472 GB ext4 partition (`sda2`) is available for project data if needed |
| OS | Pop!_OS 24.04 (noble), ROS 2 Jazzy, system Python 3.12 |

**How to run the workloads**
1. **Training and the live demo never run at the same time.**
   - Training (mjlab on MuJoCo Warp) and the demo's rendering would fight over the 10 GB of GPU memory.
   - Train in dedicated sessions, ideally overnight, with the simulator stack closed.
   - Size the number of parallel training environments to fit within the GPU memory, and leave headroom.
   - Thousands of parallel Go2 environments fit in 10 GB. The height-grid observation adds little.
2. **Training gets its own Python environment** (a venv, or uv), separate from ROS.
   - PyTorch's and Warp's CUDA pip wheels bundle CUDA, so there's no system CUDA toolkit to install. mjlab recommends Python 3.11 (3.10–3.13 supported). Use uv to pin 3.11 in this environment without touching the system's 3.12.
   - ROS nodes use Jazzy's system Python.
   - `parkour_mjlab` (the off-the-shelf baseline) pins older versions (mjlab 1.2.0, MuJoCo 3.5.0), so it gets a **third, separate environment**. It exchanges only MJCF scene files and CSV results with ours.
   - The boundary between the training environment and ROS is the exported ONNX policy file. Never install PyTorch, Warp, or mjlab into ROS's Python, or ROS packages into the training environment.
3. **CPU budget for the live demo** (6 cores):

   | Work | Cores |
   | --- | --- |
   | Physics + policy loop | 1 (fast single-thread performance suits this) |
   | Rendering + image publishing | 1–2 |
   | Perception | 1–2 |
   | Fusion, planning, and the rest | 1 |

   RViz runs on the GPU.
4. **Evaluation:**
   - **Perception and fusion error:** headless, with about 4–5 parallel rendering workers.
   - **Jump policy:** batched on the GPU in mjlab (MuJoCo Warp).
   - **End-to-end ROS runs:** 2–3 at a time, each with its own `ROS_DOMAIN_ID`, with the reset service between worlds.
5. **Disk budget:**
   - recorded runs with depth images take roughly 2 GB per minute;
   - PyTorch, Warp, and their CUDA libraries take about 5–8 GB;
   - evaluation frames and video footage add more.

   Record bags selectively, and keep large data under one data directory so it can move to `sda2` if the system drive fills.
6. **VLMs** don't fit alongside simulation and training on this GPU (see the non-goals).
7. **Renting GPUs is deferred.** Cloud GPU training is an option to decide on later ([Delivery stages](14-delivery-stages.md)). Everything assumes this PC for now.
8. **Native, not Docker.** Development runs natively on the installed Jazzy. Docker would add GPU, EGL-rendering, and display passthrough friction for no gain day to day. A Docker image for others to run the demo is an optional packaging step at the end. ("Container" elsewhere in this design means a ROS 2 component container, used only if measurement calls for it; see [Architecture](05-architecture.md).)
