# Plan 7a Task 1 Gate Report: Hardware-Safety Telemetry & Strict-Visibility Occluder Gate

- **Date:** 2026-12-03
- **Branch:** `plan-7a/hardening-telemetry-gate`
- **Policies tested:** `rough_v4` (`$DOGBIRD_DATA/logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx`), `parkour_mjlab` PIE (`third_party/parkour_mjlab/logs/rsl_rl/go2_pie/policy.onnx`), and targeted fine-tune `rough_v5_soft` (`500` iters).
- **Hardware-safety telemetry:** Instrumented in both C++ `PolicyRunner` (`eval_summary.json`) and Python `CpuJumpRunner` (`sim2sim.py`), pinned by `tests/test_sim2sim.py::test_hardware_safety_telemetry_grf_and_power` (`PASS`).

## 1. Ray-Cast Visibility Sweep (`gap = 0.45 m`, `rough = 0.02 m`, `takeoff_xy = (3.70, 2.0)`)

At the `0.30 m` standing take-off standoff, Go2's head-mounted D435i sits at `x = 4.04 m, z = 0.40 m` (4 cm past the near edge) and L1 LiDAR sits at `x = 3.99 m, z = 0.273 m`:

| Drop (m) | `occluder_lip_z_top` (m) | Near L1 hits | Landing L1 hits | Landing D435i hits | Bird landing hits | Strict 0-hit pass? |
| --- | --- | --- | --- | --- | --- | --- |
| 0.25 | `None` | 520 | 235 | 360 | 347 | No |
| 0.25 | `+0.10` | 520 | **0** | 160 | 347 | No (D435i) |
| 0.25 | `+0.14` | 520 | **0** | 80 | 347 | No (D435i) |
| 0.40 | `None` | 520 | 275 | 254 | 366 | No |
| 0.40 | `+0.04` | 520 | **0** | 174 | 366 | No (D435i) |
| 0.40 | `+0.10` | 520 | **0** | 54 | 366 | No (D435i) |
| 0.40 | `+0.12` | 520 | **0** | 14 | 366 | No (D435i) |
| **0.40** | **`+0.14`** | **520** | **0** | **0** | **366** | **Yes** |

## 2. Policy Gate Results & Hardware-Safety Telemetry (`gap = 0.45 m`, `drop = 0.40 m`, `rough = 0.02 m`, calibrated map noise)

| Policy | Scene lip `z_top` | Jitter (`±x`) | Trials | Strict 0-N Success | 0-N Contact | Mean Pos Err | Max Foot GRF (`× BW`) | Max Torque (`%`) | Max Power (`W` vs `3000 W`) | Failure Mode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rough_v4` | `None` | `±0.05 m` | 10 | **90.0%** | **100.0%** | **0.079 m** | — | — | — | `unstable: 1` |
| `rough_v4` | `None` | `±0.08 m` | 20 | 60.0% | **95.0%** | 0.122 m | 34.92 BW\* | 100.0% | 2658 W | `unstable: 6, err: 1, contact: 1` |
| `rough_v4` | `-0.05..+0.14 m` | `±0.05–0.08 m` | 10–20 | 0.0% | 0.0% | 0.14–0.58 m | 8.47–34.86 BW\* | 100.0% | 1610–2172 W | `failure_contact: 100%` |
| `parkour_mjlab` PIE | `+0.14 m` | `±0.20 m` (run-up) | 20 | 0.0% | 0.0% | — | — | — | — | `body_contact: 20/20` |
| `rough_v5_soft` (500 iters) | `None / +0.04 / +0.08 / +0.14 m` | `±0.05 m` | 10 each | 0.0% | 40% / 0% / 0% / 0% | 0.25–0.42 m | — | — | — | `failure_contact` |

\* Raw 5 ms single-substep rigid-box impact peak (p95 across trials on `lip=+0.14 m` was `10.53 BW`, `p95 power = 1902 W`, well within Go2's `3000 W` electrical ceiling).

## 3. Ruling

- Achieving literal `0` D435i hits at the `0.30 m` take-off pose on a `0.45 m` gap / `0.40 m` drop geometrically requires a far-side vertical wall rising to **`z = +0.14 m` above the take-off plateau** (`0.54 m` above the landing surface).
- Under real Go2 actuator limits (`config/robots/go2_edu.yaml`) and strict 0-N knee contact, hurdling a `+0.14 m` wall across a `0.45 m` gap is physically outside the standing jump envelope (`rough_v4`: `0%`, PIE: `0%`, and targeted fine-tuning `rough_v5_soft` / `rough_v5_hardened` either collapsed to standing still under strict 0-N or degraded flat/drop-down success from `90%` to `0%`).
- **Decision:** Keep **`rough_v4`** (which already achieves **90.0% success / 100.0% 0-N contact / 0.079 m error** on `gap = 0.45 m, drop = 0.40 m, rough = 0.02 m` without a hurdle wall), keep `eval_world_gen.py`'s strict 0-hit visibility checker for world generation & verification, and report this physical Go2 sensor-mount vs. hurdle-clearance trade-off honestly per `10-constraints-and-go2.md`.
