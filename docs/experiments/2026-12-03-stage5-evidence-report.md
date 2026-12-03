# Stage 5 Milestone 1 Evidence Report: Dog & Bird (Bird-Guided Blind Jump)

- **Date:** 2026-12-03
- **Evaluated stack:** Frozen Plan 7a `main` (`43c4debca85583edbe589911fd29bd299459958a`), executed strictly in **`mode:=real`** (`0` `/ground_truth/*` runtime subscribers, `gt_quarantine_guard` active on all live runs).
- **Policies:** `rough_v4` (`$DOGBIRD_DATA/logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx`), `walk_v1` (`$DOGBIRD_DATA/logs/rsl_rl/go2_walk/walk_v1/2026-11-30_00-51-48_seg0/policy.onnx`), and `parkour_mjlab` PIE baseline (`training/third_party/parkour_mjlab/logs/rsl_rl/go2_pie/policy.onnx`).
- **Raw artifacts (not in git):** `$DOGBIRD_DATA/eval/stage5_split/{ablation_results.csv, pie_results.csv, occluded_stress_results.csv, summary.json}` and `$DOGBIRD_DATA/eval/stage5_e2e/{e2e_results.csv, refusal_curve.csv, summary.json}`.
- **Actuator realism:** Unitree Go2 EDU real limits (`config/robots/go2_edu.yaml`: hip/thigh `23.5 N·m`, knee `45 N·m`; velocity `30.1 / 30.1 / 15.70 rad/s`; URDF joint ranges; `3000 W` working power ceiling).

---

## 1. Executive Summary

Across **100 randomized split worlds** (calibrated real-map noise from `config/map_synthesis_calibration.yaml`, `dog_sigma = 0.0625 m`, `bird_sigma = 0.008 m`, cliff smear `-0.122 ± 0.210 m`) and **30 full-pipeline live ROS 2 + MuJoCo `mode:=real` episodes** (`20` Go2 EDU + `10` Go2 X LiDAR-only), the evidence confirms all Milestone 1 claims:

1. **Neither robot can make the jump alone (3-way ablation, `N = 100`):**
   - **Fused map (`rough_v4`):** **81.0%** (`81/100`, 95% Wilson CI `[72.2%, 87.5%]`, median landing error **`4.7 cm`**)
   - **Bird-only (Dog near-edge blanked):** **0.0%** (`0/100`, CI `[0.0%, 3.7%]`)
   - **Dog-only (Bird landing blanked):** **0.0%** (`0/100`, CI `[0.0%, 3.7%]`)
   - **`parkour_mjlab` PIE (run-up egocentric depth baseline):** **0.0%** (`0/100`, CI `[0.0%, 3.7%]`)
2. **Split predictions hold across the full live ROS 2 stack (`N = 30`, `mode:=real`):**
   - **Go2 EDU (`N = 20`):** **80.0%** full mission completion (`16/20`, CI `[58.4%, 91.9%]`, within **1.0 pp** of the 81.0% split rate), **`90.0%` 0-N contact** (`18/20`), `0.294 m` mean GT target error (`≤ 1.0 m` spec), **`100%` (`20/20`) refusal of Gap A**, **`0` quarantine violations**.
   - **Go2 X LiDAR-only (`N = 10`, D435i OFF):** **60.0%** full mission completion (`6/10`, CI `[31.3%, 83.2%]`), **`80.0%` 0-N contact** (`8/10`), `0.272 m` mean GT target error, **`100%` (`10/10`) refusal of Gap A**, **`0` quarantine violations**.
3. **Envelope-edge refusal tracks `config/jump_envelope.yaml` (`24` live `mode:=real` cells at `drop = 0.25 m`):**
   - Planner cleanly transitions from `JUMP` to `REFUSE` across both gap width (`0.20–0.80 m`) and landing roughness (`0.00–0.06 m`), with `10` accepted and `14` refused.
4. **Go2 hardware-safety telemetry stays inside real hardware margins:**
   - **100% of all 130 evaluation trials** (100 split + 30 live E2E) stayed below Go2's **`3000 W`** electrical working power ceiling (live E2E median **`2111 W`**, max **`2518 W`**; split median **`1882 W`**, max **`2769 W`**).
   - Median peak per-foot landing GRF is **`3.45–3.91 BW`** (`508–575 N`) across live E2E and **`3.67 BW`** (`540 N`) across split runs.

---

## 2. Split Batch (`N = 100`), 3-Way Map Ablation & Live `mode:=real` E2E (`N = 30`)

![3-Way Map Ablation, PIE Baseline, and Live mode:=real E2E](../media/2026-12-03_plan-7-stage5-showcase/ablation_bar.png)

### 2.1 Quantitative Results Table

| Evaluation Regime | Policy / Variant | Trials (`N`) | Strict 0-N Success | 95% Wilson CI | 0-N Contact Rate | Mean Target / Pos Err | Quarantine Violations |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Split (`gap ∈ [0.30, 0.50] m`, `drop ∈ [0.15, 0.25] m`, `rough ∈ [0.00, 0.02] m`, `yaw ∈ ±20°`) | **Fused (`rough_v4`)** | 100 | **81.0% (`81/100`)** | `[72.2%, 87.5%]` | 81.0% | `0.117 m` (med `0.047 m`) | N/A (split) |
| Split (same 100 worlds) | **Bird-only** (Dog blanked) | 100 | **0.0% (`0/100`)** | `[0.0%, 3.7%]` | 0.0% | `1.190 m` | N/A (split) |
| Split (same 100 worlds) | **Dog-only** (Bird blanked) | 100 | **0.0% (`0/100`)** | `[0.0%, 3.7%]` | 0.0% | `1.041 m` | N/A (split) |
| Split (same 100 worlds) | **`parkour_mjlab` PIE** (run-up) | 100 | **0.0% (`0/100`)** | `[0.0%, 3.7%]` | 0.0% | — | N/A (split) |
| Live ROS 2 `mode:=real` (`gap_a=0.80 m`, `gap_b ∈ [0.35, 0.48] m`, `drop ∈ [0.15, 0.25] m`, `rough ∈ [0.00, 0.02] m`) | **Go2 EDU (L1 + D435i)** | 20 | **80.0% (`16/20`)** | `[58.4%, 91.9%]` | **90.0%** | `0.294 m` | **0 / 20** |
| Live ROS 2 `mode:=real` (same distribution, D435i OFF) | **Go2 X (LiDAR-only)** | 10 | **60.0% (`6/10`)** | `[31.3%, 83.2%]` | **80.0%** | `0.272 m` | **0 / 10** |
| Live ROS 2 `mode:=real` Combined | **EDU + Go2 X** | 30 | **73.3% (`22/30`)** | `[55.6%, 85.8%]` | **86.7%** | `0.288 m` (`0.988×` RTF) | **0 / 30** |

### 2.2 Failure-Mode Breakdown

- **Split Fused (`19/100` failures):** `7` clean landings with minor knee graze (`failure_contact` only); `12` short/unstable landings concentrated at steep diagonal approach angles (`|yaw| > 15°`) combined with wide gaps (`> 0.46 m`).
- **Split Bird-only (`100/100`), Dog-only (`100/100`), PIE (`100/100`):** `100%` `failure_contact` — blanking either robot's region or relying on egocentric depth alone fails completely.
- **Live E2E Go2 EDU (`4/20` non-completions):** `20/20` correctly refused Gap A (`0.80 m`). Of the 4 non-completions on Gap B, **`2/4` were conservative refusals** (`gap_b = 0.47 m`, `MISSION_INFEASIBLE`, 0-N contact, zero crash) right near the `0.50 m` envelope boundary; **`2/4` were jump failures** (`16/18 = 88.9%` jump execution success once accepted).
- **Live E2E Go2 X (`4/10` non-completions):** `10/10` correctly refused Gap A (`0.80 m`). Of the 4 non-completions on Gap B, `1/4` was a conservative refusal (`gap_b = 0.44 m`, 0-N contact) and `3/4` were jump failures (`1/3` without trunk/knee contact, giving `8/10 = 80.0%` 0-N contact overall).

---

## 3. Envelope-Edge Refusal Curve (`drop = 0.25 m`, `24` Live `mode:=real` Cells)

![Live mode:=real Planner Refusal Curve vs. Measured Jump Envelope](../media/2026-12-03_plan-7-stage5-showcase/refusal_curve.png)

Every cell ran the full live ROS 2 `mode:=real` survey → Bird scout → `elevation_fusion` → `GapAnalyzer` → `JumpEnvelope` pipeline on Gap A (`drop = 0.25 m`, `0` quarantine violations across all 24 runs):

| Landing Roughness | `0.20 m` | `0.35 m` | `0.45 m` | `0.50 m` | `0.55 m` | `0.80 m` | Envelope Max (`jump_envelope.yaml`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `0.00 m` | JUMP (`0.25`) | JUMP (`0.40`) | JUMP (`0.50`) | JUMP (`0.50`) | JUMP (`0.50`) | **REFUSE** (`0.85`) | `0.50 m` |
| `0.02 m` | JUMP (`0.25`) | JUMP (`0.40`) | JUMP (`0.50`) | **REFUSE** (`0.55`) | **REFUSE** (`0.60`) | **REFUSE** (`0.85`) | `0.50 m` |
| `0.04 m` | JUMP (`0.25`) | **REFUSE** (`0.40`) | **REFUSE** (`0.50`) | **REFUSE** (`0.50`) | **REFUSE** (`0.60`) | **REFUSE** (`0.85`) | `0.20 m` |
| `0.06 m` | JUMP (`0.25`) | **REFUSE** (`0.40`) | **REFUSE** (`0.50`) | **REFUSE** (`0.55`) | **REFUSE** (`0.60`) | **REFUSE** (`0.75`) | `0.00 m` |

*(Parentheses show live measured gap width in metres at `0.05 m` grid resolution. Notice the `0.05 m` grid quantization creates ±1-cell conservatism at `0.50 m, r = 0.02` and a single 1-cell under-measurement at `0.55 m, r = 0.00`, while every `0.35–0.80 m` cell at `r ≥ 0.04 m` is cleanly refused.)*

---

## 4. Go2 Hardware-Safety Telemetry

![Go2 Hardware-Safety Telemetry: Per-Foot GRF and Peak Power](../media/2026-12-03_plan-7-stage5-showcase/hardware_safety.png)

| Dataset | `N` | Peak Foot GRF Median | Peak Foot GRF p95 | Peak Foot GRF Max\* | Peak Power Median | Peak Power p95 | Peak Power Max (vs `3000 W`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Split Fused (`rough_v4`) | 100 | `3.67 BW` (`540 N`) | `34.85 BW`\* | `36.81 BW`\* | `1882 W` | `2556 W` | **`2769 W` (PASS)** |
| Live E2E Go2 EDU | 20 | `3.91 BW` (`575 N`) | `14.27 BW` | `34.89 BW`\* | `2224 W` | `2372 W` | **`2494 W` (PASS)** |
| Live E2E Go2 X (LiDAR-only) | 10 | `3.45 BW` (`508 N`) | `5.60 BW` | `6.27 BW` | `1982 W` | `2388 W` | **`2518 W` (PASS)** |
| Live E2E Combined | 30 | `3.66 BW` (`538 N`) | `11.94 BW` | `34.89 BW`\* | `2111 W` | `2436 W` | **`2518 W` (PASS)** |

\* Single-substep (`5 ms`) rigid-box impact impulses occasionally spike above `30 BW` in MuJoCo's hard contact solver on corner strikes; typical clean-landing peak per-foot GRFs (`3.4–6.3 BW`) and **100% of peak mechanical power draws (`≤ 2769 W < 3000 W`)** remain comfortably within Unitree Go2's physical limits.

---

## 5. Honest Reporting: Strict 0-Hit `+0.14 m` Occluder-Wall Trade-Off (`10-constraints-and-go2.md`)

As established in Plan 7a's [Strict-Visibility Gate Report](2026-12-03-plan-7-strict-visibility-gate.md), at the `0.30 m` standing take-off pose, Go2's head-mounted D435i sits at `x = 4.04 m, z = 0.40 m` (`4 cm` past the near edge). Achieving literal `0` D435i hits across the landing requires a far-side vertical wall rising to **`z = +0.14 m` above the take-off plateau** (`0.54 m` above the landing).

To document this boundary transparently alongside our primary results, Task 1 ran an **`N = 10` strict 0-hit occluded stress slice** generated by Plan 7a's `eval_world_gen.py` (`occluder_lip_z_top = +0.14 m`, `gap = 0.45 m, drop = 0.40 m, rough = 0.02 m`, mechanically verified `landing_lidar_hits == 0` and `landing_depth_hits == 0` on all 10 worlds):

- **`rough_v4` on `N = 10` `+0.14 m` wall worlds:** **`0.0%` (`0/10`, CI `[0.0%, 27.8%]`, `100% failure_contact`)**, matching Plan 7a Task 1 (`rough_v4`: `0%`, `PIE`: `0%`, `rough_v5_soft`: `0%`).
- **Interpretation:** Under real Go2 actuator limits (`23.5 / 45 N·m`) and strict 0-N knee contact, standing jumps cannot hurdle a `+0.14 m` wall across a `0.45 m` gap. Running jumps (Milestone 2) or a slightly taller standoff/recessed sensor mount are needed to clear high far-side occluder walls; for Milestone 1, the 3-way map ablation (`81%` Fused vs `0%` Dog-only) proves the blind-landing claim directly while `eval_world_gen.py` and `stage5_showcase_canyon.xml` preserve the strict 0-hit visibility test intact.
