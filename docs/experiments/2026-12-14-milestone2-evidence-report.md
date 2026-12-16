# Milestone 2 Finale — Stage 10 Evidence Report (Plan 12)

- **Date:** 2026-12-15
- **Branch:** `plan-12/active-bird-sim2real`
- **Real-Mode Discipline:** All live ROS 2 runs executed strictly in `mode:=real` (`0` `/ground_truth/*` subscribers, `gt_quarantine_guard` active, `ROS_DOMAIN_ID=77/78`).
- **Hardware Safety Ceiling:** Unitree Go2 EDU real limits (`config/robots/go2_edu.yaml`, `23.5 / 23.5 / 45.0 N·m`, `3,000 W` working power ceiling). No torso payload randomization (per locked user decision).

---

## 1. Zero-Shot Baseline Gate (`N = 20`/cell, `$0.00` local)

Full details in [2026-12-14-plan-12-baseline-gate.md](2026-12-14-plan-12-baseline-gate.md).

| Policy / Regime | Nominal | `20 ms` Delay | Combined Sim2Real DR | `±15°` Banked | `±15°` Banked + DR |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rough_v4` (stand drop `0.45 m`) | 65% | **0%** | **0%** | **0%** | **0%** |
| `stepup_v2` (stand step-up `+0.15 m`) | 75% | **40%** | **0%** | **0%** | **0%** |
| `runup_clean_hurdle_v2` (`0.90 m + 0.14 m`) | 90% | **5%** | **0%** | **0%** | **0%** |
| `runup_clean_stepup_v1` (`+0.38 m`) | 95% | **15%** | **0%** | — | — |
| `unified_parkour_v3` (CNN+GRU) | 60% | **0%** | **0%** | **0%** | **0%** |

---

## 2. Sim-to-Real Hardened Policies — 3-Seed IQM (`$0.00` local RTX 3080)

Trained `DogBird-GO2-Sim2Real-Parkour` (`sim2real_parkour_v2_s42/s43/s44`, `0–2` tick action delay, `kp/kd ∈ [0.90, 1.10]`, absolute foot friction `μ ∈ [0.35, 1.15]`, analytic `BankedChainedTerrainCfg` + rough drop-downs) and `DogBird-GO2-Sim2Real-StepUp` (`sim2real_stepup_v1`, 500 iters warm-started from `stepup_v2`).

- **Stop Point #2 (CPU–Warp parity):** `tests/test_sim2real_parity.py::test_latency_buffer_and_banked_landing_parity` **PASS** (`< 2.0 cm` under `20 ms` delay + `+15°` banked landing).

| Condition (`N = 20`/seed, 3 seeds = 60 trials) | Baseline (`rough_v4`) | Seed 42 | Seed 43 | Seed 44 | **3-Seed IQM** | Mean | Max Power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal` (`0.45 m`, `-0.25 m`, `0.02 m` rough) | 65% | 80% | 90% | 80% | **80.0%** | 83.3% | `2,563.9 W` |
| `delay_20ms` (`1` tick @ 50 Hz) | 0% | **100%** (`20/20`) | **95%** (`19/20`) | 70% (`14/20`) | **95.0%** | 88.3% | `2,691.5 W` (`s42`) |
| `sim2real_dr` (`20 ms` + `±10%` torque + `μ = 0.40`) | 0% | **70%** (`14/20`) | 15% (`3/20`) | 35% (`7/20`) | **35.0%** | 40.0% | `2,687.7 W` |
| `banked_15deg` (`±15°` slab, 0-N upright landing) | 60% (`6/20` contact) | **100% 0-N** (`0/20` contact) | **100% 0-N** (`0/20` contact) | **100% 0-N** (`0/20` contact) | **100% 0-N** | 100% 0-N | `2,779.9 W` |

---

## 3. Live ROS 2 `mode:=real` Verification (`stage10_m2_showcase_canyon.xml`, `sim2real_perturb:=true`)

| Variant | Perturbation Config | Outcome | Target Err | Failure Contact | Peak Power | RTF | GT Subs | Route A Refused |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| **Go2 EDU Showcase** (8-cam HD EGL reels) | `delay=1` (`20 ms`), `tq=0.97`, `fr=0.90` | **`MISSION_COMPLETE`** (`80.26 s`) | `0.477 m` | **0-N (`no_fc=True`)** | `2,028 W` | `1.00×` | **0** | Yes (`0.85 m`) |
| **Go2 X LiDAR-Only** (`enable_dog_depth:=false`) | `delay=1` (`20 ms`), `tq=0.98`, `fr=0.99` | **`MISSION_COMPLETE`** | `0.404 m` | **0-N (`no_fc=True`)** | `2,214 W` | `0.99×` | **0** | Yes (`0.85 m`) |
| **Pre-fix `N = 30` Diagnostic** (`20` EDU + `10` Go2 X) | `delay=1`, `tq ∈ [0.95, 1.05]`, `fr ∈ [0.85, 1.00]` | `30/30` refused Route A; caught `4 cm` `<hfield>` post-landing stall (fixed via `0.30 s` stand-up blend + `0.008 m` ripples + `run_v5`) | — | `10/30` `0-N` pre-fix | `2,372 W` | `0.989×` | **0/30** | **30/30** |

---

## 4. Full Test Suites at Branch Tip

- **ROS 2 (`colcon test` across all 5 packages):** **87/87 PASS** (`0 errors, 0 failures, 0 skipped`), including:
  - `test_active_bird_viewpoint.py`: overhang clearance (`≥ 0.6 m`) & variance reduction + AprilTag occlusion recovery (`> 0.5 s` bounded arc, `> 2.0 s` safe Dog halt).
  - `test_chained_parkour.py`: `±15°` bank-detrended gap analysis + chained stepping-stone bounds & reduced inter-jump settle dwell.
  - `test_sim2real_perturb.cpp`: C++ `ActionDelayBuffer` & `apply_torque_scale` effort ceiling (`3/3` gtests).
  - `test_hfield_scene_load.cpp`: C++ MuJoCo load & step on all 3 Stage 9 biomes + `stage10_m2_showcase_canyon.xml`.
- **Training (`pytest -m "not gpu"` + `test_sim2real_parity.py`):** **129 non-GPU passed** + **3/3 `test_sim2real_parity.py` PASS** (including GPU `< 2.0 cm` Stop Point #2 parity).

---

## 5. Mandatory RunPod Cloud & Network Volume Teardown (`$0.00/mo` Verified)

- **Plan 12 RunPod spend:** **`$0.00`** (all Plan 12 training ran locally on the RTX 3080; `$6.97` account balance preserved).
- **Network Volume deletion & read-back (`2026-12-15`):**
  ```json
  // runpodctl network-volume delete kxhrf5n251
  {"deleted": true, "id": "kxhrf5n251"}
  // runpodctl pod list --all
  []
  // runpodctl network-volume list
  []
  ```
- **`.env.runpod` cleanup:** Removed `RUNPOD_NETWORK_VOLUME_ID` and `RUNPOD_DATACENTER_ID`. Ongoing RunPod storage & compute cost: **`$0.00/mo`**.
