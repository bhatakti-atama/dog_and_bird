# Plan 11 Task 1 — `4 cm` Continuous `<hfield>` Parity & Zero-Shot Multi-Biome Gate

**Date:** 2026-12-14  
**Branch:** `plan-11/continuous-biomes-blender`  
**Verdict:**
- **CPU–Warp `<hfield>` Drop-Settle & Ray-Cast Parity:** **PASS** (`< 2.0 cm` drop-settle on all 3 biomes, `< 1e-4 m` ray-cast height grid parity)
- **CPU–Warp `<hfield>` Live-Jump Parity (Stop Point #2):** **ESCALATED & RESOLVED** (user-approved Option A: keep `4 cm` `<hfield>` for all CPU/ROS 2/Blender worlds; use box/hybrid Warp only if RL fine-tuning is needed)
- **Zero-Shot Multi-Biome Gate (`≥ 85%` strict 0-N):** **TRIGGER_TASK2** (`53.3–73.3%` mean across the 4 regimes on `4 cm` continuous `<hfield>`s)

---

## 1. Binary `<hfield>` Precision Finding

MuJoCo 3.11.0 internally downsamples 16-bit PNG heightfields to 8-bit (`8.5 mm` quantization error over a `2.5 m` elevation span). Switching exported `<hfield file="...">` assets to MuJoCo's native little-endian float32 binary format (`<ii` `nrow, ncol` + `<f4` `[nrow * ncol]`, implemented in `write_hfield_bin`) reduced quantization error to **`0.0 mm`** (bit-identical to in-memory `MjSpec.userdata`).

## 2. CPU vs MuJoCo Warp `<hfield>` Parity (`tests/test_hfield_parity.py`)

| Check | `desert_canyon` | `alpine_scree` | `urban_rubble` | Gate (`< 2.0 cm`) |
| --- | ---: | ---: | ---: | --- |
| 1000-step drop-settle (`4 cm` `<hfield>`) | **1.85 cm** | **0.52 cm** | **0.44 cm** | **PASS** |
| `height_grid` ray-cast (`mj_ray` vs Warp) | **< 0.01 cm** | — | — | **PASS** |
| Live jump (`rough_v4`, `1.4 s` rollout) | **9.72 cm** | — | — | **Stop Point #2 triggered** |

**Root cause of live-jump divergence:** During explosive takeoff push-off (steps 4–14), CPU MuJoCo's `sphere–hfield` narrowphase emits **`12–17` contacts** (3–4 overlapping prism triangles per Go2 foot sphere), whereas MuJoCo Warp's `ccd_hfield_kernel` emits **`3–6` contacts** (1–2 per foot). Even on a *flat* `4 cm` `<hfield>` (`to_r = 0.00`), this produces a `9.29 cm` landing offset (`15.30 cm` at `8 cm`, `5.80 cm` at `10 cm`).

**User-approved ruling (2026-12-14):** Keep `4 cm` continuous `<hfield>`s for all CPU MuJoCo / ROS 2 / Blender worlds, run the zero-shot gate in CPU MuJoCo, and use analytic box/hybrid terrains (`0.055 cm` CPU–Warp parity) whenever Warp RL training is run.

---

## 3. Zero-Shot Multi-Biome Evaluation (`eval/plan11_hfield_gate.py`, `N = 10` trials/cell)

Calibrated Go2 EDU map noise (`config/map_synthesis_calibration.yaml`), strict 0-N failure-contact rule, `4 cm` continuous `<hfield>` with rough takeoff (`±1.5 cm`) and rough landing (`±2.0–2.5 cm`).

| Regime | Policy | `desert_canyon` | `alpine_scree` | `urban_rubble` | Mean 0-N | Max Power (W) | Gate (`≥ 85%`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `stand_drop` (`0.50 m, -0.25 m`) | `rough_v4` | 60% | 50% | 70% | **60.0%** | 2,429 W | Trigger Task 2 |
| `stand_drop` (`0.50 m, -0.25 m`) | `unified_parkour_v3` | 40% | 50% | 20% | 36.7% | 2,348 W | — |
| `stand_stepup` (`0.04 m, +0.20 m`) | `stepup_v2` | 70% | 30% | 60% | **53.3%** | 3,111 W | Trigger Task 2 |
| `stand_stepup` (`0.04 m, +0.20 m`) | `unified_parkour_v3` | 50% | 20% | 60% | 43.3% | 2,393 W | — |
| `runup_hurdle` (`0.90 m + 0.14 m`) | `runup_clean_hurdle_v2` | 60% | 70% | **90%** | **73.3%** | 2,969 W | Trigger Task 2 |
| `runup_hurdle` (`0.90 m + 0.14 m`) | `unified_parkour_v3` | 70% | 80% | 80% | **76.7%** | 3,008 W | — |
| `runup_stepup` (`0.50 m, +0.35 m`) | `runup_clean_stepup_v1` | 80% | 70% | 50% | **66.7%** | 2,575 W | Trigger Task 2 |
| `runup_stepup` (`0.50 m, +0.35 m`) | `unified_parkour_v3` | 10% | 40% | 10% | 20.0% | 3,091 W | — |

**Diagnosis:** Existing policies drop `15–35 pp` on continuous `4 cm` `<hfield>`s primarily due to continuous local surface slopes/facets (`timeout` / `missed_target` on `alpine_scree` and `desert_canyon`) and `4 cm` sloped cliff lips (`body_contact` on `runup_stepup`). Proceeding to **Task 2** (`DogBird-GO2-HfieldParkour` + targeted multi-biome fine-tuning).
