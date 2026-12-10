# Plan 10b (Stage 8b) Baseline Gate — Go2 X Noise, Shadowed-Pit OOD, 4-Foot Hold & Payload Audit

- **Date:** 2026-12-10
- **Branch:** `plan-10/unified-rma-go2x`
- **Script:** `training/eval/plan10_baseline_gate.py` (`--trials 10 --seed 42`)
- **Raw output:** `.agents/runs/plan-10b-unified-rma-go2x/baseline_gate.json`
- **Evaluated production policies (Stage 8a):** `rough_v4`, `stepup_v2`, `runup_clean_hurdle_v2`, `runup_clean_stepup_v1`, and `run_v5`.

---

## 1. Go2 X LiDAR-Only & Shadowed-Pit (`unc = 1.0`) Noise Audit (`0 kg` payload)

| Regime (Policy) | `edu_calibrated` 0-N (4-ft hold) | `go2x_lidar` 0-N (4-ft hold) | `raw_shadow_unc1` 0-N (4-ft hold) | Mean Energy (`edu`) | Max Power (`edu`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standing drop `0.45 m` (`rough_v4`) | `70%` (`70%`) | `80%` (`80%`) | **`0%`** (`0%`) | `462 J` | `2,495 W` |
| Standing step-up `+0.15 m` (`stepup_v2`) | `80%` (`60%`) | **`20%`** (`10%`) | **`0%`** (`0%`) | `464 J` | `2,669 W` |
| Run-up hurdle `0.90 m + 0.14 m` (`runup_clean_hurdle_v2`) | `90%` (`60%`) | **`50%`** (`30%`) | **`0%`** (`0%`) | `1,251 J` | `3,267 W` |
| Run-up step-up `+0.38 m` (`runup_clean_stepup_v1`) | `100%` (`40%`) | **`50%`** (`20%`) | **`0%`** (`0%`) | `987 J` | `2,658 W` |
| **Combined (`40` trials/profile)** | **`85.0%` (`57.5%`)** | **`50.0%` (`35.0%`)** | **`0.0%` (`0.0%`)** | — | — |

### Key Findings
1. **Go2 X LiDAR-only degradation (`85.0% → 50.0%`, `-35 pp`):** Elevated near-edge LiDAR sigma (`0.055 m`), cliff smear (`0.25 m`), near-edge holes (`8%`), and `±8 cm` longitudinal drift cut step-up and run-up success by `40–60 pp` (matching Stage 5's live Go2 X `60%` E2E gap).
2. **Raw shadowed-pit `unc = 1.0` OOD collapse (`0/40 = 0.0%`):** Without C++ uncertainty clamping, raw `unc = 1.0` hole spikes collapse all four specialist MLPs to `0%` (`38/40 body_contact`).
3. **Continuous 4-foot settle/hold gap (`57.5%` overall):** Even when policies clear the obstacle cleanly (`90–100%`), post-landing foot-tapping / micro-bounces leave continuous `>= 1.0 s` 4-foot hold at only `40–70%`.
4. **30 cm narrow beam (`run_v5`):** **`0%` (`0/10`)** — proprioceptive runner has no height-map input and steps off the beam.

---

## 2. Payload Degradation Audit (`0 / 2 / 4 kg` on `base_link`, `edu_calibrated`)

| Regime (Policy) | `0 kg` 0-N (4-ft hold) | `2 kg` 0-N (4-ft hold) | `4 kg` 0-N (4-ft hold) | Energy (`0 → 4 kg`) |
| --- | ---: | ---: | ---: | ---: |
| Standing drop `0.45 m` (`rough_v4`) | `70%` (`70%`) | `90%` (`90%`) | `60%` (`60%`) | `462 → 346 J`\* |
| Standing step-up `+0.15 m` (`stepup_v2`) | `80%` (`60%`) | `90%` (`70%`) | **`40%`** (`20%`) | `464 → 482 J` |
| Run-up hurdle `0.90 m + 0.14 m` (`runup_clean_hurdle_v2`) | `90%` (`60%`) | `80%` (`40%`) | **`40%`** (`20%`) | `1,251 → 1,140 J`\* |
| Run-up step-up `+0.38 m` (`runup_clean_stepup_v1`) | `100%` (`40%`) | `90%` (`50%`) | `80%` (`50%`) | `987 → 1,059 J` |
| **Combined (`40` trials/mass)** | **`85.0%` (`57.5%`)** | **`87.5%` (`62.5%`)** | **`55.0%` (`37.5%`)** | — |

\* Early `body_contact` terminations at `4 kg` truncate episode length, lowering average integrated energy. On clean jumps, standing jumps consume `~460 J`, run-up step-ups `~990 J`, and run-up hurdles `~1,250 J` (`~2.7×` standing jump), motivating energy-aware route ranking in `route_planner.py`.

---

## 3. Plan 10b Pass Criteria (Locked)

| Metric | Baseline (Current) | Plan 10b Target |
| --- | ---: | ---: |
| Unified CNN+GRU vs specialists (passing cells) | 4 separate MLPs | **`≤ 3 pp` regression** (`0%` drop-down regression) |
| Continuous 4-foot settle/hold (`>= 1.0 s`) | `57.5%` (`40–70%`) | **`≥ 95%`** |
| Go2 X LiDAR-only live `mode:=real` E2E | `60%` (Stage 5) / `50%` (split) | **`≥ 85%`** |
| Go2 EDU live `mode:=real` E2E | `80%` (Stage 5) | **`≥ 85%`** |
| C++ ONNX Runtime CNN+GRU latency (Ryzen 5 7600) | `0.15 ms` (MLP) | **`< 1.5 ms/step`** (`≥ 0.95×` RTF) |
| CPU–Warp recurrent ONNX parity | `< 2 cm` (MLP) | **`< 2.0 cm`** |
| Mechanical power ceiling | `3,000 W` | **`100% < 3,000 W`** |
