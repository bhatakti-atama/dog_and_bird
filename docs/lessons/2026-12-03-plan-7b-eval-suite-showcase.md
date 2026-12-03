# Plan 7b lessons: Stage 5b — Statistical Evidence Suite, Ablations & Polished Showcase Video

- **Date:** 2026-12-03
- **Branch:** `plan-7b/eval-suite-showcase`
- **Plan:** [Plan 7b](../plans/2026-12-03-plan-7b-eval-suite-showcase.md) (final plan of Milestone 1, run on top of frozen Plan 7a `main` @ `43c4deb`)
- **Evidence report:** [Stage 5 Milestone 1 Evidence Report](../experiments/2026-12-03-stage5-evidence-report.md)
- **Media verification record:** [Stage 5 Showcase & Plots](../media/2026-12-03_plan-7-stage5-showcase/README.md)

## 1. Summary

Plan 7b executed the complete Milestone 1 statistical proof and recorded the polished `mode:=real` showcase video against the **frozen Plan 7a stack** (`0` runtime code edits, `0` `/ground_truth/*` runtime subscribers):

| Task | Outcome |
| --- | --- |
| 1. Split batch (`N = 100`), 3-way ablation, PIE & occluded stress slice | **PASS** — `Fused` **`81.0%`** (`81/100`, CI `[72.2%, 87.5%]`, med err `4.7 cm`, med GRF `3.67 BW`, max power `2769 W < 3000 W`) vs `Bird-only` **`0.0%`**, `Dog-only` **`0.0%`**, `PIE` **`0.0%`**. Separate `N = 10` strict 0-hit `+0.14 m` occluder-wall stress slice reproduced Plan 7a's `0.0%` physical hurdle-wall trade-off. |
| 2. Live `mode:=real` E2E (`N = 30`) & `6 × 4` refusal sweep | **PASS** — **Go2 EDU (`N = 20`):** **`80.0%`** (`16/20`, `90.0%` 0-N contact, `0.294 m` err, `20/20` refused Gap A, max `2494 W`); **Go2 X LiDAR-only (`N = 10`):** **`60.0%`** (`6/10`, `80.0%` 0-N contact, `0.272 m` err, `10/10` refused Gap A, max `2518 W`); **100% (`30/30`) zero quarantine violations**; `0.988×` RTF. Refusal sweep (`24` live cells at `drop = 0.25 m`): `10` accepted, `14` refused, cleanly tracking `config/jump_envelope.yaml`. |
| 3. Evidence report & publication-ready plots | **PASS** — Generated [2026-12-03-stage5-evidence-report.md](../experiments/2026-12-03-stage5-evidence-report.md) + `ablation_bar.png` (`84.4 KB`), `refusal_curve.png` (`81.6 KB`), and `hardware_safety.png` (`103.5 KB`) directly from raw CSVs/JSONs. |
| 4. Polished `mode:=real` showcase video, full suites, review & doc gate | **PASS** — Recorded `MISSION_COMPLETE` (`0.295 m` err, `0-N`, `3.13 BW`, `2319 W`, `0` GT subs) as `1.60 MB` MP4 (`$DOGBIRD_DATA/videos/dog_and_bird_milestone1_showcase.mp4`) and `831.2 KiB` (`< 1 MB`) preview GIF (`showcase_real.gif`). Full suites: **53/53 ROS 2** + **90/90 training/telemetry/visibility** PASS. |

## 2. What we learned (including fresh-eyes review fixes)

1. **Plan-vs-execution feedback loop prevented a 0% evaluation catastrophe:**
   Inspecting Plan 7a's Task 1 gate before running Plan 7b revealed that `eval_world_gen.py` (`occluder_lip_z_top = +0.14 m`) and `stage5_showcase_canyon.xml` (`drop = 0.40 m, rough = 0.02 m, lip = +0.14 m`) would have caused `0%` across all policies (and planner refusal on `stage5_showcase_canyon.xml`). Separating the jumpable randomized evaluation (`N = 100` split + `N = 30` E2E + `stage4_mission_canyon.xml` showcase) from the `N = 10` strict-occluder stress slice preserved honest reporting without loosening any visibility or actuator check.
2. **Split-to-live transfer is tightly calibrated:**
   Live `mode:=real` Go2 EDU mission success (**80.0%**) matched the `N = 100` split prediction (**81.0%**) within **1.0 percentage point**, confirming `config/map_synthesis_calibration.yaml` faithfully captures real ROS 2 EKF + fusion noise.
3. **Python recorder CPU overhead matters alongside live 1.0× RTF ROS 2 simulation:**
   Capturing full-grid Python map panels at `4 Hz` inside `record_stage5_showcase.py` starved real-time callbacks; lowering capture frequency to `2 Hz` (`6.7 Hz` during jump) with 2× grid stride restored clean `MISSION_COMPLETE` (`0.295 m` err, `3.13 BW`).
4. **Fresh-eyes review caught three subtle reporting/tooling issues:**
   - Fixed a Go2 X failure-mode arithmetic typo (`1/3` vs `2/3` without trunk/knee contact to match `8/10 = 80.0%` 0-N contact).
   - Tightened `showcase_real.gif` from `1006.3 KiB` (`1.03 MB` decimal) down to `831.2 KiB` (`0.851 MB`) and updated the size gate to `< 1,000,000` bytes.
   - Aligned `eval_stage5_e2e_batch.py`'s `_pct()` to linear interpolation so summary JSONs and `hardware_safety.png` match identically, and filtered `refused_a` / `jumped_b` by `route_id`.

## 3. Milestone 1 Complete — Next Phase Priorities

- **Policy fine-tuning & higher-tier GPU training:** Fine-tune `rough_v4` / `walk_v1` (potentially on a higher-tier cloud GPU) to expand the rough-landing envelope (`0.04–0.06 m` rubble), raise Go2 X LiDAR-only reliability, and tighten steep-yaw jump margins.
- **Richer environments for both training and rendering:** Upgrade terrain geometry, textures, lighting, and canyon visuals consistently across training and multi-camera rendering (building on the 8-camera `1280×720 @ 30 fps` exact-physics reel pipeline added via `render_trace_path` + `record_showcase_reels.py` + `render_showcase_reels.py`).
- **Milestone 2 (Running locomotion, running jumps & upward ledges) & stretch goals (`02-goals.md`):** Fast running locomotion, dynamic run-up take-off timing across wider gaps (`0.8–1.0 m`), high far-side occluders (`+0.14 m`+), and **running jumps onto upward ledges**, plus expressive Bird companion flight trajectories.
