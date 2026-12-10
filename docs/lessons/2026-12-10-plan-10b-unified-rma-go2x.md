# Lessons Learned — Plan 10b (Stage 8b: Unified CNN+GRU Parkour, Energy-Aware Routing & Go2 X Tuning)

**Date:** 2026-12-10
**Branch:** `plan-10/unified-rma-go2x`

## What Worked

1. **Full-episode GRU BPTT from `t = 0` (`chunk_len = 280`) + balanced 50/50 teacher/student replay buffer:**
   - `unified_parkour_v1` trained on random mid-episode 128-step slices initialized with `h_in = 0` and stalled at `10–40%`. Switching to full-episode prefixes from `t = 0` (`v2`) and a permanent 50/50 teacher anchor + student DAgger buffer (`v3`) cut `rma` loss from `0.0516 → 0.0076` and lifted `raw_shadow_unc1` from **`0.0% → 57.5%`** and `go2x_lidar` from **`50.0% → 62.5%`** (`stand_stepup_015` `20% → 70%`) in ~8 minutes locally on the RTX 3080 (`$0.00`).
2. **Settle-window action smoothing + `1.5×` settle loss weighting:**
   - Adding a light post-landing action-delta smoothness term (`smooth_weight = 0.02`) and `1.5×` loss weight after landing lifted conditional continuous `>= 1.0 s` 4-foot hold from **`67.6%` (specialist MLPs) → `97.2%`** (`≥ 95%` target).
3. **`OnnxPolicySlot` auto-detection in C++ `PolicyRunner`:**
   - Detecting `h_in` / `h_out` via ONNX Runtime input/output metadata let one clean C++ code path run both stateless MLP policies and stateful 2D CNN+GRU policies (`< 1.5 ms/step`, deterministic hidden-state reset across episodes/jumps/fall-recovery) with zero regressions across all 76 ROS 2 tests.
4. **Do NOT buffer stale LiDAR scans (`keep_last(4)`) or lower `lidar_sigma_m` (`0.018`):**
   - Live `mode:=real` verification on `ROS_DOMAIN_ID=77` caught that buffering `keep_last(4)` L1 LiDAR scans while running at `1.50 m/s` smeared the near edge (`0.95 m → 1.30 m`), causing a false refusal. Reverting to `keep_last(1)`, `lidar_sigma_m = 0.02`, and `0.01 / 0.01` EKF roll/pitch-rate covariance immediately restored exact `0.95 m` near-edge measurement and `100%` Jump 1 clearance on both Go2 EDU and Go2 X.
5. **Isolated `ROS_DOMAIN_ID` for live ROS 2 verification:**
   - Running live `mode:=real` tests with an explicit `ROS_DOMAIN_ID=77` completely eliminated `TF_OLD_DATA` and duplicate action-server interference when other ROS 2 processes exist on the host.

## What Still Needs Work (Carry-Forward to Plan 11/12)

1. **Pure supervised DAgger vs. on-policy RL fine-tuning:**
   - Supervised DAgger distillation into a single `2.05 MB` CNN+GRU beat the specialists on degraded/noisy/heavy-payload regimes (`raw_shadow_unc1`, `go2x_lidar`, `4 kg`), but still trailed on clean `edu_calibrated` (`57.5%` vs `85.0%`). Warm-starting PPO on RTX 5090 from `unified_parkour_v3/model_best.pt` is the clean path to match `≥ 85%` on clean terrains too; until then, keep the 6-policy specialist defaults in `stage7_real.launch.py`.
2. **Height-map-conditioned walking/narrow-beam policy:**
   - `run_v5` remains proprioceptive-only (`0/10` on `30 cm` narrow beam). Extending the CNN+GRU architecture to velocity-commanded walking on continuous `<hfield>` terrains fits naturally into Plan 11.
