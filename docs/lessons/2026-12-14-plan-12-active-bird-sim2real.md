# Lessons Learned — Plan 12 (Stage 10: Active Bird Perception, Banked/Chained Parkour, Sim-to-Real Hardening & Cloud Teardown)

**Date:** 2026-12-15  
**Branch:** `plan-12/active-bird-sim2real`  
**Milestone:** Milestone 2 Finale (all 10 stages verified in `mode:=real`, RunPod verified `$0.00/mo`)

## 1. Even 1 Tick (`20 ms`) of Actuator Latency Breaks Zero-Delay Policies
In Task 1's zero-shot baseline gate (`N = 20`/cell), adding just a single `20 ms` (`1` tick @ 50 Hz) action delay collapsed every existing Stage 8a/8b policy (`rough_v4: 65% → 0%`, `stepup_v2: 75% → 40%`, `runup_hurdle_v2: 90% → 5%`, `runup_stepup_v1: 95% → 15%`, `unified_drop_v3: 60% → 0%`). Training `DogBird-GO2-Sim2Real-Parkour` with `DelayedJointPositionAction` (`0–2` ticks), `motor_torque_gain` (`[0.90, 1.10]`), and absolute `foot_friction` (`[0.35, 1.15]`, no payload randomization per locked user decision) lifted 3-seed IQM under `20 ms` latency from **`0% → 95.0%`** (`sim2real_parkour_v2_s42`: `100%` `20/20`, `2,691.5 W < 3,000 W`) and `±15°` banked landings to **`0/60` body contacts** across all 3 seeds (`95–100%` upright 0-N landings), all trained locally on the RTX 3080 (`$0.00` RunPod spend).

## 2. Check Default MuJoCo Foot Friction Before Using `operation="scale"`
Go2's `*_foot_collision` geoms carry default sliding friction `0.60` (`priority = 1`). Using `operation="scale"` with `ranges=(0.35, 1.15)` inadvertently trained on `μ ∈ [0.21, 0.69]` (wet ice at the lower bound!) instead of `μ ∈ [0.35, 1.15]`. Switching to `operation="abs"` immediately stabilized low-friction training and lifted `sim2real_parkour_v2_s42` to `70%` (`14/20`, `2,379 W`) on combined `20 ms` delay + `±10%` torque + true `μ = 0.40`.

## 3. Copy `geom.quat` When Transferring Terrain Geoms into CPU MuJoCo
`CpuJumpRunner` (`sim2sim.py`) previously copied `type`, `size`, `pos`, and `rgba` from standalone MJCF scenes without copying `quat`, which silently flattened tilted/banked landing slabs. Preserving `g.quat` restored exact `< 2.0 cm` CPU–Warp parity on `+15°` banked landings under `20 ms` actuator delay (`test_latency_buffer_and_banked_landing_parity` PASS).

## 4. `4 cm` `<hfield>` Foot Wedging & Post-Jump `JUMP_GO → WALK` Handoff
On `4 cm` continuous `<hfield>` canyons with `0.015 m` ripples, `sim2real_parkour_v2_s42`'s steeper landing foot angle occasionally wedged Go2's `2.2 cm` foot sphere in a triangle trough (`55–60 BW` normal force), stalling `walk_rough_v2` in place after a clean `0-N` landing. Three fixes resolved this completely:
- Lowering `FALL_RECOVERY`'s exit height threshold from `0.28 m` to `0.24 m` in `policy_runner.cpp` (so `torque_scale < 1.0` never traps Go2 in recovery),
- Adding a `0.30 s` (15-step) `default_jnt_pos_` upright stand-up blend on `JUMP_GO → WALK` handoff in `policy_runner.cpp`, and
- Pairing `0.008 m` $C^1$-smooth `<hfield>` sand ripples with `run_v5` (`max_follow_vx=0.75`) and `sim2real_stepup_v1` (500-iter local RTX 3080 fine-tune, `$0.00`).

## 5. Mandatory Cloud Teardown Verified by Read-Back (`$0.00/mo`)
All Plan 12 training ran locally on the RTX 3080 (`$0.00` RunPod spend). We deleted the 50 GB RunPod Network Volume (`kxhrf5n251`, `EU-RO-1`), confirmed empty arrays `[]` on both `runpodctl pod list --all` and `runpodctl network-volume list`, and cleaned `RUNPOD_NETWORK_VOLUME_ID` / `RUNPOD_DATACENTER_ID` from `.env.runpod`.
