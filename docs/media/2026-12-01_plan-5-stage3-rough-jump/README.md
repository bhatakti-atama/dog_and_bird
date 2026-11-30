# Stage 3 Rough-Landing Live `mode:=real` Verification Record

- **Date:** 2026-12-01
- **Branch:** `plan-5/rough-landings`
- **Source commit:** `28fc699` (prior to final doc commit)
- **Scene:** `ros2_ws/src/dog_bird_sim/scenes/stage3_rough_gap_050.xml` (`0.50 m` gap, `0.25 m` drop, `0.04 m` uneven 20 cm rubble)
- **Policies:** `rough_v4` (`$DOGBIRD_DATA/logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx`), `walk_v1` approach walker
- **Verdict:** **PASS**

## Media

![Stage 3 live mode:=real rough-landing jump](stage3_real_rough_jump.gif)

| File | Size | Contents |
| --- | --- | --- |
| `stage3_real_rough_jump.gif` | **738.9 KB** (`< 1 MB`, 38 frames) | Left: Bird `gimbal_rgb` (AprilTag lock + landing scout); Middle: Dog `front_rgb` approaching & jumping onto uneven 20 cm rubble; Right: live source-colored `/fused_map` (`Green` = Dog-only, `Blue` = Bird-only, `Cyan` = Both) |

## Live `mode:=real` E2E Results (`gt_quarantine_guard` alive, `0` `/ground_truth/*` subscribers)

| Variant | Jump Success | Failure Contact | Final GT Pos Err | Near / Landing RMSE | Bird Delay (p50) | RTF | Quarantine |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Go2 EDU** (`enable_dog_depth:=true`) | **PASS** (2.0 s hold) | **0-N** (`False`) | **0.085 m** (`≤ 0.15 m`) | `1.63 cm` / `1.19 cm` (`100%` cov) | `40.0 ms` | `1.04×` | `0` subs, `0` viols |
| **Go2 X** (`enable_dog_depth:=false`, LiDAR-only) | **PASS** (2.0 s hold) | **0-N** (`False`) | **0.129 m** (`≤ 0.15 m`) | `1.64 cm` / `0.94 cm` (`100%` cov) | `40.0 ms` | `1.00×` | `0` subs, `0` viols |

## Test Suites Run at Branch Tip

- **Training (CPU + GPU) & scene visibility:** `cd training && uv run python -m pytest -v ../ros2_ws/src/dog_bird_sim/test/test_visibility_rule.py tests/` → **112 passed, 0 failed** (including `test_rough_landing_live_jump_cpu_matches_warp`, `0.055 cm` live `rough_v4` parity).
- **ROS 2 full workspace:** `cd ros2_ws && source /opt/ros/jazzy/setup.bash && colcon test && colcon test-result --verbose` → **36 tests, 0 errors, 0 failures, 0 skipped**.

## Regeneration

```bash
cd ros2_ws && source /opt/ros/jazzy/setup.bash && source install/setup.bash
python3 src/dog_bird_bringup/scripts/stage3_real_e2e_verify.py --mode both
python3 src/dog_bird_bringup/scripts/record_stage3_media.py \
  --out ../docs/media/2026-12-01_plan-5-stage3-rough-jump/stage3_real_rough_jump.gif
```
