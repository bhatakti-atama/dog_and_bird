# Plan 3 Stage 1: End-to-End ORACLE Demo Verification Record

- **Date:** 2026-11-30
- **Branch / Commit:** `main` (`72bb80d`, squash-merged from `plan-3/sim-ros-bird`)
- **Mode:** **`ORACLE`** (development stand-ins `oracle_dog_pose` and `oracle_map`; **NOT** project evidence)
- **Verdict:** **PASS**

## What to look for
- [stage1_oracle_demo.gif](stage1_oracle_demo.gif) (634 KB, 42 frames, visibly stamped **ORACLE MODE**):
  - **Left:** Bird (`bird/gimbal_rgb`) hovering in companion buddy position (`z = 1.49 m`, `0.210 m` buddy XY error) tracking the Dog and its dorsal AprilTag.
  - **Right:** Dog (`dog/front_rgb`) walking ~1.5 m to the take-off edge (`x = 3.70 m`), pausing while `dog_commander` freezes `/fused_map` → `/dog/jump_map`, executing a standing jump across the 0.50 m / 0.15 m drop-down gap with **0 trunk/knee contact**, landing within `0.073 m` of `(4.95, 2.00)`, and holding stable for 2.0 s.

## Measured results
- **Jump action (`/dog/jump`):** `success=True`, `final_error=0.073 m`, `Landed and held stable for 2.0 s`
- **Strict 0-N trunk/knee contact:** `False` (zero contact during jump)
- **Ground-truth quarantine violations:** `0`
- **Bird buddy tracking:** `0.210 m` XY error at `z = 1.49 m`
- **Real-time factor (with all 4 EGL cameras live):** `1.02×`
- **EGL camera frame rate:** `15.5 Hz` (`bird_rgb`: 135, `bird_depth`: 136, `dog_rgb`: 135, `dog_depth`: 136 frames)
- **`/sim/reset` service:** PASS

## Test suites at branch tip
- `ros2_ws`: `colcon test` → **13 tests, 0 errors, 0 failures, 0 skipped** (`test_dc_motor`, `test_robot_config`, `test_bird_controller`, `test_cpp_vs_python_parity`, `test_planner_unit`, `test_gt_quarantine`).
- `training/`: `pytest tests/test_physics_parity.py tests/test_robot_config.py tests/test_walk_task.py` → **15 passed**.

## Regeneration
```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
python3 ros2_ws/src/dog_bird_bringup/scripts/stage1_e2e_verify.py \
  --media-dir docs/media/2026-11-30_plan-3-stage1-oracle
```
To launch interactively with RViz:
```bash
ros2 launch dog_bird_bringup stage1_sim.launch.py mode:=oracle rviz:=true
```
