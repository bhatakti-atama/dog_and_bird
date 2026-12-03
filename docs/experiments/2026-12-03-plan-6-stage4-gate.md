# Plan 6 Task 1 Gate Report: Stage 4 Mission World, Coarse Mapper Reuse & `rough_v4` Check

- **Date:** 2026-12-03
- **Branch:** `plan-6/survey-planner-mission`
- **Scene:** `ros2_ws/src/dog_bird_sim/scenes/stage4_mission_canyon.xml` (+ `stage4_infeasible_canyon.xml`)
- **Mission configs:** `config/missions/stage4_canyon.yaml`, `config/missions/stage4_infeasible.yaml`

## 1. Existing-Component Gate Criteria & Results

| Check | Candidate | Result | Verdict |
| --- | --- | --- | --- |
| Go2 joint-range & actuator compliance | `stage4_mission_canyon.xml` vs `config/robots/go2_edu.yaml` | `12/12` joints strictly inside URDF limits (`test_visibility_rule.py` `5/5` PASS) | **PASS** |
| Visibility rule on Gap B (`0.45 m`) | `check_scene_visibility()` (y-centered generalized) | Near-edge L1 `520` hits, Bird landing `292` hits; strict occluded variant (`lip_z_top=0.14 m`, `drop=0.40 m`): `0` L1 / `0` D435i landing hits | **PASS** |
| Jump policy on Gap B (`0.45 m / 0.25 m / 0.02 m`, calibrated noise) | `rough_v4` (`policy.onnx`) | `17/20` (`85%`, `mean_err = 0.069 m`) at `target = x_far + 0.45 m` (`4.90 m`), vs `15/20` (`75%`, `0.092 m`) at `x_far + 0.50 m` | **PASS** (proceed with `rough_v4`; no retraining required; sets planner default `landing_offset = 0.45 m`) |
| Coarse survey mapper reuse | Second `elevation_fusion_node` instance (`0.25 m` cells, `16 × 14 m`, `publish_hz: 2.0`) | Zero new C++ mapper needed; only needs `recenter()` + `require_dog_self_filter` toggle (Task 2), RTF verified live in Task 8 | **PASS** |

## 2. Key Takeaways Feeding Tasks 2–8
1. Generalized `check_scene_visibility()` in `build_stage2_scene.py` to center `y` bounds on `takeoff_xy[1]` so multi-lane canyon scenes (e.g., Route B at `y = -3.0`) are checked accurately.
2. `rough_v4` is most accurate when `landing_target` sits `0.45 m` past `x_far` (`mean_err = 0.069 m` vs `0.092 m` at `0.50 m`) with `takeoff_pose` at `0.30 m` behind `x_near` — adopted directly in Task 4's `gap_analyzer.py`.
3. `stage4_canyon.yaml` and `stage4_infeasible.yaml` contain **only** the GPS target pose, survey altitude, and candidate route waypoints (`route_A`, `route_B`) — zero gap coordinates or terrain geometry.
