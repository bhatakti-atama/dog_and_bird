# Stage 4 Verification Media: Full `mode:=real` Autonomous Mission

- **Date:** 2026-12-03
- **Branch:** `plan-6/survey-planner-mission`
- **Verdict:** **PASS** (Go2 EDU, Go2 X LiDAR-only, and Infeasible negative control — all in strict `mode:=real`, `0` `/ground_truth/*` runtime subscribers)

## Files

| File | Size | Description |
| --- | --- | --- |
| `stage4_mission_real.gif` | `932.1 KB` (`< 1 MB`, 65 frames) | 3-panel live `mode:=real` Go2 EDU mission: Bird RGB \| Dog RGB \| Top-down Coarse (`0.25 m`) + Source-colored Fine (`/fused_map`, `0.05 m`) + live `RouteDecision` HUD |

## What to look for in `stage4_mission_real.gif`

1. **Opening survey (`SURVEY`, `t = 0–11.4 s`):** Bird climbs to `z = 4.8 m`, sweeps the canyon across 3 hover waypoints to build `/bird/coarse_map` (`>1,600` cells), and descends back to `BUDDY`.
2. **Route A refusal (`REFUSE route_A`, `t = 18–23.4 s`):** Planner ranks shorter `route_A` #1 on the coarse map; Dog walks `route_A` until the gap-ahead detector triggers close-up scouting; fine `/fused_map` anchors at Gap A; Bird scouts and Planner refuses (`w = 0.85 m > 0.50 m` envelope max).
3. **Detour & Gap B acceptance (`JUMP route_B`, `t = 23.5–41.2 s`):** Dog detours safely back through plateau junction `(2.5, 0.0)` onto `route_B`; fine `/fused_map` re-anchors at Gap B; Bird scouts and Planner accepts (`w = 0.35–0.45 m <= 0.50 m`, `drop = 0.23–0.24 m`, `rough = 0.010–0.012 m`).
4. **Blind rough jump & GPS target (`MISSION_COMPLETE`, `t = 41.2–71.3 s`):** Bird re-acquires AprilTag in `BUDDY`, escorts Dog to take-off, scouts landing while Dog scans near edge, freezes `/fused_map -> /dog/jump_map`, switches to `JUMP_VANTAGE`, Dog clears Gap B with **0-N trunk/knee contact**, resumes walking (`JUMP_GO -> WALK`), and reaches the green GPS target pad within `0.34–0.36 m` (`≤ 1.0 m` spec).

## Verified Live `mode:=real` Runs & Test Suites

| Run / Suite | Result |
| --- | --- |
| Go2 EDU (`enable_dog_depth:=true`, `stage4_mission_canyon.xml`) | **PASS** — `MISSION_COMPLETE`, `0.362 m` GT target err, `0-N` contact, `1,623` coarse cells, `40.0 ms` Bird delay, `0.99×` RTF, `0` quarantine violations |
| Go2 X LiDAR-only (`enable_dog_depth:=false`, `stage4_mission_canyon.xml`) | **PASS** — `MISSION_COMPLETE`, `0.335 m` GT target err, `0-N` contact, `1,656` coarse cells, `40.0 ms` Bird delay, `0.99×` RTF, `0` quarantine violations |
| Infeasible negative control (`stage4_infeasible_canyon.xml`) | **PASS** — `MISSION_INFEASIBLE`, `[REFUSE(route_A), REFUSE(route_B), INFEASIBLE]`, `0` jumps attempted, `1,552` coarse cells, `0.98×` RTF, `0` quarantine violations |
| Full ROS 2 suite (`colcon test`, all 5 packages) | **50/50 PASS** (0 errors, 0 failures, 0 skipped) |
| Training + visibility non-GPU suite (`uv run python -m pytest -m "not gpu"`) | **79/79 + 5/5 = 84/84 PASS** |

## Regeneration

```bash
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
python3 ros2_ws/src/dog_bird_bringup/scripts/record_stage4_media.py \
  --out docs/media/2026-12-03_plan-6-stage4-mission/stage4_mission_real.gif
```
