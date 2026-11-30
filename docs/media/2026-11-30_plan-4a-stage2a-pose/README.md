# Stage 2a Verification Media: Real AprilTag + Leg/IMU EKF Pose & Live L1 LiDAR

- **Date:** 2026-11-30
- **Source commit:** `6601472` (`main`)
- **Verdict:** **PASS** (real Dog pose estimation with `oracle_dog_pose` OFF; `oracle_map` temporary until Plan 4b)
- **Media:** [stage2a_real_pose_demo.gif](stage2a_real_pose_demo.gif) (`610.1 KB`, 44 frames, `< 1 MB`)

## What to look for

1. **Left panel (Bird RGB + AprilTag):** Skydio X2 tracks Go2's dorsal `tag36h11` ID 0 plate (green quad overlay from live `/bird/apriltag/detections`) at `12–15 Hz` throughout the 1.5 m approach, freeze, and 0.50 m standing jump.
2. **Middle panel (Dog Front RGB):** Go2 walks to the take-off edge and clears the 0.50 m / 0.15 m drop-down gap with **0 trunk/knee contact** (`failure_contact=False`).
3. **Right panel (Top-Down L1 LiDAR + Real EKF):** Live Unitree L1 LiDAR scan (`/dog/lidar/points`, `10.9 Hz`, `~1,612 pts/scan`, gold) transformed via real `/dog/odom`, with the real EKF trajectory (cyan) tracking ground truth (dashed grey) to **`1.7 cm`** at take-off and **`1.6 cm`** post-jump.
4. **Header banner:** Explicitly labelled `ORACLE MAP` (temporary stand-in until Plan 4b replaces `oracle_map`).

## Test Suite Results

- `colcon test` (`5` ROS 2 packages): **24/24 PASS** (`0` errors, `0` failures, `0` skipped)
- `pytest` (training non-GPU + scene visibility/loading): **75/75 PASS**
- `stage2a_pose_e2e_verify.py`: **PASS** (`0.017 m` take-off EKF err, `0.072 m` landing target err, `0` trunk/knee contact, `1.00×` RTF, `gt_quarantine_guard` alive with `0` unauthorized GT subscribers)

## Regeneration

```bash
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
python3 -s ros2_ws/src/dog_bird_bringup/scripts/record_stage2a_media.py \
  --out-gif docs/media/2026-11-30_plan-4a-stage2a-pose/stage2a_real_pose_demo.gif
```
