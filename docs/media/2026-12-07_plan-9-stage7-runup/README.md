# Plan 9 (Stage 7) — Run-Up Parkour, Fall Recovery & New Live Show Reels (2026-12-07)

## Preview GIF (`< 1 MB`)

![Stage 7 Run-Up Parkour & Autonomous Fall Recovery](stage7_runup_recovery.gif)

- **File:** `stage7_runup_recovery.gif` (`850.1 KiB`, 55 frames, `280×158`)
- **Full MP4:** `$DOGBIRD_DATA/videos/stage7_preview_demo.mp4` (`1,676 KB`, 325 frames, `640×360 @ 25 fps`)
- **Scene:** `ros2_ws/src/dog_bird_sim/scenes/stage7_runup_canyon.xml` (verified `0` Dog L1 LiDAR & `0` D435i hits on both blind landings)
- **What it shows (exact real Go2 DC-motor limits + calibrated map noise):**
  1. **Run-up blind jump over `0.90 m` gap + `+0.14 m` occluder lip (`runup_v1_s42`):** `0-N_clean=True`, landed at `x = 6.40 m`.
  2. **Injected side-roll tumble + autonomous self-righting (`recover_v2`):** recovered upright in **`0.5 s`**, peak power **`1,576.4 W`** (`< 3,000 W`).
  3. **High rough step-up onto `+0.38 m` finale ledge (`runup_v1_s42`):** reached `z = +0.14 m`, peak power **`2,815.9 W`** (`< 3,000 W`).

## New 8-Camera `1280×720 @ 30 fps` Live `mode:=real` Show Reels

- **Output directory (git-ignored):** `plan9_runup_reels/` (old `plan9_stage6_reels/` and `$DOGBIRD_DATA/videos/stage6_reels/` untouched)
- **Stack:** Full 5-policy `PolicyRunner` (`walk_rough_v2` + `rough_v4` + `stepup_v2` + `runup_v2` + `recover_v2`), `gt_quarantine_guard` active (`0` `/ground_truth/*` subscribers).
