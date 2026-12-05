# Plan 12: Stage 10 — Active Learned Bird Perception, Diagonal/Chained Parkour, Sim-to-Real Hardening & Cloud Teardown

> **Status:** Draft (final plan of Milestone 2; follows Plan 11).

**Goal:** Complete Milestone 2 with field-grade Dog+Bird co-autonomy, sim-to-real robustness, statistical proof, and **full RunPod cloud & Network Volume teardown (`$0/mo` ongoing cost)**:
1. **Active Learned Bird Perception:** Replace fixed hover offsets in `bird_flight.py` with a **variance-minimizing / learned Bird viewpoint controller** that navigates around canyon walls and overhangs to drive landing-zone elevation variance below threshold and autonomously recovers from AprilTag occlusions.
2. **Diagonal & Chained Parkour:** Extend `unified_parkour_v1` and `dog_commander.py` for **diagonal jumps onto `±15°` banked/tilted landings** and **chained stepping-stone jumps** without full inter-jump stops.
3. **Sim-to-Real Hardening:** Train with full hardware domain randomization on RTX 5090 — **actuator latency (`10–30 ms`), motor torque/gear variance (`±10%`), foot friction (`0.3–1.2`), and payload (`0–4 kg`)** — across 3 seeds for **IQM + 95% CI** reporting.
4. **Mandatory Cloud Teardown:** Verify all final artifacts are safely in local `$DOGBIRD_DATA`, terminate all pods, **delete the Plan 9 50 GB RunPod Network Volume**, and verify `$0` active RunPod billing via read-back.

**Architecture:**
- **Active Bird Policy (`training/dogbird_training/tasks/bird_viewpoint.py`, `ros2_ws/src/dog_bird_planner/dog_bird_planner/bird_flight.py`):** Lightweight RL/MPC viewpoint policy selecting Bird `(vx, vy, vz, yaw_rate)` from local elevation variance map, obstacle proximity, and AprilTag visibility state; includes deterministic occlusion-recovery search sweep when AprilTag lock drops `> 0.5 s`.
- **Sim-to-Real & Chained Parkour (`training/`, `ros2_ws/src/dog_bird_sim/`):** Add configurable latency ring-buffer (`10–30 ms`), motor gain randomization, and friction scaling in both Warp training and C++ `mujoco_sim_node` (evaluation toggle `sim2real_perturb:=true`); train final multi-seed `unified_parkour_m2` on RTX 5090 via `config/runpod_plan12_burst.yaml`.
- **Cloud Teardown:** Automated verification checklist using `runpodctl pod list --all` and `runpodctl network-volume delete <RUNPOD_NETWORK_VOLUME_ID>` + `runpodctl network-volume list` read-back.

**Tech Stack:** RunPod RTX 5090 (32 GB) + Plan 9 Network Volume (deleted in Task 5), MuJoCo 3.11.0 + Warp, ONNX Runtime 1.22.0, ROS 2 Jazzy, Blender 4.x offline replay.

**Spec links:**
- [07-perception-fusion-planning.md](../specs/2026-11-27-bird-guided-blind-jump/07-perception-fusion-planning.md)
- [08-bird-flight.md](../specs/2026-11-27-bird-guided-blind-jump/08-bird-flight.md)
- [10-constraints-and-go2.md](../specs/2026-11-27-bird-guided-blind-jump/10-constraints-and-go2.md)
- [14-delivery-stages.md](../specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md)

**Plan series position:** Stage 10 / Plan 12 (final plan of Milestone 2).

**Demo at the end of this plan:** Live ROS 2 Jazzy `mode:=real` mission (`sim2real_perturb:=true`, `0` `/ground_truth/*` subs) across an occluded, banked (`±15°`), continuous-terrain parkour canyon: Bird actively maneuvers around canyon overhangs to resolve landing variance and re-acquires AprilTag after occlusion → Go2 executes diagonal & chained stepping-stone jumps + narrow beam + `+0.14 m` hurdle + `+0.35 m` step-up under actuator latency/friction/payload perturbations → `MISSION_COMPLETE`. Verified with `N = 30` live E2E + multi-seed IQM report + Blender showcase video + `< 1 MB` GIF + **$0/mo RunPod teardown confirmed**.

---

## Decisions in this plan

### Locked user decisions
1. **Mandatory storage de-provisioning:** Delete the temporary 50 GB RunPod Network Volume created in Plan 9 as the final task of Plan 12, confirmed by read-back (`runpodctl network-volume list` shows it gone).
2. **Scope:** Active Bird perception + AprilTag occlusion recovery + diagonal/banked & chained parkour + full sim-to-real domain randomization + multi-seed IQM proof.

### Agent-proposed defaults
1. **Sim-to-real perturbation ranges:** Actuator delay `15–25 ms` (1–2 control ticks at 50 Hz), motor torque scale `[0.90, 1.10]`, friction `[0.35, 1.15]`, payload `[0.0, 4.0] kg`.
2. **AprilTag occlusion recovery:** If AprilTag lock drops for `> 0.5 s` while Dog is moving, EKF coasts on leg-odom + IMU while Bird executes a bounded lateral/altitude re-acquisition arc (`±0.8 m`) before halting Dog at `2.0 s` if still occluded.

---

## Global Constraints

- **Stop points:** Go2 actuator/joint limits (`config/robots/go2_edu.yaml`), or Warp vs CPU MuJoCo discrepancy `> 2.0 cm` under latency/banked-slope jumps.
- **Ground-truth quarantine:** Zero `/ground_truth/*` subscriptions in `mode:=real`.
- **Cloud cost guard:** Plan 12 is NOT complete until Task 5 confirms **0 pods** and **0 temporary network volumes** remain on RunPod.
- **Git workflow:** Feature branch `plan-12/active-bird-sim2real`, squash-merged into `main` after pre-merge doc gate.

---

## Review Focus

1. **Bird collision with canyon overhangs during active viewpoint planning:**
   - *Pinned by:* `ros2_ws/src/dog_bird_planner/test/test_active_bird_viewpoint.py::test_bird_avoids_overhang_and_reduces_variance`.
2. **Chained stepping-stone timing without stance-settle timeout:**
   - *Pinned by:* `ros2_ws/src/dog_bird_planner/test/test_chained_parkour.py`.
3. **Actuator-latency parity between Warp training and C++ `mujoco_sim_node`:**
   - *Pinned by:* `training/tests/test_sim2real_parity.py::test_latency_buffer_matches_warp_within_2cm`.
4. **Verified cloud resource deletion:**
   - *Pinned by:* Task 5 read-back logs (`runpodctl pod list --all` and `runpodctl network-volume list`).

---

## Tasks

### Task 1: Baseline Gate — Occluded Overhangs, Banked/Chained Gaps & Sim-to-Real Perturbations

**Files:**
- Create: `training/eval/plan12_baseline_gate.py`
- Create: `docs/experiments/2026-12-05-plan-12-baseline-gate.md`

**Steps:**
- [ ] Measure Plan 11 policy degradation under `20 ms` latency, `±10%` torque, `0.4` friction, `±15°` banked landings, and fixed-hover Bird overhang occlusion.
- [ ] Commit: `test(training): record Plan 12 sim2real and active-perception baseline gate`.

### Task 2: Cloud Training Burst 4 (RTX 5090 `--queue`, 3 Seeds IQM) — Sim-to-Real + Banked/Chained Parkour + Active Bird Policy

**Files:**
- Create: `training/dogbird_training/tasks/bird_viewpoint.py`
- Modify: `training/dogbird_training/tasks/stand_jump.py` & `jump_mdp.py` (latency buffer, friction/torque/payload DR, `±15°` banked landings, chained stepping-stones)
- Create: `config/runpod_plan12_burst.yaml`
- Create: `training/tests/test_sim2real_parity.py`

**Steps:**
- [ ] Implement latency ring-buffer, DR terms, banked/chained terrain generators, and Bird viewpoint task.
- [ ] Run `python3 scripts/runpod_launch.py run --queue config/runpod_plan12_burst.yaml` (3 seeds → `cloud_gate.py` IQM + 95% CI).
- [ ] Verify `< 2 cm` CPU–Warp parity under latency + banked landings (`pytest training/tests/test_sim2real_parity.py -v`).
- [ ] Commit: `feat(training): add sim2real DR, banked/chained parkour, and active Bird viewpoint policy`.

### Task 3: ROS 2 Integration — Active Bird Control, AprilTag Occlusion Recovery & Sim-to-Real Eval Toggles

**Files:**
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/bird_flight.py`
- Modify: `ros2_ws/src/dog_bird_planner/dog_bird_planner/gap_analyzer.py` & `dog_commander.py`
- Modify: `ros2_ws/src/dog_bird_sim/src/mujoco_sim_node.cpp` (optional `sim2real_perturb:=true` latency/friction/payload toggles)
- Test: `ros2_ws/src/dog_bird_planner/test/test_active_bird_viewpoint.py`, `test_chained_parkour.py`

**Steps:**
- [ ] Integrate active variance-minimizing Bird viewpoint controller + AprilTag occlusion recovery sweep.
- [ ] Add diagonal/banked and chained-jump sequencing in `gap_analyzer.py` / `dog_commander.py`.
- [ ] Run full `colcon build && colcon test && colcon test-result --verbose`.
- [ ] Commit: `feat(ros2): wire active Bird perception, chained parkour, and sim2real toggles`.

### Task 4: Milestone 2 Final Proof (`N = 30` Live `mode:=real`), Blender Showcase & Pre-Merge Gate

**Files:**
- Create: `ros2_ws/src/dog_bird_sim/worlds/stage10_m2_showcase_canyon.xml`
- Create: `config/missions/stage10_m2_showcase.yaml`
- Create: `docs/experiments/2026-12-05-milestone2-evidence-report.md`
- Create: `docs/media/2026-12-05_plan-12-milestone2-showcase/README.md` + `< 1 MB` preview GIF
- Create: `docs/lessons/2026-12-05-plan-12-active-bird-sim2real.md`

**Steps:**
- [ ] Run `N = 30` live `mode:=real` (`20` Go2 EDU + `10` Go2 X LiDAR-only, `sim2real_perturb:=true`, `0` GT subs, `≥ 0.95×` RTF) + multi-seed IQM report.
- [ ] Render Milestone 2 Blender Cycles/EEVEE showcase video (`$DOGBIRD_DATA/videos/dog_and_bird_milestone2_showcase.mp4`) and `< 1 MB` preview GIF.
- [ ] Update `README.md`, `AGENTS.md`, `training/README.md`, and squash-merge `plan-12/active-bird-sim2real` into `main`.

### Task 5: Mandatory RunPod Cloud & Network Volume Teardown (`$0/mo` Verification)

**Steps:**
- [ ] Confirm all final `policy.onnx`, checkpoints, `manifest.json`, and `gate_summary.json` files from Plans 9–12 are present under local `$DOGBIRD_DATA`.
- [ ] Verify no pods remain running or stopped:
  ```bash
  python3 scripts/runpod_launch.py status
  # Delete any remaining pods: python3 scripts/runpod_launch.py terminate <POD_ID>
  ```
- [ ] Delete the temporary 50 GB RunPod Network Volume created in Plan 9 Task 0 and confirm removal by read-back:
  ```bash
  set -a && source .env.runpod && set +a
  runpodctl network-volume delete "$RUNPOD_NETWORK_VOLUME_ID"
  runpodctl network-volume list   # must NOT list dogbird-m2-sprint
  ```
- [ ] Remove `RUNPOD_NETWORK_VOLUME_ID` and `RUNPOD_DATA_CENTER_ID` from `.env.runpod` and record final total Milestone 2 RunPod spend in `docs/experiments/2026-12-05-milestone2-evidence-report.md`.
