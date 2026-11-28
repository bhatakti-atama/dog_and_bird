# Plan 1 lessons: training foundations

- **Date:** 2026-11-27
- **Branch:** `plan-1/training-foundations`, merged into `main`
- **Plan:** [Plan 1](../superpowers/plans/2026-11-27-plan-1-training-foundations.md)
- **Verification record:** [docs/media/2026-11-27_plan-1-training-foundations_377cbde/](../media/2026-11-27_plan-1-training-foundations_377cbde/README.md) (PASS at `f511de2`, 28 tests; the suite has 30 since the 20 cm switch)
- **Detailed measurements:** [training/README.md](../../training/README.md)

This page covers what Plan 1 taught us, the problems we hit, what we should do about them, and
the questions still open. **Read it before writing Plan 2.**

## 1. Summary

Plan 1 built the training foundation. Each of the six tasks is done and tested:

| Task | Result |
| --- | --- |
| 1. Training environment | Python 3.11 uv environment with mjlab 1.6.0, MuJoCo 3.11.0 and torch 2.9.1, kept separate from ROS. A Go2 training run works |
| 2. Robot config | `config/robots/go2_edu.yaml` is the one place that defines the robot's limits. Tests fail if Unitree's model is ever stronger than it |
| 3. Gap terrain | `GapDropTerrainCfg`: take-off platform, pit, then a lower, uneven landing made of boxes (10 cm in the plan, 20 cm since 2026-11-28; see 2.2) |
| 4. Training task | `DogBird-GO2-GapSmoke` trains on our terrain |
| 5. Physics agreement | Training physics (MuJoCo Warp) and demo physics (CPU MuJoCo) land the robot within 0.2 cm of each other on 20 cm cells (0.016 cm on 10 cm cells) |
| 6. Off-the-shelf baseline | The released PIE parkour policy, measured on 32 of our gap and drop combinations |

A fresh reviewer checked the whole branch and found no critical problems. Its two important
findings were fixed. The rest are listed below.

## 2. What we learned

### 2.1 The robot's joint ranges: the spec sheet and Unitree's models disagree

Unitree's published spec sheet gives joint ranges that **disagree with every robot model
Unitree ships**: the go2_description URDF, `unitree_mujoco`, and `unitree_rl_mjlab`.

| Joint | Spec sheet | Unitree's models (now used) |
| --- | --- | --- |
| Hip | −48° to 48° | −60° to 60° |
| Thigh, front legs | −200° to 90° | −90° to 200° |
| Thigh, rear legs | −200° to 90° | −30° to 260° |
| Calf (knee) | −156° to −48° | −156° to −48° |

- **The thigh difference is about conventions, not strength.** Every thigh range spans 290°. The
  front thigh is the spec sheet mirrored, a sign flip. The rear thigh is shifted another 60°,
  because the URDF measures each leg from a different zero position.
- **The hip difference is real.** The models allow ±60°, against the spec sheet's ±48°.
- **Decision (yours):** use Unitree's URDF. As a result the config has separate `thigh_front`
  and `thigh_rear` groups, which Plan 3's C++ simulator must also read.
- **Torque:** the URDF lists 23.7 N·m for hip and thigh and 45.43 N·m for the knee. We use
  Unitree's training values, 23.5 and 45 N·m, which are slightly lower and so the safer choice.

**Lesson:** a manufacturer's spec sheet and its robot models can use different conventions.
Check numbers against the model files, not just the brochure. (This matches the standing rule
to verify claims against real specs and actual files.)

### 2.2 GPU memory, and a crash: 10 cm landing boxes were too many

With 10 cm landing boxes, the gap terrain fitted only 512 parallel robots. A follow-up
experiment ([training/experiments/gpu_memory/](../../training/experiments/gpu_memory/README.md))
measured what drives the cost:

| Setup | Shapes | 512 robots | 1024 robots | 2048 robots |
| --- | --- | --- | --- | --- |
| 10 cm boxes (the plan's default) | 11,068 | 6.7 GB | out of memory | – |
| **20 cm boxes (new default)** | 2,848 | 4.6 GB | **7.0 GB, 0.65 s per iteration** | out of memory |
| Flat landing, one box | 74 | 4.0 GB | 5.9 GB | 9.4 GB |
| Unitree flat walking (reference) | 57 | – | – | 2.5 GB |

- **The number of boxes matters:** fewer boxes means less memory and faster iterations. Only
  the 10 cm terrain was stuck at 512.
- **But most of the memory comes from the rough-terrain task setup itself.** Even a flat
  landing caps at 2048 robots, while Unitree's flat task fits 2048 in 2.5 GB. The two untested
  suspects are the constraint reservation (1500 per robot, against 300) and the two
  terrain-scanning sensors.
- **The 10 cm terrain also crashed at random,** about 1 run in 4: "Warp CUDA error 700: illegal
  memory access", inside MuJoCo Warp's ray-casting code behind our height sensor. We ruled out
  CUDA graphs, the cuBQL tree builder, and three known Warp bugs. The 20 cm terrain never
  crashed in 13 runs. The exact bug is still unknown
  ([training/experiments/warp_crash/](../../training/experiments/warp_crash/README.md)).
- **Decision (yours):** landing boxes are now 20 cm, and training uses **1024 robots**. Each foot
  still lands on its own random-height box; the landing just varies less finely.

**Lessons:**
1. Terrain detail costs GPU memory and stability, not only rendering. Build rough landings from
   as few shapes as the design allows.
2. Test a theory before believing it. Two plausible causes of the crash (cuBQL, then a known
   stack bug) were each disproved by a direct test.
3. A clean run proves little when a failure is intermittent. Measure the rate over repeated runs.

### 2.3 Training physics and demo physics agree, but only where we tested

Training runs on the GPU (MuJoCo Warp); the live demo will run on the CPU (MuJoCo) inside a
C++ node. A policy trained in one has to behave the same in the other.

- **Tested:** the robot dropped straight down onto the middle of a landing, then held still.
  The two engines agreed to within 0.016 cm on 10 cm cells, and within 0.19 cm on the current
  20 cm cells. Both are far inside the 2 cm limit.
- **Not tested:** a knee or the body hitting the landing's edge while moving forward, which is
  exactly how a jump fails. The reviewer probed that case (on the 10 cm terrain) and found the
  engines **diverged by up to 25 cm**. Both robots tumbled into the pit, so this may just be chaos: tiny differences
  growing fast in a fall. But MuJoCo Warp also warns that it generates at most one contact point
  for cylinder-on-box collisions, and the Go2's knees and hips are cylinders. So far we can't
  tell which it is.

**Lesson:** "the two engines agree" only means something for the situation tested. The
situation that matters most for jumping, edge strikes, is still unproven.

### 2.4 The off-the-shelf baseline: PIE walks into gaps rather than jumping them

PIE (from `parkour_mjlab`) is a released Go2 parkour policy trained with the real robot's
limits. It steers from a depth camera.

Success rate on our gaps (20 trials each, 1 m run-up at 1 m/s):

| Gap width | 0.05 m drop | 0.15 m drop | 0.25 m drop | 0.40 m drop |
| --- | --- | --- | --- | --- |
| 0.10 m | 15% | 100% | 100% | 100% |
| 0.20 m | 0% | 15% | 80% | 100% |
| 0.30 m | 0% | 0% | 5% | 95% |
| 0.40–0.80 m | 0% | 0% | 0% | 0% |

- **Best result:** a 0.30 m gap, and only with a 0.40 m drop. It clears **nothing at 0.40 m or
  wider**, which is the range the design needs.
- **Why deeper drops help:** PIE doesn't jump. It walks off the edge, and a deeper drop gives
  the body room to fall clear of the landing's near edge.
- **This is a generous upper reference.** PIE had a run-up; our Dog has to make a standing
  jump.
- **What it proves:** the design's rule is to test existing models first. PIE fails, so we have
  evidence that our own jump policy is needed.

### 2.5 How we judge success matters as much as the policy

The first sweep failed a trial if any part of the robot other than a foot touched the terrain.
The spec only rules out the trunk or the knee touching. The reviewer showed that the stricter
rule would even fail PIE on its own stairs, which it climbs: the lower shank brushes a stair
edge in runs that still finish.

- **Fixed:** the rule now follows the spec. It's coded once, in `is_failure_contact_geom`, and
  pinned by a test.
- **On our gaps the result barely changed** (two cells moved slightly), so PIE's failures there
  are real body and knee impacts.

**Lessons:**
1. Test a scoring rule on a case where the policy is known to succeed before trusting its
   failures.
2. Plan 2 must score our jump policy with the **same** function. Otherwise the comparison with
   PIE is meaningless.

### 2.6 Smaller lessons

- **mjlab has no `__version__` attribute.** Read versions from package metadata instead.
- **PIE renders a depth image every step,** so it needs an off-screen renderer. Running headless
  needs `MUJOCO_GL=egl`.
- **The plan guessed mjlab's interface names, and every guess was right.** The upstream code was
  still read before relying on them.
- **The torch download (about 3 GB with its CUDA libraries) timed out** at uv's default 30 s.
  Setting `UV_HTTP_TIMEOUT=600` fixed it.
- **Building the test robot through mjlab's own `Entity`,** not the raw model file, gave the
  physics check the same motors and contact settings as training. The raw model file has no
  motors at all.

## 3. Problems we hit

| # | Problem | Effect | What we did | Status |
| --- | --- | --- | --- | --- |
| 1 | `uv` not installed | Blocked setup | You installed it | Done |
| 2 | torch download timed out | Setup failed once | Longer timeout, documented | Done |
| 3 | Spec-sheet joint ranges ≠ Unitree's models | Planned stop point; a range test failed | You chose the URDF; config, tests, spec, plan and CLAUDE.md updated | Done |
| 4 | Out of GPU memory at 2048 and 1024 robots | Training capacity cut 4× | Measured the causes; switched to 20 cm boxes, so 1024 robots fit (7.0 GB) | Done. The rough-task setup cost is still untested |
| 5 | PIE scoring rule stricter than the spec | Baseline slightly under-rated | Rule fixed and calibrated, sweep re-run, both results kept | Done |
| 6 | README said the physics check covered edge contacts | Overclaim | Corrected; recorded as an open item | **Open:** edge test needed |
| 7 | Random crash: "Warp CUDA error 700: illegal memory access" | About 1 run in 4 on 10 cm boxes | Reproduced and narrowed to MuJoCo Warp's ray-casting code; gone on 20 cm boxes (0 in 13); upstream report drafted | Worked around; exact bug unknown |
| 8 | Training terrain has no border, and its rows sit end to end | Each landing runs into the next row's take-off (a step up of up to 0.4 m), and robots can fall off the sides | Recorded | **Open:** fix in Plan 2 |
| 9 | Optional "far lip" can rise above take-off height | A step up, against the drop-down-only rule | Recorded | Open, matters from Plan 5 |
| 10 | Motor-limit test reads Python constants, not the built robot | An upstream change could slip past | Recorded | Open, cheap to fix |
| 11 | PIE results file doesn't say why each trial failed | Harder to audit | Recorded | Open, cheap to fix |
| 12 | A commit landed on the wrong branch after the checkout was switched outside the session | Briefly confusing history | Commit copied to `main`; both branches verified | Done. Lesson: check the branch before each commit |
| 13 | Library folders show as untracked on `main` | Looks messy | Expected until Plan 1 merges | Goes away on merge |

## 4. What we should do

### Before writing Plan 2
1. ~~Find out what drives GPU memory.~~ **Done** (2026-11-28): 20 cm boxes, 1024 robots. If
   Plan 2 needs more, test lowering the constraint reservation (`njmax`, with an overflow check)
   and the height sensors' cost next.
2. **Decide whether 1024 parallel robots is enough for Plan 2.** If not, and the `njmax` test
   doesn't free enough memory, renting a cloud GPU (currently deferred) comes back into
   question.
3. **Fix the training terrain layout:** add a border, and stop landings running into the next
   row's take-off.

### During Plan 2
4. **Score the jump policy with `is_failure_contact_geom`,** the same rule used for PIE.
5. **Report results in the same table shape as PIE's** (gap width × drop), so the gain is
   visible at a glance.
6. **Plan for crashes in long training runs:** save checkpoints regularly and make sure training
   can resume, because of the intermittent Warp crash.
7. **Take the 15-minute fixes:** the far-lip guard, the motor-limit test on the built robot, and
   failure reasons in the PIE results file.

### Before Plan 3 (the C++ simulator and live demo)
8. **Add an edge-strike physics check.** Strike one knee or the body on an edge, hold the policy
   steady, and compare the two engines over a short window right after the impact, not just
   where the robot ends up. If they disagree beyond 2 cm, that's a stop point: never loosen the
   tolerance.
9. **Make the C++ simulator read the new config groups** (`thigh_front`, `thigh_rear`).

## 5. Things to think about

1. **Is the Go2 enough?** The design wants 0.4–0.8 m gaps from a standing start. Published work
   on robots this size reaches about 0.6 m, usually with a run-up. Plan 2 must measure the Go2's
   real standing-jump range before Stage 1 starts. If it falls short: shrink the scene, or
   evaluate the bigger As2. This decision is already in the plan sequence.
2. **How strict should "no contact" be?** Evaluation fails any trunk or knee touch, at any
   force. Unitree's training rule only ends an episode on a non-foot contact above 10 N.
   Training to one rule and scoring by another can confuse the policy. Decide whether Plan 2
   keeps them different on purpose.
3. **Is a comparison with PIE fair?** PIE had a run-up and isn't a jumping policy. Its table is a
   floor to beat, not a competitor. Say so wherever the comparison is shown.
4. **How far can we trust the two physics engines?** If the edge-strike check shows a real
   difference (not chaos), options include making the knee and hip collision shapes capsules
   or boxes, or training with noise that covers the gap. Each changes the robot model, so the
   motor-limit and joint-range checks must still pass afterwards.
5. **Reproducing the PIE environment:** it was installed without a lock file, and pulled in
   torch 2.15.0 unpinned. Freeze its package list into a file so the baseline can be re-run
   exactly.
6. **CI/CD later:** the 6 GPU tests (of 30) can't run on ordinary CI machines.
   `pytest -m "not gpu"` runs the other 24. Decide whether the GPU tests run on this PC as a
   self-hosted runner, or stay manual and get recorded in the media folders, as now.
7. **Media in git grows forever.** At under 1 MB per feature that's fine. If videos get longer
   or more frequent, move them to Git LFS.
8. **Where data lives:** training logs reach `~/dogbird_data` through a link inside the Unitree
   library folder. When the data moves to the spare `sda2` partition, update that one
   environment variable and the link.

## 6. Decisions on record

| Decision | Made by | Where it's recorded |
| --- | --- | --- |
| Joint ranges from Unitree's URDF | You | Spec `10-constraints-and-go2.md`, config, CLAUDE.md |
| 512 parallel robots as the default on gap terrain (superseded) | The plan's halving rule | `training/README.md` |
| 20 cm landing boxes and 1024 parallel robots | You, after the memory and crash experiments | `training/experiments/`, `terrains.py`, CLAUDE.md |
| Upstream crash report drafted but not filed | Waiting for you | `training/experiments/warp_crash/UPSTREAM_ISSUE_DRAFT.md` |
| The spec's trunk-or-knee contact rule for scoring | Final review | `offshelf/pie_gap_sweep.py`, `training/README.md` |
| The edge-strike physics check waits until before Plan 3 | Executor ruling | `training/README.md` open items |
| Review media in git as a stand-in for CI artifacts | You | CLAUDE.md, `docs/media/` |
| `main` created from the design branch | You | Git |
