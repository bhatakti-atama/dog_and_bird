# Plan 1 lessons: training foundations

- **Date:** 2026-11-27
- **Branch:** `plan-1/training-foundations`
- **Plan:** [Plan 1](../superpowers/plans/2026-11-27-plan-1-training-foundations.md)
- **Verification record:** [docs/media/2026-11-27_plan-1-training-foundations_377cbde/](../media/2026-11-27_plan-1-training-foundations_377cbde/README.md) (PASS, 28 tests)
- **Detailed measurements:** [training/README.md](../../training/README.md)

This page covers what Plan 1 taught us, the problems we hit, what we should do about them, and
the questions still open. **Read it before writing Plan 2.**

## 1. Summary

Plan 1 built the training foundation. Each of the six tasks is done and tested:

| Task | Result |
| --- | --- |
| 1. Training environment | Python 3.11 uv environment with mjlab 1.6.0, MuJoCo 3.11.0 and torch 2.9.1, kept separate from ROS. A Go2 training run works |
| 2. Robot config | `config/robots/go2_edu.yaml` is the one place that defines the robot's limits. Tests fail if Unitree's model is ever stronger than it |
| 3. Gap terrain | `GapDropTerrainCfg`: take-off platform, pit, then a lower, uneven landing made of 10 cm boxes |
| 4. Training task | `DogBird-GO2-GapSmoke` trains on our terrain |
| 5. Physics agreement | Training physics (MuJoCo Warp) and demo physics (CPU MuJoCo) land the robot within 0.016 cm of each other |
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

### 2.2 GPU memory: our terrain cuts the number of parallel robots by 4×

| Task | Parallel robots | Result | Peak GPU memory | Time per training iteration |
| --- | --- | --- | --- | --- |
| Unitree flat walking | 2048 | Works | 2.5 GB (about 0.95 GB of it is training) | 0.42 s |
| Our gap terrain | 2048 | Out of memory | – | – |
| Our gap terrain | 1024 | Out of memory | – | – |
| Our gap terrain | **512** | **Works** | **6.8 GB** | **0.61 s** |

- **The likely cause, still unconfirmed, is the number of boxes.** Each terrain patch has about
  1,700 landing boxes, so the 6-patch training strip has about 10,000. MuJoCo Warp sizes its
  collision memory by the number of shapes times the number of robots.
- **Why it matters:** jump policies usually train with thousands of parallel robots. 512 may be
  too few to learn a jump, or may make it very slow.

**Lesson:** terrain detail costs GPU memory, not only rendering. A rough landing built from
small boxes is the most expensive way to make one.

### 2.3 Training physics and demo physics agree, but only where we tested

Training runs on the GPU (MuJoCo Warp); the live demo will run on the CPU (MuJoCo) inside a
C++ node. A policy trained in one has to behave the same in the other.

- **Tested:** the robot dropped straight down onto the middle of a landing, then held still.
  The two engines agreed to within 0.016 cm, far inside the 2 cm limit.
- **Not tested:** a knee or the body hitting the landing's edge while moving forward, which is
  exactly how a jump fails. The reviewer probed that case and found the engines **diverged by
  up to 25 cm**. Both robots tumbled into the pit, so this may just be chaos: tiny differences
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
| 4 | Out of GPU memory at 2048 and 1024 robots | Training capacity cut 4× | Fell back to 512, per the plan; recorded as the default | **Open:** cause unconfirmed |
| 5 | PIE scoring rule stricter than the spec | Baseline slightly under-rated | Rule fixed and calibrated, sweep re-run, both results kept | Done |
| 6 | README said the physics check covered edge contacts | Overclaim | Corrected; recorded as an open item | **Open:** edge test needed |
| 7 | One crash: "Warp CUDA error 700: illegal memory access" | 1 of 7 full test runs died | Didn't recur in 3 re-runs; recorded | **Open:** cause unknown |
| 8 | Training terrain has no border, and its rows sit end to end | Each landing runs into the next row's take-off (a step up of up to 0.4 m), and robots can fall off the sides | Recorded | **Open:** fix in Plan 2 |
| 9 | Optional "far lip" can rise above take-off height | A step up, against the drop-down-only rule | Recorded | Open, matters from Plan 5 |
| 10 | Motor-limit test reads Python constants, not the built robot | An upstream change could slip past | Recorded | Open, cheap to fix |
| 11 | PIE results file doesn't say why each trial failed | Harder to audit | Recorded | Open, cheap to fix |
| 12 | A commit landed on the wrong branch after the checkout was switched outside the session | Briefly confusing history | Commit copied to `main`; both branches verified | Done. Lesson: check the branch before each commit |
| 13 | Library folders show as untracked on `main` | Looks messy | Expected until Plan 1 merges | Goes away on merge |

## 4. What we should do

### Before writing Plan 2
1. **Find out what really drives GPU memory.** Measure memory at 512 and 1024 robots for:
   - flat ground with no boxes;
   - our terrain with 20 cm cells instead of 10 cm;
   - fewer terrain rows;
   - a landing built as a heightfield instead of boxes.

   Then pick the cheapest terrain that keeps the landing rough enough for the design.
2. **Decide how many parallel robots Plan 2 needs,** and check that against the measurements.
   If it can't be reached locally, renting a cloud GPU (currently deferred) comes back into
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
6. **CI/CD later:** the 6 GPU tests (of 28) can't run on ordinary CI machines.
   `pytest -m "not gpu"` runs the other 22. Decide whether the GPU tests run on this PC as a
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
| 512 parallel robots as the default on gap terrain | The plan's halving rule | `training/README.md` |
| The spec's trunk-or-knee contact rule for scoring | Final review | `offshelf/pie_gap_sweep.py`, `training/README.md` |
| The edge-strike physics check waits until before Plan 3 | Executor ruling | `training/README.md` open items |
| Review media in git as a stand-in for CI artifacts | You | CLAUDE.md, `docs/media/` |
| `main` created from the design branch | You | Git |
