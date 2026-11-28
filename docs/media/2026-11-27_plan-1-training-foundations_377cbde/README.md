# Plan 1 review media: training foundations

- **Date:** 2026-11-27
- **Branch:** `plan-1/training-foundations`
- **Commit:** `377cbdeda4ec5f49121c7e8d29126d48d13f7293` (`377cbde`, "test(training): measure off-the-shelf Go2 PIE policy on our gap terrain")
- **Upstream:** parkour_mjlab `0e2cb60` (PIE policy `logs/rsl_rl/go2_pie/policy.onnx`), unitree_rl_mjlab `f954f6e`

## Verification record

This folder is the evidence that the branch works, standing in for CI artifacts until CI/CD
exists.

| Check | Result |
| --- | --- |
| Media rendered at | `377cbde` (Task 6 commit) |
| Test suite at the branch tip `f511de2` | `cd training && uv run pytest -q`: **28 passed**, 5 warnings (2026-11-27, RTX 3080) |
| Commits from `377cbde` to `f511de2` | the PIE contact rule (CSV re-scored), docs, `.gitignore`. Nothing that changes what the media shows |
| **Verdict** | **PASS.** Plan 1's demo works: our gap terrain builds, and the PIE baseline was measured on it |

**Since then (`3abe81a`, 2026-11-28):** the terrain's landing cells changed from 10 cm to 20 cm,
by user decision, after a GPU-memory experiment and an intermittent MuJoCo Warp crash on 10 cm
cells (see `training/experiments/`). The PNG shows the old 10 cm cells. The PIE videos and CSVs
are unaffected: their scenes have roughness 0, so the landing is flat whatever the cell size.
This record stays valid for the commits it names. A render of the 20 cm terrain would need a new
folder.

What to look for:
- **`gap_terrain_rough_w0.80_d0.40.png`:** a flat grey take-off, a gap, then a lower, uneven blue
  landing. The landing must be below the take-off, never a step up.
- **`pie_success_w0.30_d0.40.mp4`:** the Go2 crosses the gap and keeps walking, upright, with no
  body or knee hitting an edge.
- **`pie_failure_w0.50_d0.15.mp4`:** the Go2 falls into the pit. This is the expected baseline
  result, and the reason we train our own jump policy.
- **`pie_gap_sweep.csv`:** no gap of 0.40 m or wider has any success. The best result is 0.30 m
  at a 0.40 m drop (19 of 20 trials).

## Files

| File | What it shows |
| --- | --- |
| `gap_terrain_rough_w0.80_d0.40.png` | Our gap terrain at its hardest: a 0.80 m gap, a 0.40 m drop, and a rough landing (±0.08 m, 10 cm cells, seed 3). The Go2 is on the take-off block |
| `pie_success_w0.30_d0.40.mp4` | PIE on a 0.30 m gap with a 0.40 m drop. It walks off the edge and lands upright. This is the best result in the sweep (19 of 20 trials succeeded) |
| `pie_failure_w0.50_d0.15.mp4` | PIE on a 0.50 m gap with a 0.15 m drop. It nose-dives into the pit, ending at z = −1.85 m (0 of 20 trials succeeded) |
| `pie_gap_sweep.csv` | Full baseline results, 32 scenes × 20 trials, scored with the spec's trunk-or-knee contact rule (from fix commit `7114206`) |
| `pie_gap_sweep_strict_rule.csv` | The first sweep, at `377cbde`, which failed a trial on any non-foot contact. Only two cells differ from the spec-rule results |
| `scene_rough_w0.80_d0.40.xml` | The exported MJCF scene behind the PNG |
| `render_pie.py` | The script that rendered these files |

Both videos: 5 s at 50 fps, a 960×540 tracking camera, start 1.0 m before the edge,
commanded 1.0 m/s, no start jitter. Rendered offscreen with MuJoCo 3.5.0 (EGL).

## Regenerate

From `training/`, at the commit above:

```bash
uv run python -c "from dogbird_training.scene_export import export_gap_scene; from pathlib import Path; export_gap_scene(0.80, 0.40, 0.08, seed=3, path=Path('scene_rough_w0.80_d0.40.xml'))"
MUJOCO_GL=egl third_party/parkour_mjlab/.venv/bin/python render_pie.py scene_rough_w0.80_d0.40.xml
```

`render_pie.py` writes to `~/dogbird_data/media/` and reads the sweep scenes from
`~/dogbird_data/offshelf/scenes/`. Copy the outputs into this folder to update it. Results and context: `training/README.md` on the branch.
