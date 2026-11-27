# Plan 1 review media: training foundations

- **Date:** 2026-11-27
- **Branch:** `plan-1/training-foundations`
- **Commit:** `377cbdeda4ec5f49121c7e8d29126d48d13f7293` (`377cbde`, "test(training): measure off-the-shelf Go2 PIE policy on our gap terrain")
- **Upstream:** parkour_mjlab `0e2cb60` (PIE policy `logs/rsl_rl/go2_pie/policy.onnx`), unitree_rl_mjlab `f954f6e`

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
