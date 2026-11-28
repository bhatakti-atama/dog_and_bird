"""Baseline: parkour_mjlab's released Go2 PIE policy on our exported gap scenes.

Runs ONLY in parkour_mjlab's own environment (mjlab 1.2.0 / MuJoCo 3.5.0):

    MUJOCO_GL=egl third_party/parkour_mjlab/.venv/bin/python offshelf/pie_gap_sweep.py \
        --scenes "$DOGBIRD_DATA/offshelf/scenes"

It reuses PIE's sim2sim deployment unchanged (robot setup, depth camera, observation,
policy, and control loop from deploy/pie/sim2sim/go2_pie_sim2sim.py). Only the scene is
swapped: each exported gap scene replaces PIE's stairs scene, and the terrain is shifted so
the take-off edge is at x = 0 and the terrain is centred on y = 0.

Per trial the Go2 starts 1.0 m before the edge (random +/-0.2 m offset in x and y, seeded),
facing +x, commanded 1.0 m/s forward. A trial succeeds when all hold (design criteria;
"within 15 cm of the landing target" does not apply, PIE takes no target):
- no trunk or knee geom touches the terrain at any physics step (see is_failure_contact_geom:
  trunk = base and hip geoms, knee = thigh and upper-calf geoms; the lower shank and feet may
  touch, as they do when PIE climbs its own stairs);
- the base reaches the landing (x > gap_width + 0.25 m) within the time limit;
- for 2 s after that it stays upright (body z-axis . world z > 0.8), over the landing
  (x > gap_width), and above base z > -drop - 0.5.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import re
import sys
from pathlib import Path

import numpy as np

PIE_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "parkour_mjlab"
PIE_SIM2SIM = PIE_ROOT / "deploy" / "pie" / "sim2sim"
PIE_ONNX = PIE_ROOT / "logs" / "rsl_rl" / "go2_pie" / "policy.onnx"

TAKEOFF_LENGTH = 3.0  # GapDropTerrainCfg defaults, as written by scene_export
TERRAIN_SIZE = (8.0, 4.0)
START_BEFORE_EDGE = 1.0
START_JITTER = 0.2
COMMAND_SPEED = 1.0
REACH_MARGIN = 0.25
STABLE_TIME = 2.0
UPRIGHT_MIN = 0.8
TIME_LIMIT = 8.0
SCENE_RE = re.compile(r"gap_w(?P<w>[0-9.]+)_d(?P<d>[0-9.]+)\.xml$")
_TRUNK_GEOM = re.compile(r"^(base\d+|[FR][LR]_hip)_collision$")
_KNEE_GEOM = re.compile(r"^[FR][LR]_(thigh|calf1)_collision$")


def is_failure_contact_geom(name: str) -> bool:
    """Spec jump-failure rule: a trunk or knee geom touching the terrain fails the trial.

    Trunk: base and hip collision geoms. Knee: thigh and upper-calf (calf1) geoms.
    The lower shank (calf2) and the feet may touch the terrain.
    """
    return bool(_TRUNK_GEOM.match(name) or _KNEE_GEOM.match(name))


def _import_pie():
    sys.path.insert(0, str(PIE_SIM2SIM))
    sys.path.insert(0, str(PIE_ROOT))
    import go2_pie_sim2sim as g  # noqa: E402

    return g


class _ContactWatch:
    """Wraps mujoco.mj_step inside PIE's module to check contacts at every physics step."""

    def __init__(self, real_mujoco, model, terrain_body: int, bad_geoms: set[int]):
        self._mj = real_mujoco
        self._terrain_body = terrain_body
        self._bad = bad_geoms
        self._geom_body = model.geom_bodyid
        self.bad_contact = False

    def __getattr__(self, name):
        return getattr(self._mj, name)

    def mj_step(self, m, d, *args):
        self._mj.mj_step(m, d, *args)
        for i in range(d.ncon):
            g1, g2 = d.contact.geom1[i], d.contact.geom2[i]
            if (g1 in self._bad and self._geom_body[g2] == self._terrain_body) or (
                g2 in self._bad and self._geom_body[g1] == self._terrain_body
            ):
                self.bad_contact = True


def _run_scene(args: tuple[str, int, int]) -> dict:
    scene_path, trials, seed = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    g = _import_pie()
    import mujoco

    match = SCENE_RE.search(Path(scene_path).name)
    w, drop = float(match["w"]), float(match["d"])

    def load_gap_scene_spec():
        scene = mujoco.MjSpec.from_file(scene_path)
        scene.body("terrain").pos = (-TAKEOFF_LENGTH, -TERRAIN_SIZE[1] / 2, 0.0)
        anchor = scene.worldbody.add_frame(name="training_go2_attachment")
        scene.attach(g._load_robot_spec(), prefix="", suffix="", frame=anchor)
        return scene

    g._load_reference_stairs_spec = load_gap_scene_spec  # swap only the scene
    model, bindings = g.build_model("stairs")

    terrain_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    bad_geoms = set()
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if is_failure_contact_geom(name):
            bad_geoms.add(gid)
    watch = _ContactWatch(mujoco, model, terrain_body, bad_geoms)
    g.mujoco = watch

    onnx_path, _ = g.resolve_onnx_path(PIE_ONNX)
    policy = g.PieOnnxPolicy(onnx_path)
    camera = g.DepthCamera(model, bindings.camera_id)
    rng = np.random.default_rng(seed)
    control_dt = g.PHYSICS_DT * g.PHYSICS_STEPS_PER_CONTROL
    successes, reasons = 0, {}
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

    for _ in range(trials):
        dx, dy = rng.uniform(-START_JITTER, START_JITTER, size=2)
        data = g.initialize_data(model, bindings, spawn_x=-START_BEFORE_EDGE + dx)
        data.qpos[bindings.root_qpos_adr + 1] = dy
        mujoco.mj_forward(model, data)
        policy.reset()
        runtime = g.Sim2SimRuntime(
            model, bindings, data, policy, camera, g.VelocityCommand(COMMAND_SPEED, 0.0)
        )
        watch.bad_contact = False
        t_reach, outcome = None, None
        while outcome is None:
            runtime.step()
            t = float(data.time)
            x, z = data.qpos[0], data.qpos[2]
            upright = float(data.xmat[base_id][8])  # body z-axis . world z
            if watch.bad_contact:
                outcome = "body_contact"
            elif t_reach is None:
                if x > w + REACH_MARGIN:
                    t_reach = t
                elif t > TIME_LIMIT:
                    outcome = "did_not_reach" if z > -drop - 0.5 else "fell_in_gap"
            elif upright < UPRIGHT_MIN or x <= w or z <= -drop - 0.5:
                outcome = "unstable_after_landing"
            elif t - t_reach >= STABLE_TIME:
                outcome = "success"
        reasons[outcome] = reasons.get(outcome, 0) + 1
        successes += outcome == "success"

    camera.close()
    return {
        "gap_width": w,
        "drop": drop,
        "trials": trials,
        "successes": successes,
        "success_rate": successes / trials,
        "reasons": reasons,
    }


def main() -> None:
    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=data_dir / "offshelf" / "pie_gap_sweep.csv")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    scenes = sorted(p for p in args.scenes.glob("gap_w*_d*.xml") if SCENE_RE.search(p.name))
    if not scenes:
        raise SystemExit(f"no gap scenes in {args.scenes}")
    jobs = [(str(p), args.trials, args.seed + i) for i, p in enumerate(scenes)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_run_scene, jobs)
    rows.sort(key=lambda r: (r["gap_width"], r["drop"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["gap_width", "drop", "trials", "successes", "success_rate"])
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in writer.fieldnames})
    for r in rows:
        print(f"w={r['gap_width']:.2f} d={r['drop']:.2f} "
              f"success={r['successes']}/{r['trials']} {r['reasons']}")
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
