"""Baseline: parkour_mjlab Go2 PIE policy on Plan 8 exported step-up ledge scenes (strict 0-N)."""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dogbird_training.jump_rules import STABLE_TIME_S, UPRIGHT_MIN, format_reasons, is_failure_contact_geom  # noqa: E402
from offshelf.pie_gap_sweep import (  # noqa: E402
    COMMAND_SPEED,
    PIE_ONNX,
    REACH_MARGIN,
    START_BEFORE_EDGE,
    START_JITTER,
    TAKEOFF_LENGTH,
    TERRAIN_SIZE,
    TIME_LIMIT,
    _ContactWatch,
    _import_pie,
)

STEPUP_RE = re.compile(r"stepup_r(?P<r>[0-9.]+)_rough(?P<rough>[0-9.]+)_tr(?P<tr>[0-9.]+)\.xml$")


def eval_scene(scene_path: Path, trials: int, seed: int) -> dict:
    os.environ.setdefault("MUJOCO_GL", "egl")
    g = _import_pie()
    import mujoco

    m_re = STEPUP_RE.search(scene_path.name)
    rise = float(m_re["r"])
    rough = float(m_re["rough"])

    def load_stepup_spec():
        scene = mujoco.MjSpec.from_file(str(scene_path))
        scene.body("terrain").pos = (-TAKEOFF_LENGTH, -TERRAIN_SIZE[1] / 2, 0.0)
        anchor = scene.worldbody.add_frame(name="training_go2_attachment")
        scene.attach(g._load_robot_spec(), prefix="", suffix="", frame=anchor)
        return scene

    g._load_reference_stairs_spec = load_stepup_spec
    model, bindings = g.build_model("stairs")
    terrain_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    bad_geoms = {
        gid
        for gid in range(model.ngeom)
        if is_failure_contact_geom(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "")
    }
    watch = _ContactWatch(mujoco, model, terrain_body, bad_geoms)
    g.mujoco = watch

    onnx_path, _ = g.resolve_onnx_path(PIE_ONNX)
    policy = g.PieOnnxPolicy(onnx_path)
    camera = g.DepthCamera(model, bindings.camera_id)
    rng = np.random.default_rng(seed)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

    successes = 0
    reasons: dict[str, int] = {}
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
            x, z = float(data.qpos[0]), float(data.qpos[2])
            upright = float(data.xmat[base_id][8])
            if watch.bad_contact:
                outcome = "body_contact"
            elif t_reach is None:
                if x > REACH_MARGIN and z > rise + 0.12 and upright >= UPRIGHT_MIN:
                    t_reach = t
                elif t > TIME_LIMIT:
                    outcome = "did_not_reach"
            elif upright < UPRIGHT_MIN or x <= 0.0 or z < rise + 0.10:
                outcome = "unstable_after_landing"
            elif t - t_reach >= STABLE_TIME_S:
                outcome = "success"
        reasons[outcome] = reasons.get(outcome, 0) + 1
        successes += int(outcome == "success")

    camera.close()
    return {
        "rise": rise,
        "roughness": rough,
        "trials": trials,
        "successes": successes,
        "success_rate": successes / trials,
        "reasons": format_reasons(reasons),
    }


def main() -> None:
    data_dir = Path(os.environ.get("DOGBIRD_DATA", Path.home() / "dogbird_data"))
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, default=data_dir / "offshelf/plan8_stepup_scenes")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--out-csv", type=Path, default=data_dir / "offshelf/plan8_pie_stepup_gate.csv")
    args = p.parse_args()

    scenes = sorted(args.scenes.glob("stepup_*.xml"))
    rows = []
    for i, sc in enumerate(scenes):
        r = eval_scene(sc, args.trials, seed=200 + i)
        rows.append(r)
        print(
            f"PIE rise={r['rise']:.2f}m rough={r['roughness']:.2f}m: "
            f"{r['successes']}/{r['trials']} ({100*r['success_rate']:.1f}%) | {r['reasons']}"
        )
    with args.out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
