#!/usr/bin/env python3
"""Plan 7b Task 1: Stage 5 split batch evaluation (N=100), 3-way map ablation, PIE baseline & strict-occluder stress slice.

Runs strictly in `--mode real` (mechanically refuses `--mode oracle`).
Produces in `--out-dir` (default `$DOGBIRD_DATA/eval/stage5_split`):
  - `ablation_results.csv`: per-world results for `fused`, `bird_only`, `dog_only` (`rough_v4`)
  - `pie_results.csv`: `parkour_mjlab` PIE baseline on the exact same N=100 terrain scenes
  - `occluded_stress_results.csv`: N=10 strict 0-hit `+0.14 m` occluder-wall stress slice (`eval_world_gen.py`)
  - `summary.json`: aggregated metrics, Wilson 95% CIs, hardware-safety stats, and real-map calibration RMSE
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

DEFAULT_DOGBIRD_DATA = Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data")))
DEFAULT_POLICY_ONNX = (
    DEFAULT_DOGBIRD_DATA / "logs/rsl_rl/go2_stand_jump_rough/rough_v4/2026-12-01_00-50-54_seg0/policy.onnx"
)
DEFAULT_OUT_DIR = DEFAULT_DOGBIRD_DATA / "eval/stage5_split"
PIE_VENV_PYTHON = TRAINING_DIR / "third_party/parkour_mjlab/.venv/bin/python"
PIE_ROOT = TRAINING_DIR / "third_party/parkour_mjlab"
PIE_SIM2SIM = PIE_ROOT / "deploy/pie/sim2sim"
PIE_ONNX = PIE_ROOT / "logs/rsl_rl/go2_pie/policy.onnx"

BASE_TAKEOFF_LENGTH = 3.0
TERRAIN_SIZE_Y = 4.0
EPISODE_STEPS = 300  # 6.0 s at 50 Hz
MOVED_BEFORE_GO_MAX = 0.10


@dataclass(frozen=True)
class EvalWorldSpec:
    world_id: int
    gap_width: float
    drop: float
    roughness: float
    approach_yaw_deg: float
    x_near_jitter: float
    occluder_lip_z_top: float | None
    seed: int


def sample_eval_worlds(num_worlds: int = 100, seed: int = 42) -> list[EvalWorldSpec]:
    """Sample randomized rough drop-down worlds strictly inside rough_v4's jumpable envelope."""
    rng = np.random.default_rng(seed)
    worlds: list[EvalWorldSpec] = []
    for i in range(num_worlds):
        worlds.append(
            EvalWorldSpec(
                world_id=i,
                gap_width=round(float(rng.uniform(0.30, 0.50)), 4),
                drop=round(float(rng.uniform(0.15, 0.25)), 4),
                roughness=round(float(rng.uniform(0.00, 0.02)), 4),
                approach_yaw_deg=round(float(rng.uniform(-20.0, 20.0)), 3),
                x_near_jitter=round(float(rng.uniform(-0.04, 0.04)), 4),
                occluder_lip_z_top=None,
                seed=int(seed + i),
            )
        )
    return worlds


def apply_ablation_mask(
    hgrid: np.ndarray,
    unc: np.ndarray,
    world_x: np.ndarray,
    near_edge_x: float,
    far_edge_x: float,
    ablation_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply 3-way map ablation mask matching PolicyRunner / map_synthesis near/far boundaries."""
    hg = np.asarray(hgrid, dtype=np.float32).copy()
    uc = np.asarray(unc, dtype=np.float32).copy()
    wx = np.asarray(world_x, dtype=np.float64)

    if ablation_mode == "fused":
        return hg, uc
    if ablation_mode == "bird_only":
        # Blank Dog's near-edge / take-off cells to unknown (1.0, 1.0).
        near_mask = wx <= (near_edge_x + 0.05)
        hg[near_mask] = 1.0
        uc[near_mask] = 1.0
        return hg, uc
    if ablation_mode == "dog_only":
        # Blank Bird's far-side / landing cells to unknown (1.0, 1.0).
        far_mask = wx >= (far_edge_x - 0.05)
        hg[far_mask] = 1.0
        uc[far_mask] = 1.0
        return hg, uc
    raise ValueError(f"Unknown ablation_mode: {ablation_mode!r}")


def _export_world_xml(w: EvalWorldSpec, out_path: Path) -> Path:
    import mujoco
    from dogbird_training.terrains import GapDropTerrainCfg

    takeoff_len = BASE_TAKEOFF_LENGTH + w.x_near_jitter
    cfg = replace(
        GapDropTerrainCfg(),
        takeoff_length=takeoff_len,
        gap_width_range=(w.gap_width, w.gap_width),
        drop_range=(w.drop, w.drop),
        roughness_range=(w.roughness, w.roughness),
        far_lip_height=0.0,
        foothold_cell=0.20,
    )
    spec = mujoco.MjSpec()
    spec.modelname = f"stage5_w{w.world_id:03d}"
    spec.worldbody.add_body(name="terrain")
    cfg.function(0.0, spec, np.random.default_rng(w.seed))
    spec.worldbody.add_light(pos=[cfg.size[0] / 2, cfg.size[1] / 2, 6.0], dir=[0, 0, -1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(spec.to_xml())
    return out_path


def _eval_single_trial(args: tuple[dict, str, str, str, dict]) -> dict:
    """Worker: run one CpuJumpRunner trial for a given world and ablation mode."""
    world_dict, scene_xml, policy_onnx, ablation_mode, synth_cfg_dict = args
    from dogbird_training.jump_rules import (
        STABLE_TIME_S,
        STILL_SPEED_MAX,
        TARGET_TOLERANCE_M,
        UPRIGHT_MIN,
    )
    from dogbird_training.map_synthesis import MapSynthesisCfg, make_cpu_map_noise_fn
    from dogbird_training.sim2sim import CpuJumpRunner

    w = EvalWorldSpec(**world_dict)
    takeoff_len = BASE_TAKEOFF_LENGTH + w.x_near_jitter
    near_edge_x = takeoff_len
    far_edge_x = takeoff_len + w.gap_width

    synth_cfg = MapSynthesisCfg(**synth_cfg_dict)
    base_noise_fn = make_cpu_map_noise_fn(
        synth_cfg,
        near_edge_x=near_edge_x,
        far_edge_x=far_edge_x,
        seed=w.seed * 17 + {"fused": 1, "bird_only": 2, "dog_only": 3}[ablation_mode],
        max_distance=5.0,
    )

    def _ablation_noise_fn(hgrid: np.ndarray, world_x: np.ndarray, world_y: np.ndarray):
        hg, uc = base_noise_fn(hgrid, world_x, world_y)
        return apply_ablation_mask(hg, uc, world_x, near_edge_x, far_edge_x, ablation_mode)

    runner = CpuJumpRunner(scene_xml=scene_xml, onnx_path=policy_onnx, map_noise_fn=_ablation_noise_fn)

    yaw_rad = math.radians(w.approach_yaw_deg)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    # Place Dog 0.30 m behind the near edge along -yaw; target 0.40 m past the far edge along +yaw.
    # For non-zero yaw, project along the heading so the Dog crosses the gap diagonally at approach_yaw_deg.
    to_x = near_edge_x - 0.30 * c
    to_y = TERRAIN_SIZE_Y / 2.0 - 0.30 * s
    span_along_heading = (w.gap_width / max(0.5, c)) + 0.40
    tgt_x = near_edge_x + span_along_heading * c
    tgt_y = TERRAIN_SIZE_Y / 2.0 + span_along_heading * s
    tgt_z = -w.drop

    runner.reset(
        base_xy_offset=(0.0, 0.0),
        yaw=yaw_rad,
        hold_time=0.5,
        target_world=(tgt_x, tgt_y, tgt_z),
        target_yaw=yaw_rad,
        origin=(to_x, to_y, 0.0),
    )

    moved_before_go = False
    stable_steps = 0
    stable_needed = int(round(STABLE_TIME_S / runner.step_dt))
    reached = False

    for _ in range(EPISODE_STEPS):
        runner.step()
        t = runner.step_count * runner.step_dt
        pos = runner.data.qpos[:3]
        if t < runner.hold_time - 1e-6:
            if float(np.linalg.norm(pos[:2] - runner.spawn_pos[:2])) > MOVED_BEFORE_GO_MAX:
                moved_before_go = True
        pos_err = float(np.linalg.norm(pos[:2] - runner.target_world[:2]))
        speed = float(np.linalg.norm(runner.data.qvel[:2]))
        upright = runner.upright() >= UPRIGHT_MIN
        over_landing = pos[0] > far_edge_x
        if over_landing and pos_err <= TARGET_TOLERANCE_M and upright and speed <= STILL_SPEED_MAX:
            stable_steps += 1
            if stable_steps >= stable_needed:
                reached = True
        else:
            stable_steps = 0

    final_pos = runner.data.qpos[:3]
    final_err = float(np.linalg.norm(final_pos[:2] - runner.target_world[:2]))
    final_upright = runner.upright() >= UPRIGHT_MIN
    no_failure_contact = not runner.had_failure_contact

    reasons: list[str] = []
    if not no_failure_contact:
        reasons.append("failure_contact")
    if moved_before_go:
        reasons.append("moved_before_go")
    if not final_upright:
        reasons.append("not_upright")
    if final_pos[0] <= far_edge_x:
        reasons.append("short_of_landing")
    if final_err > TARGET_TOLERANCE_M:
        reasons.append("pos_err")
    if not reached:
        reasons.append("unstable")

    success = (not reasons) and reached
    tel = runner.safety_telemetry
    return {
        "world_id": w.world_id,
        "mode": ablation_mode,
        "gap_width": w.gap_width,
        "drop": w.drop,
        "roughness": w.roughness,
        "approach_yaw_deg": w.approach_yaw_deg,
        "x_near_jitter": w.x_near_jitter,
        "occluder_lip_z_top": "" if w.occluder_lip_z_top is None else w.occluder_lip_z_top,
        "success": int(success),
        "no_failure_contact": int(no_failure_contact),
        "pos_err_m": round(final_err, 4),
        "stable_ok": int(reached),
        "upright_ok": int(final_upright),
        "peak_foot_grf_n": round(tel.peak_foot_grf_n, 2),
        "peak_foot_grf_bw": round(tel.peak_foot_grf_bw, 3),
        "peak_torque_pct": round(tel.peak_torque_pct, 2),
        "peak_vel_pct": round(tel.peak_vel_pct, 2),
        "peak_power_w": round(tel.peak_power_w, 2),
        "reasons": ";".join(reasons),
    }


def _run_pie_worker(manifest_path: Path, out_csv: Path) -> int:
    """Executed inside parkour_mjlab/.venv with MUJOCO_GL=egl."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(PIE_SIM2SIM))
    sys.path.insert(0, str(PIE_ROOT))
    import go2_pie_sim2sim as g  # noqa: E402
    import mujoco  # noqa: E402
    from dogbird_training.jump_rules import (  # noqa: E402
        STABLE_TIME_S,
        UPRIGHT_MIN,
        is_failure_contact_geom,
    )

    class _ContactWatch:
        def __init__(self, real_mj, model, terrain_body: int, bad_geoms: set[int]):
            self._mj = real_mj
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

    manifest = json.loads(manifest_path.read_text())
    onnx_path, _ = g.resolve_onnx_path(PIE_ONNX)
    policy = g.PieOnnxPolicy(onnx_path)

    rows: list[dict] = []
    real_mj = mujoco
    for item in manifest:
        w = item["world"]
        scene_xml = item["scene_xml"]
        takeoff_len = BASE_TAKEOFF_LENGTH + float(w["x_near_jitter"])
        gap_w = float(w["gap_width"])
        drop = float(w["drop"])
        yaw_rad = math.radians(float(w["approach_yaw_deg"]))

        def load_gap_scene_spec():
            scene = real_mj.MjSpec.from_file(scene_xml)
            scene.body("terrain").pos = (-takeoff_len, -TERRAIN_SIZE_Y / 2.0, 0.0)
            anchor = scene.worldbody.add_frame(name="training_go2_attachment")
            scene.attach(g._load_robot_spec(), prefix="", suffix="", frame=anchor)
            return scene

        g._load_reference_stairs_spec = load_gap_scene_spec
        g.mujoco = real_mj
        model, bindings = g.build_model("stairs")
        terrain_body = real_mj.mj_name2id(model, real_mj.mjtObj.mjOBJ_BODY, "terrain")
        bad_geoms = {
            gid
            for gid in range(model.ngeom)
            if is_failure_contact_geom(real_mj.mj_id2name(model, real_mj.mjtObj.mjOBJ_GEOM, gid) or "")
        }
        watch = _ContactWatch(real_mj, model, terrain_body, bad_geoms)
        g.mujoco = watch

        camera = g.DepthCamera(model, bindings.camera_id)
        base_id = real_mj.mj_name2id(model, real_mj.mjtObj.mjOBJ_BODY, "base_link")
        try:
            c, s = math.cos(yaw_rad), math.sin(yaw_rad)
            data = g.initialize_data(model, bindings, spawn_x=-1.0 * c)
            data.qpos[bindings.root_qpos_adr + 1] = -1.0 * s
            data.qpos[bindings.root_qpos_adr + 3] = math.cos(0.5 * yaw_rad)
            data.qpos[bindings.root_qpos_adr + 4] = 0.0
            data.qpos[bindings.root_qpos_adr + 5] = 0.0
            data.qpos[bindings.root_qpos_adr + 6] = math.sin(0.5 * yaw_rad)
            real_mj.mj_forward(model, data)

            policy.reset()
            runtime = g.Sim2SimRuntime(
                model, bindings, data, policy, camera, g.VelocityCommand(1.0, 0.0)
            )
            watch.bad_contact = False
            t_reach, outcome = None, None
            while outcome is None:
                runtime.step()
                t = float(data.time)
                x, z = float(data.qpos[0]), float(data.qpos[2])
                upright = float(data.xmat[base_id][8])
                if watch.bad_contact:
                    outcome = "failure_contact"
                elif t_reach is None:
                    if x > gap_w + 0.25:
                        t_reach = t
                    elif t > 8.0:
                        outcome = "did_not_reach" if z > -drop - 0.5 else "fell_in_gap"
                elif upright < UPRIGHT_MIN or x <= gap_w or z <= -drop - 0.5:
                    outcome = "unstable_after_landing"
                elif t - t_reach >= STABLE_TIME_S:
                    outcome = "success"
        finally:
            camera.close()

        success = outcome == "success"
        reasons = [] if success else [str(outcome)]
        rows.append(
            {
                "world_id": w["world_id"],
                "mode": "pie",
                "gap_width": gap_w,
                "drop": drop,
                "roughness": w["roughness"],
                "approach_yaw_deg": w["approach_yaw_deg"],
                "x_near_jitter": w["x_near_jitter"],
                "success": int(success),
                "no_failure_contact": int(not watch.bad_contact),
                "reasons": ";".join(reasons),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["world_id", "mode", "success"]
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return 0


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _summarize_mode(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    succ = sum(int(r["success"]) for r in rows)
    no_fc = sum(int(r["no_failure_contact"]) for r in rows)
    out: dict = {
        "n": n,
        "success_count": succ,
        "success_rate": round(succ / n, 4),
        "success_ci95": list(_wilson_ci(succ, n)),
        "no_failure_contact_rate": round(no_fc / n, 4),
    }
    if "pos_err_m" in rows[0]:
        errs = [float(r["pos_err_m"]) for r in rows]
        grf_bw = [float(r["peak_foot_grf_bw"]) for r in rows]
        grf_n = [float(r["peak_foot_grf_n"]) for r in rows]
        pwr = [float(r["peak_power_w"]) for r in rows]
        tq = [float(r["peak_torque_pct"]) for r in rows]
        vl = [float(r["peak_vel_pct"]) for r in rows]
        out.update(
            {
                "mean_pos_err_m": round(float(np.mean(errs)), 4),
                "median_pos_err_m": round(float(np.median(errs)), 4),
                "grf_bw_median": round(float(np.median(grf_bw)), 3),
                "grf_bw_p95": round(float(np.percentile(grf_bw, 95)), 3),
                "grf_bw_max": round(float(np.max(grf_bw)), 3),
                "grf_n_median": round(float(np.median(grf_n)), 1),
                "grf_n_p95": round(float(np.percentile(grf_n, 95)), 1),
                "power_w_median": round(float(np.median(pwr)), 1),
                "power_w_p95": round(float(np.percentile(pwr, 95)), 1),
                "power_w_max": round(float(np.max(pwr)), 1),
                "torque_pct_p95": round(float(np.percentile(tq, 95)), 2),
                "vel_pct_p95": round(float(np.percentile(vl, 95)), 2),
            }
        )
    return out


def _run_occluded_stress_slice(
    num_stress: int,
    seed: int,
    policy_onnx: Path,
    synth_cfg_dict: dict,
    tmp_dir: Path,
) -> list[dict]:
    """Run N strict 0-hit occluded worlds (+0.14 m lip via Plan 7a eval_world_gen.py) and log results."""
    if num_stress <= 0:
        return []
    sim_scripts = REPO_ROOT / "ros2_ws/src/dog_bird_sim/scripts"
    sys.path.insert(0, str(sim_scripts))
    from eval_world_gen import generate_eval_world  # noqa: E402

    rng = np.random.default_rng(seed + 9000)
    rows: list[dict] = []
    for i in range(num_stress):
        jitter = round(float(rng.uniform(-0.04, 0.04)), 4)
        xml_path, rep = generate_eval_world(
            tmp_dir / f"occ_stress_{i:02d}.xml",
            gap_width=0.45,
            drop=0.40,
            roughness=0.02,
            approach_yaw_deg=0.0,
            x_near_jitter=jitter,
            occluder_lip_z_top=0.14,
            seed=int(seed + 9000 + i),
        )
        assert rep.landing_lidar_hits == 0 and rep.landing_depth_hits == 0, rep
        # Note: build_stage2_scene uses takeoff_length = 4.0 + jitter, so adjust x_near_jitter by +1.0 for BASE_TAKEOFF_LENGTH=3.0
        w = EvalWorldSpec(
            world_id=i,
            gap_width=0.45,
            drop=0.40,
            roughness=0.02,
            approach_yaw_deg=0.0,
            x_near_jitter=round(1.0 + jitter, 4),
            occluder_lip_z_top=0.14,
            seed=int(seed + 9000 + i),
        )
        row = _eval_single_trial((asdict(w), str(xml_path), str(policy_onnx), "fused", synth_cfg_dict))
        row["near_edge_lidar_hits"] = rep.near_edge_lidar_hits
        row["landing_lidar_hits"] = rep.landing_lidar_hits
        row["landing_depth_hits"] = rep.landing_depth_hits
        row["bird_landing_hits"] = rep.bird_landing_hits
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 5 split evaluation harness (mode:=real ONLY).")
    ap.add_argument("--mode", type=str, default="real", help="Must be 'real'. Oracle mode is rejected.")
    ap.add_argument("--num-worlds", type=int, default=100)
    ap.add_argument("--num-occluded-stress", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--policy", type=Path, default=DEFAULT_POLICY_ONNX)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--skip-pie", action="store_true", help="Skip parkour_mjlab PIE comparison.")
    ap.add_argument("--pie-worker", nargs=2, metavar=("MANIFEST_JSON", "OUT_CSV"), default=None)
    args = ap.parse_args(argv)

    if args.pie_worker is not None:
        return _run_pie_worker(Path(args.pie_worker[0]), Path(args.pie_worker[1]))

    if args.mode.strip().lower() != "real":
        print(
            f"ERROR: Stage 5 split evaluation refuses --mode {args.mode!r}. "
            "Milestone 1 evidence MUST run strictly in --mode real (oracle mode is prohibited).",
            file=sys.stderr,
        )
        return 2

    from dogbird_training.map_synthesis import load_map_synthesis_cfg

    synth_cfg = load_map_synthesis_cfg()
    synth_cfg_dict = asdict(synth_cfg)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    worlds = sample_eval_worlds(num_worlds=args.num_worlds, seed=args.seed)
    print(f"[stage5_split] Sampling {len(worlds)} jumpable randomized worlds (seed={args.seed})...")

    with tempfile.TemporaryDirectory(prefix="stage5_split_") as tmp_str:
        tmp_dir = Path(tmp_str)
        scene_paths: list[Path] = []
        for w in worlds:
            scene_paths.append(_export_world_xml(w, tmp_dir / f"world_{w.world_id:03d}.xml"))

        # 1. Run 3-way map ablation (fused, bird_only, dog_only) in parallel.
        tasks = []
        for mode_name in ("fused", "bird_only", "dog_only"):
            for w, sp in zip(worlds, scene_paths):
                tasks.append((asdict(w), str(sp), str(args.policy), mode_name, synth_cfg_dict))

        print(f"[stage5_split] Running {len(tasks)} CPU MuJoCo ONNX trials across {args.workers} workers...")
        with mp.Pool(processes=max(1, args.workers)) as pool:
            ablation_rows = pool.map(_eval_single_trial, tasks)

        ablation_csv = args.out_dir / "ablation_results.csv"
        with ablation_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
            writer.writeheader()
            writer.writerows(ablation_rows)

        # 2. Run parkour_mjlab PIE baseline on the exact same N worlds.
        pie_rows: list[dict] = []
        pie_csv = args.out_dir / "pie_results.csv"
        if not args.skip_pie:
            if not PIE_VENV_PYTHON.is_file():
                raise FileNotFoundError(f"Missing parkour_mjlab venv python: {PIE_VENV_PYTHON}")
            manifest_path = tmp_dir / "pie_manifest.json"
            manifest_path.write_text(
                json.dumps([{"world": asdict(w), "scene_xml": str(sp)} for w, sp in zip(worlds, scene_paths)])
            )
            env = os.environ.copy()
            env["MUJOCO_GL"] = "egl"
            print(f"[stage5_split] Running parkour_mjlab PIE baseline on {len(worlds)} worlds (MUJOCO_GL=egl)...")
            subprocess.run(
                [str(PIE_VENV_PYTHON), str(Path(__file__).resolve()), "--pie-worker", str(manifest_path), str(pie_csv)],
                env=env,
                check=True,
            )
            with pie_csv.open("r", newline="") as f:
                pie_rows = list(csv.DictReader(f))

        # 3. Run strict 0-hit occluded stress slice via Plan 7a eval_world_gen.py.
        print(f"[stage5_split] Running {args.num_occluded_stress} strict 0-hit occluded (+0.14 m lip) stress worlds...")
        occ_rows = _run_occluded_stress_slice(
            args.num_occluded_stress, args.seed, args.policy, synth_cfg_dict, tmp_dir
        )
        if occ_rows:
            occ_csv = args.out_dir / "occluded_stress_results.csv"
            with occ_csv.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(occ_rows[0].keys()))
                writer.writeheader()
                writer.writerows(occ_rows)

    summary = {
        "mode": "real",
        "num_worlds": args.num_worlds,
        "num_occluded_stress": len(occ_rows),
        "seed": args.seed,
        "policy": str(args.policy),
        "map_calibration": {
            "dog_sigma_m": synth_cfg.dog_sigma_m,
            "bird_sigma_m": synth_cfg.bird_sigma_m,
            "cliff_smear_bias_m": synth_cfg.cliff_smear_bias_m,
            "cliff_smear_std_m": synth_cfg.cliff_smear_std_m,
            "freeze_pose_xy_std_m": synth_cfg.freeze_pose_xy_std_m,
            "freeze_pose_z_std_m": synth_cfg.freeze_pose_z_std_m,
        },
        "ablation": {
            m: _summarize_mode([r for r in ablation_rows if r["mode"] == m])
            for m in ("fused", "bird_only", "dog_only")
        },
        "pie": _summarize_mode(pie_rows) if pie_rows else {},
        "occluded_stress": _summarize_mode(occ_rows) if occ_rows else {},
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[stage5_split] Summary written to {summary_path}:")
    print(json.dumps(summary["ablation"], indent=2))
    if pie_rows:
        print("PIE:", json.dumps(summary["pie"], indent=2))
    if occ_rows:
        print("Occluded (+0.14 m lip) stress:", json.dumps(summary["occluded_stress"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
