"""Quarantine-clean recorder for frozen /dog/jump_map snapshots paired with static scene_xml terrain GT.

Saves paired (fused_map, gt_terrain) `.npz` and `.json` error statistics to `$DOGBIRD_DATA/real_maps/`
for calibrating Plan 5 rough-landing training-map synthesis. Subscribes ONLY to `/dog/jump_map` and
`/dog/odom` (zero `/ground_truth/*` ROS subscriptions, safe in `mode:=real`).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import numpy as np
import rclpy
from rclpy.node import Node

from grid_map_msgs.msg import GridMap
from nav_msgs.msg import Odometry

from dog_bird_bringup.oracle_map import build_oracle_grid_map


def _grid_layer_to_2d(msg: GridMap, layer_name: str) -> np.ndarray | None:
    if layer_name not in msg.layers:
        return None
    idx = msg.layers.index(layer_name)
    arr = msg.data[idx]
    if len(arr.layout.dim) < 2:
        return None
    cols = int(arr.layout.dim[0].size)
    rows = int(arr.layout.dim[1].size)
    # Column-major [col, row] -> shape (rows, cols) via Fortran order.
    return np.asarray(arr.data, dtype=np.float32).reshape((rows, cols), order="F")


def analyze_and_save_frozen_map(
    grid_map: GridMap,
    dog_odom: Odometry | None,
    scene_xml: str,
    output_dir: str | Path,
    tag: str = "real",
    takeoff_xy: tuple[float, float] = (3.70, 2.00),
    landing_xy: tuple[float, float] = (4.95, 2.00),
) -> tuple[Path, Path, dict]:
    """Compare frozen GridMap against static scene_xml terrain and save paired .npz + .json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    elev = _grid_layer_to_2d(grid_map, "elevation")
    var = _grid_layer_to_2d(grid_map, "variance")
    src = _grid_layer_to_2d(grid_map, "source")
    if elev is None:
        raise ValueError("GridMap missing 'elevation' layer")

    rows, cols = elev.shape
    res = float(grid_map.info.resolution)
    lx = float(grid_map.info.length_x)
    ly = float(grid_map.info.length_y)
    cx = float(grid_map.info.pose.position.x)
    cy = float(grid_map.info.pose.position.y)

    gt_elev = np.full((rows, cols), np.nan, dtype=np.float32)
    if scene_xml and Path(scene_xml).is_file():
        gt_msg = build_oracle_grid_map(scene_xml, resolution=res, length_x=lx, length_y=ly, center_x=cx, center_y=cy)
        gt_2d = _grid_layer_to_2d(gt_msg, "elevation")
        if gt_2d is not None and gt_2d.shape == elev.shape:
            gt_elev = gt_2d

    # Cell center coordinates (matching PolicyRunner & grid_map convention).
    wx = (cx + 0.5 * lx) - (np.arange(rows, dtype=np.float32) + 0.5) * res
    wy = (cy + 0.5 * ly) - (np.arange(cols, dtype=np.float32) + 0.5) * res
    wx_grid, wy_grid = np.meshgrid(wx, wy, indexing="ij")

    def _roi_metrics(x0: float, x1: float, y0: float, y1: float) -> dict:
        mask = (wx_grid >= x0) & (wx_grid <= x1) & (wy_grid >= y0) & (wy_grid <= y1)
        valid = mask & np.isfinite(elev)
        total = int(np.sum(mask))
        n_valid = int(np.sum(valid))
        cov = float(n_valid / total) if total > 0 else 0.0
        rmse = float("nan")
        if n_valid > 0 and np.any(valid & np.isfinite(gt_elev)):
            both_v = valid & np.isfinite(gt_elev)
            diff = elev[both_v] - gt_elev[both_v]
            rmse = float(np.sqrt(np.mean(diff * diff)))
        dog_c = int(np.sum(valid & (src == 1.0))) if src is not None else 0
        bird_c = int(np.sum(valid & (src == 2.0))) if src is not None else 0
        both_c = int(np.sum(valid & (src == 3.0))) if src is not None else 0
        return {
            "coverage": cov,
            "valid_cells": n_valid,
            "total_cells": total,
            "rmse_m": rmse,
            "dog_only_cells": dog_c,
            "bird_only_cells": bird_c,
            "both_cells": both_c,
        }

    near_m = _roi_metrics(takeoff_xy[0] - 0.25, takeoff_xy[0] + 0.28, takeoff_xy[1] - 0.35, takeoff_xy[1] + 0.35)
    land_m = _roi_metrics(landing_xy[0] - 0.35, landing_xy[0] + 0.35, landing_xy[1] - 0.35, landing_xy[1] + 0.35)

    dog_xyz = [0.0, 0.0, 0.0]
    if dog_odom is not None:
        p = dog_odom.pose.pose.position
        dog_xyz = [float(p.x), float(p.y), float(p.z)]

    stamp_ns = int(grid_map.header.stamp.sec) * 1_000_000_000 + int(grid_map.header.stamp.nanosec)
    wall_ms = int(time.time() * 1000)
    stem = f"frozen_{wall_ms}_{stamp_ns}_{tag}"
    npz_path = out_dir / f"{stem}.npz"
    json_path = out_dir / f"{stem}.json"

    np.savez_compressed(
        npz_path,
        elevation=elev,
        variance=var if var is not None else np.full_like(elev, np.nan),
        source=src if src is not None else np.full_like(elev, np.nan),
        gt_elevation=gt_elev,
        resolution=np.float32(res),
        length_x=np.float32(lx),
        length_y=np.float32(ly),
        center_x=np.float32(cx),
        center_y=np.float32(cy),
        dog_odom_xyz=np.asarray(dog_xyz, dtype=np.float32),
    )

    finite_src = src[np.isfinite(src)] if src is not None else np.asarray([], dtype=np.float32)
    summary = {
        "tag": tag,
        "stamp_ns": stamp_ns,
        "scene_xml": scene_xml,
        "npz_path": str(npz_path),
        "dog_odom_xyz": dog_xyz,
        "near_edge": near_m,
        "landing": land_m,
        "total_dog_only_cells": int(np.sum(finite_src == 1.0)),
        "total_bird_only_cells": int(np.sum(finite_src == 2.0)),
        "total_both_cells": int(np.sum(finite_src == 3.0)),
    }
    json_path.write_text(json.dumps(summary, indent=2))
    return npz_path, json_path, summary


class FrozenMapRecorder(Node):
    def __init__(self) -> None:
        super().__init__("frozen_map_recorder")
        default_dir = str(Path(os.environ.get("DOGBIRD_DATA", os.path.expanduser("~/dogbird_data"))) / "real_maps")
        self._output_dir = str(self.declare_parameter("output_dir", default_dir).value)
        self._scene_xml = str(self.declare_parameter("scene_xml", "").value)
        self._tag = str(self.declare_parameter("tag", "real").value)
        self._dog_odom: Odometry | None = None

        self.create_subscription(Odometry, "/dog/odom", self._on_odom, 10)
        self.create_subscription(GridMap, "/dog/jump_map", self._on_jump_map, 10)
        self.get_logger().info(f"frozen_map_recorder ready (output_dir={self._output_dir}, tag={self._tag})")

    def _on_odom(self, msg: Odometry) -> None:
        self._dog_odom = msg

    def _on_jump_map(self, msg: GridMap) -> None:
        npz_path, json_path, summary = analyze_and_save_frozen_map(
            msg, self._dog_odom, self._scene_xml, self._output_dir, self._tag
        )
        self.get_logger().info(
            f"Saved frozen map {npz_path.name} | near_rmse={summary['near_edge']['rmse_m']:.4f}m "
            f"(cov={summary['near_edge']['coverage']:.2f}) | land_rmse={summary['landing']['rmse_m']:.4f}m "
            f"(cov={summary['landing']['coverage']:.2f})"
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FrozenMapRecorder()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
