"""Unit tests for quarantine-clean frozen_map_recorder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dog_bird_bringup.frozen_map_recorder import analyze_and_save_frozen_map
from dog_bird_bringup.oracle_map import build_oracle_grid_map


def test_frozen_map_recorder_saves_npz_and_computes_rmse(tmp_path: Path):
    scene_xml = Path(__file__).resolve().parents[2] / "dog_bird_sim" / "scenes" / "stage2_gap_050.xml"
    assert scene_xml.is_file()

    # Build a synthetic GridMap with exact GT elevations + 0.01 m bias so RMSE == 0.01 m.
    msg = build_oracle_grid_map(str(scene_xml))
    msg.header.stamp.sec = 12
    msg.header.stamp.nanosec = 345000000
    msg.data[0].data = [float(v + 0.01) for v in msg.data[0].data]
    msg.data[2].data = [2.0 for _ in msg.data[2].data]  # Bird-only

    npz_path, json_path, summary = analyze_and_save_frozen_map(
        msg, None, str(scene_xml), tmp_path, tag="unit"
    )
    assert npz_path.is_file()
    assert json_path.is_file()
    loaded = np.load(npz_path)
    assert "elevation" in loaded and "gt_elevation" in loaded and "source" in loaded
    assert abs(summary["near_edge"]["rmse_m"] - 0.01) < 1e-4
    assert abs(summary["landing"]["rmse_m"] - 0.01) < 1e-4
    assert summary["total_bird_only_cells"] > 0
    assert json.loads(json_path.read_text())["tag"] == "unit"
