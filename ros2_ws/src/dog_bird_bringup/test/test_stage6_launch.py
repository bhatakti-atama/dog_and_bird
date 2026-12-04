"""Plan 8 Task 5: Unit tests for stage6_rough_stepup.launch.py defaults and quarantine."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_stage6_launch_file_loads_and_defaults_to_real_mode():
    launch_path = Path(__file__).resolve().parents[1] / "launch" / "stage6_rough_stepup.launch.py"
    assert launch_path.is_file()
    spec = importlib.util.spec_from_file_location("stage6_rough_stepup_launch", launch_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ld = mod.generate_launch_description()
    args = {
        a.name: a.default_value[0].text
        for a in ld.entities
        if hasattr(a, "name") and hasattr(a, "default_value") and a.default_value
    }
    assert args["mode"] == "real"
    assert args["scene_xml"].endswith("stage6_rough_stepup_canyon.xml")
    assert args["mission_yaml"].endswith("stage6_rough_stepup.yaml")
    assert "walk_rough_v2" in args["walk_policy"]
