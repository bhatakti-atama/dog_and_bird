"""Shared test helpers."""

import mujoco
import numpy as np


def height_at(model, x, y):
    """Top surface height at (x, y): cast a ray straight down from z = 5."""
    data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    geomid = np.array([-1], dtype=np.int32)
    d = mujoco.mj_ray(model, data, np.array([x, y, 5.0]), np.array([0, 0, -1.0]),
                      None, 1, -1, geomid)
    return 5.0 - d
