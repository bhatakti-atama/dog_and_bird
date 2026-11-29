"""Jump failure and success rules (spec 01-intent-and-scene.md, "Jump success").

Standard library only: parkour_mjlab's separate environment imports this file too, so
training, our evaluator, and the PIE baseline are scored by one definition.

A jump succeeds when the Dog lands upright, with no trunk or knee contact with the terrain
at any physics step, its base within TARGET_TOLERANCE_M of the landing target, and stays
stable for STABLE_TIME_S afterwards. Stable means upright throughout and, once SETTLE_TIME_S
has passed to absorb the impact, all four feet down and the base slower than STILL_SPEED_MAX:
standing still, not hopping in place. Trunk = base and hip collision geoms; knee = thigh and
upper-calf (calf1) geoms. The lower shank (calf2) and the feet may touch.
"""

from __future__ import annotations

import re

FAILURE_GEOM_PATTERN = r"^((base\d+|[FR][LR]_hip)|[FR][LR]_(thigh|calf1))_collision$"
_FAILURE_GEOM = re.compile(FAILURE_GEOM_PATTERN)

UPRIGHT_MIN = 0.8
"""Minimum body z-axis . world z for "upright"."""
TARGET_TOLERANCE_M = 0.15
"""Largest horizontal distance from the base to the landing target."""
STABLE_TIME_S = 2.0
"""How long the Dog must stay stable after landing."""
SETTLE_TIME_S = 0.5
"""Time after touchdown allowed to absorb the impact before stillness is required."""
STILL_SPEED_MAX = 0.3
"""Largest base speed (m/s) that counts as standing still."""
SUCCESS_RATE_MIN = 0.90
"""A sweep cell is inside the jump envelope at or above this success rate."""


def is_failure_contact_geom(name: str) -> bool:
    """True if this robot geom touching the terrain fails a jump (trunk or knee)."""
    return bool(_FAILURE_GEOM.match(name))


def format_reasons(reasons: dict[str, int]) -> str:
    """Outcome counts as sorted 'reason:count' pairs joined by ';', for one CSV cell."""
    return ";".join(f"{k}:{reasons[k]}" for k in sorted(reasons))
