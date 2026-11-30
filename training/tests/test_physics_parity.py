import numpy as np, pytest
from dogbird_training.physics_parity import (
    drop_settle,
    edge_strike_window,
    scene_for_edge_strike,
    scene_with_landing,
)

@pytest.mark.gpu
@pytest.mark.parametrize("seed,difficulty", [(0, 0.0), (1, 0.5), (2, 1.0)])
def test_warp_matches_cpu_on_landing(seed, difficulty):
    xml = scene_with_landing(seed, difficulty)
    cpu = drop_settle(xml, "cpu", steps=1000)
    warp = drop_settle(xml, "warp", steps=1000)
    assert np.linalg.norm(cpu - warp) < 0.02   # settled base within 2 cm
    assert cpu[2] > -0.5                        # landed on the patch, not in the pit


@pytest.mark.gpu
@pytest.mark.parametrize("difficulty", [0.5, 1.0])
def test_edge_strike_short_window_parity(difficulty):
    """Plan 3 Task 2: controlled single-strike edge contact agrees within 2 cm over 0.25 s."""
    xml = scene_for_edge_strike(seed=0, difficulty=difficulty)
    cpu_traj, cpu_contacts = edge_strike_window(xml, "cpu", vx=1.5, steps=50)
    warp_traj, warp_contacts = edge_strike_window(xml, "warp", vx=1.5, steps=50)
    assert cpu_contacts >= 5, f"Expected real edge contact on CPU, got {cpu_contacts} steps"
    assert warp_contacts >= 5, f"Expected real edge contact on Warp, got {warp_contacts} steps"
    max_err = float(np.max(np.linalg.norm(cpu_traj - warp_traj, axis=1)))
    assert max_err < 0.02, f"Edge-strike CPU vs Warp diverged by {max_err * 100:.2f} cm (> 2 cm stop point)"
