import numpy as np, pytest
from dogbird_training.physics_parity import drop_settle, scene_with_landing

@pytest.mark.gpu
@pytest.mark.parametrize("seed,difficulty", [(0, 0.0), (1, 0.5), (2, 1.0)])
def test_warp_matches_cpu_on_landing(seed, difficulty):
    xml = scene_with_landing(seed, difficulty)
    cpu = drop_settle(xml, "cpu", steps=1000)
    warp = drop_settle(xml, "warp", steps=1000)
    assert np.linalg.norm(cpu - warp) < 0.02   # settled base within 2 cm
    assert cpu[2] > -0.5                        # landed on the patch, not in the pit
