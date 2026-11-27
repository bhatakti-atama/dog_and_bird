import importlib.metadata as md
import pytest

PINS = {"mjlab": "1.6.0", "mujoco": "3.11.0", "mujoco-warp": "3.11.0",
        "rsl-rl-lib": "5.4.2"}

def test_pinned_versions():
    for pkg, ver in PINS.items():
        assert md.version(pkg) == ver, pkg
    assert md.version("torch").split("+")[0] == "2.9.1"

def test_unitree_go2_task_registered():
    import mjlab.tasks  # noqa: F401  populates registry
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks
    assert "Unitree-GO2-Flat" in list_tasks()
    assert "Unitree-GO2-Rough" in list_tasks()

@pytest.mark.gpu
def test_cuda_visible():
    import torch
    assert torch.cuda.is_available()
    assert "3080" in torch.cuda.get_device_name(0)
