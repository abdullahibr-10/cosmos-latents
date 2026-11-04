import pytest
import torch


@pytest.fixture(autouse=True)
def autograd_on():
    """scripts/bridge_weights.py and bridge_eval.py turn autograd off for the process when their main() runs; the
    tests that call main() would otherwise leave the tests of the losses without gradients."""
    yield
    torch.set_grad_enabled(True)
