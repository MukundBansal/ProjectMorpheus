"""Check the PyTorch FocalLoss against the NumPy reference, and its gradient numerically.

Run:  python -m pytest tests -q     (or: python tests/test_loss.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from morpheus.loss import FocalLoss, focal_loss_numpy


def test_matches_numpy():
    rng = np.random.RandomState(0)
    z = rng.randn(16, 3)
    y = rng.randint(0, 3, 16)
    alpha = [0.5, 1.0, 1.5]
    ref = focal_loss_numpy(z, y, gamma=2.0, alpha=alpha)
    out = FocalLoss(2.0, alpha)(torch.tensor(z), torch.tensor(y)).item()
    assert abs(ref - out) < 1e-6


def test_gamma_zero_is_cross_entropy():
    z = torch.randn(8, 3)
    y = torch.randint(0, 3, (8,))
    ce = torch.nn.functional.cross_entropy(z, y)
    assert torch.allclose(FocalLoss(0.0)(z, y), ce, atol=1e-6)


def test_gradient_numeric():
    z = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
    y = torch.randint(0, 3, (4,))
    assert torch.autograd.gradcheck(lambda t: FocalLoss(2.0)(t, y), (z,))


if __name__ == "__main__":
    test_matches_numpy(); test_gamma_zero_is_cross_entropy(); test_gradient_numeric()
    print("all loss tests passed")
