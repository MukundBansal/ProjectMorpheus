"""Focal Loss: FL = -alpha_t * (1 - p_t)^gamma * log(p_t)

Includes a NumPy reference implementation (CLO01/02 style) that is checked
against the PyTorch version in tests/test_loss.py.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction="mean"):
        """alpha: optional 1-D tensor/list of per-class weights."""
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            alpha = torch.as_tensor(alpha, dtype=torch.float32)
        self.register_buffer("alpha", alpha)

    def forward(self, logits, targets):
        log_p = F.log_softmax(logits, dim=1)
        log_pt = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1.0 - pt) ** self.gamma) * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def focal_loss_numpy(logits, targets, gamma=2.0, alpha=None):
    """Reference implementation using only NumPy (mean reduction)."""
    z = logits - logits.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    idx = np.arange(len(targets))
    log_pt = log_p[idx, targets]
    pt = np.exp(log_pt)
    loss = -((1 - pt) ** gamma) * log_pt
    if alpha is not None:
        loss = loss * np.asarray(alpha)[targets]
    return loss.mean()
