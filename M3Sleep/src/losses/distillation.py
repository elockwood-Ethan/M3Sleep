"""Distillation losses for student training."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class LogitKDLoss(nn.Module):
    """KL-based soft-target distillation."""

    def __init__(self, temperature: float) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        temp = self.temperature
        student_log_prob = F.log_softmax(student_logits / temp, dim=-1)
        teacher_prob = F.softmax(teacher_logits / temp, dim=-1)
        return F.kl_div(student_log_prob, teacher_prob, reduction="batchmean") * (temp**2)


class FeatureKDLoss(nn.Module):
    """MSE feature distillation with teacher detachment."""

    def __init__(self) -> None:
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, student_feature: torch.Tensor, teacher_feature: torch.Tensor) -> torch.Tensor:
        return self.mse(student_feature, teacher_feature.detach())
