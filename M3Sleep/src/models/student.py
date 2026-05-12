"""Single-channel student model for M3Sleep."""

from __future__ import annotations

import torch
from torch import nn

from .encoders import ResidualBlock1D


class StudentResNet1D(nn.Module):
    """Lightweight 1D-ResNet student for single-channel EEG."""

    def __init__(self, base_channels: int, feature_dim: int, num_classes: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResidualBlock1D(base_channels, base_channels, stride=1)
        self.layer2 = ResidualBlock1D(base_channels, base_channels * 2, stride=2)
        self.layer3 = ResidualBlock1D(base_channels * 2, base_channels * 4, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(base_channels * 4, feature_dim)
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feature = self.proj(self.pool(x).squeeze(-1))
        logits = self.head(feature)
        return {"logits": logits, "feature": feature}
