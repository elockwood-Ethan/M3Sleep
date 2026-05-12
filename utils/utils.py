"""Utility helpers shared across training and future experiments."""

from __future__ import annotations

import random
from typing import Tuple

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_dummy_classification_data(
    num_samples: int,
    input_dim: int,
    num_classes: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate simple synthetic data for a runnable training demo."""

    features = torch.randn(num_samples, input_dim)
    weights = torch.randn(input_dim, num_classes)
    logits = features @ weights
    labels = torch.argmax(logits, dim=1)
    return features, labels


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute batch accuracy."""

    predictions = torch.argmax(logits, dim=1)
    correct = (predictions == labels).sum().item()
    return correct / max(len(labels), 1)
