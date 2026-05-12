"""Evaluation metrics for sleep staging."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score


def classification_metrics(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> Dict[str, object]:
    """Compute standard sleep staging metrics."""

    preds = torch.argmax(logits, dim=-1).cpu().numpy()
    targets = labels.cpu().numpy()
    return {
        "accuracy": float(accuracy_score(targets, preds)),
        "macro_f1": float(f1_score(targets, preds, average="macro")),
        "per_class_f1": f1_score(targets, preds, average=None, labels=np.arange(num_classes)).tolist(),
        "kappa": float(cohen_kappa_score(targets, preds)),
        "confusion_matrix": confusion_matrix(targets, preds, labels=np.arange(num_classes)).tolist(),
    }
