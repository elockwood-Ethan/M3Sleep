"""Alignment losses for multimodal teacher training."""

from __future__ import annotations

from typing import Dict, Iterable

import torch
import torch.nn.functional as F


def anchor_alignment_loss(
    projected_features: Dict[str, torch.Tensor],
    anchor_modality: str,
) -> torch.Tensor:
    """Encourage non-anchor modalities to align with the anchor in a shared space."""

    anchor = projected_features[anchor_modality]
    losses = []
    for modality, feature in projected_features.items():
        if modality == anchor_modality:
            continue
        losses.append(1.0 - F.cosine_similarity(anchor, feature, dim=-1).mean())
    if not losses:
        return anchor.new_tensor(0.0)
    return torch.stack(losses).mean()
