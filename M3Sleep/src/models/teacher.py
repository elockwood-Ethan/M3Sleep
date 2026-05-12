"""Multimodal teacher model for M3Sleep."""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F
from torch import nn

from .encoders import Conv1dEncoder
from .fusion import MaskedFusionTransformer


class MultimodalTeacher(nn.Module):
    """Teacher with modality-specific encoders, masked fusion, and auxiliary heads."""

    def __init__(
        self,
        modalities: List[str],
        encoder_channels: int,
        feature_dim: int,
        fusion_heads: int,
        fusion_layers: int,
        dropout: float,
        num_classes: int,
        anchor_modality: str = "fpz_cz",
    ) -> None:
        super().__init__()
        self.modalities = modalities
        self.anchor_modality = anchor_modality
        self.encoders = nn.ModuleDict(
            {
                modality: Conv1dEncoder(base_channels=encoder_channels, feature_dim=feature_dim)
                for modality in modalities
            }
        )
        self.projections = nn.ModuleDict(
            {modality: nn.Linear(feature_dim, feature_dim) for modality in modalities}
        )
        self.fusion = MaskedFusionTransformer(
            feature_dim=feature_dim,
            num_heads=fusion_heads,
            num_layers=fusion_layers,
            dropout=dropout,
        )
        self.multimodal_head = nn.Linear(feature_dim, num_classes)
        self.unimodal_heads = nn.ModuleDict(
            {modality: nn.Linear(feature_dim, num_classes) for modality in modalities}
        )

    def forward(self, teacher_signals: Dict[str, torch.Tensor], availability: Dict[str, torch.Tensor]) -> Dict[str, object]:
        modality_features: Dict[str, torch.Tensor] = {}
        projected_features: Dict[str, torch.Tensor] = {}
        unimodal_logits: Dict[str, torch.Tensor] = {}

        for modality in self.modalities:
            feat = self.encoders[modality](teacher_signals[modality])
            modality_features[modality] = feat
            projected_features[modality] = F.normalize(self.projections[modality](feat), dim=-1)
            unimodal_logits[modality] = self.unimodal_heads[modality](feat)

        fused_feature = self.fusion(
            [modality_features[modality] for modality in self.modalities],
            availability,
        )
        logits = self.multimodal_head(fused_feature)

        return {
            "logits": logits,
            "fused_feature": fused_feature,
            "unimodal_logits": unimodal_logits,
            "modality_features": modality_features,
            "projected_features": projected_features,
            "anchor_feature": projected_features[self.anchor_modality],
        }
