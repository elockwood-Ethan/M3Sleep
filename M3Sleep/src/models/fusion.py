"""Fusion modules for multimodal teacher modeling."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch import nn


class MaskedFusionTransformer(nn.Module):
    """Transformer fusion with modality availability masking."""

    def __init__(self, feature_dim: int, num_heads: int, num_layers: int, dropout: float = 0.1) -> None:
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=feature_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, feature_dim))
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, modality_features: Sequence[torch.Tensor], availability: Dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = torch.stack(modality_features, dim=1)
        batch_size = tokens.size(0)
        cls = self.cls_token.expand(batch_size, -1, -1)
        sequence = torch.cat([cls, tokens], dim=1)

        # True means padding / not available for PyTorch transformer.
        mask_values = [availability[key] == 0 for key in availability]
        padding_mask = torch.stack(mask_values, dim=1)
        cls_pad = torch.zeros(batch_size, 1, dtype=torch.bool, device=sequence.device)
        key_padding_mask = torch.cat([cls_pad, padding_mask.to(sequence.device)], dim=1)

        encoded = self.encoder(sequence, src_key_padding_mask=key_padding_mask)
        return encoded[:, 0]
