"""Minimal smoke test for M3Sleep."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.sleepedf_dataset import build_dataloaders
from src.losses.distillation import FeatureKDLoss, LogitKDLoss
from src.models.student import StudentResNet1D
from src.models.teacher import MultimodalTeacher
from src.utils.io import resolve_project_config


def main() -> None:
    cfg = resolve_project_config(ROOT, ROOT / "configs" / "config.yaml")
    train_loader, _ = build_dataloaders(cfg["data"])
    batch = next(iter(train_loader))

    teacher = MultimodalTeacher(
        modalities=list(cfg["data"]["teacher_modalities"]),
        encoder_channels=int(cfg["model"]["teacher_encoder_channels"]),
        feature_dim=int(cfg["model"]["teacher_feature_dim"]),
        fusion_heads=int(cfg["model"]["teacher_fusion_heads"]),
        fusion_layers=int(cfg["model"]["teacher_fusion_layers"]),
        dropout=float(cfg["model"]["teacher_dropout"]),
        num_classes=int(cfg["data"]["num_classes"]),
        anchor_modality=str(cfg["data"]["student_modality"]),
    )
    student = StudentResNet1D(
        base_channels=int(cfg["model"]["student_base_channels"]),
        feature_dim=int(cfg["model"]["student_feature_dim"]),
        num_classes=int(cfg["data"]["num_classes"]),
    )

    teacher_out = teacher(batch["teacher_signals"], batch["availability"])
    student_out = student(batch["student_signal"])
    kd = LogitKDLoss(temperature=2.0)(student_out["logits"], teacher_out["logits"])
    feat = FeatureKDLoss()(student_out["feature"], teacher_out["fused_feature"])

    print("Smoke test passed.")
    print("Teacher logits shape:", tuple(teacher_out["logits"].shape))
    print("Student logits shape:", tuple(student_out["logits"].shape))
    print("KD loss:", float(kd))
    print("Feature loss:", float(feat))


if __name__ == "__main__":
    main()
