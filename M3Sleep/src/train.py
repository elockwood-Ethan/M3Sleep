"""Two-stage training entrypoint for M3Sleep."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn
from torch.optim import Adam

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.sleepedf_dataset import build_dataloaders
from src.eval.metrics import classification_metrics
from src.losses.alignment import anchor_alignment_loss
from src.losses.distillation import FeatureKDLoss, LogitKDLoss
from src.models.student import StudentResNet1D
from src.models.teacher import MultimodalTeacher
from src.utils.io import resolve_project_config
from src.utils.seed import set_seed


def choose_device(train_cfg: Dict[str, object]) -> torch.device:
    """Select execution device."""

    if train_cfg["device"] == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def apply_modality_dropout(batch: Dict[str, object], teacher_modalities: list[str], dropout_p: float) -> None:
    """Randomly drop auxiliary modalities during teacher training."""

    if dropout_p <= 0:
        return

    for modality in teacher_modalities:
        if modality == "fpz_cz":
            continue
        keep_mask = (torch.rand_like(batch["availability"][modality].float()) > dropout_p).long()
        batch["availability"][modality] = keep_mask
        batch["teacher_signals"][modality] = batch["teacher_signals"][modality] * keep_mask.unsqueeze(-1)


def move_batch_to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    """Move tensors in a batch to device."""

    batch["teacher_signals"] = {k: v.to(device) for k, v in batch["teacher_signals"].items()}
    batch["availability"] = {k: v.to(device) for k, v in batch["availability"].items()}
    batch["student_signal"] = batch["student_signal"].to(device)
    batch["label"] = batch["label"].to(device)
    return batch


def train_teacher_epoch(
    teacher: MultimodalTeacher,
    loader,
    optimizer: Adam,
    ce_loss: nn.Module,
    train_cfg: Dict[str, object],
    data_cfg: Dict[str, object],
    device: torch.device,
) -> float:
    """Train teacher for one epoch."""

    teacher.train()
    total_loss = 0.0
    teacher_modalities = list(data_cfg["teacher_modalities"])

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        apply_modality_dropout(batch, teacher_modalities, float(train_cfg["modality_dropout_p"]))
        optimizer.zero_grad()
        outputs = teacher(batch["teacher_signals"], batch["availability"])

        main_loss = ce_loss(outputs["logits"], batch["label"])
        aux_loss = torch.stack(
            [ce_loss(outputs["unimodal_logits"][m], batch["label"]) for m in teacher_modalities]
        ).mean()
        align_loss = anchor_alignment_loss(outputs["projected_features"], teacher.anchor_modality)
        loss = (
            main_loss
            + float(train_cfg["alpha_aux"]) * aux_loss
            + float(train_cfg["alpha_align"]) * align_loss
        )
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate_teacher(
    teacher: MultimodalTeacher,
    loader,
    num_classes: int,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate teacher with all modalities available."""

    teacher.eval()
    all_logits = []
    all_labels = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = teacher(batch["teacher_signals"], batch["availability"])
        all_logits.append(outputs["logits"].cpu())
        all_labels.append(batch["label"].cpu())
    return classification_metrics(torch.cat(all_logits), torch.cat(all_labels), num_classes=num_classes)


def train_student_epoch(
    teacher: MultimodalTeacher,
    student: StudentResNet1D,
    loader,
    optimizer: Adam,
    ce_loss: nn.Module,
    kd_loss: LogitKDLoss,
    feat_kd_loss: FeatureKDLoss,
    train_cfg: Dict[str, object],
    device: torch.device,
) -> float:
    """Train student for one epoch with frozen teacher."""

    teacher.eval()
    student.train()
    total_loss = 0.0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad()
        with torch.no_grad():
            teacher_out = teacher(batch["teacher_signals"], batch["availability"])
        student_out = student(batch["student_signal"])

        ce = ce_loss(student_out["logits"], batch["label"])
        kd = kd_loss(student_out["logits"], teacher_out["logits"])
        feat = feat_kd_loss(student_out["feature"], teacher_out["fused_feature"])
        loss = ce + float(train_cfg["alpha_logit"]) * kd + float(train_cfg["alpha_feature"]) * feat
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate_student(
    student: StudentResNet1D,
    loader,
    num_classes: int,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate the student."""

    student.eval()
    all_logits = []
    all_labels = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = student(batch["student_signal"])
        all_logits.append(outputs["logits"].cpu())
        all_labels.append(batch["label"].cpu())
    return classification_metrics(torch.cat(all_logits), torch.cat(all_labels), num_classes=num_classes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train M3Sleep.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    cfg = resolve_project_config(ROOT, args.config)
    set_seed(int(cfg["seed"]))
    device = choose_device(cfg["train"])
    train_loader, val_loader = build_dataloaders(cfg["data"])

    teacher = MultimodalTeacher(
        modalities=list(cfg["data"]["teacher_modalities"]),
        encoder_channels=int(cfg["model"]["teacher_encoder_channels"]),
        feature_dim=int(cfg["model"]["teacher_feature_dim"]),
        fusion_heads=int(cfg["model"]["teacher_fusion_heads"]),
        fusion_layers=int(cfg["model"]["teacher_fusion_layers"]),
        dropout=float(cfg["model"]["teacher_dropout"]),
        num_classes=int(cfg["data"]["num_classes"]),
        anchor_modality=str(cfg["data"]["student_modality"]),
    ).to(device)

    student = StudentResNet1D(
        base_channels=int(cfg["model"]["student_base_channels"]),
        feature_dim=int(cfg["model"]["student_feature_dim"]),
        num_classes=int(cfg["data"]["num_classes"]),
    ).to(device)

    ce_loss = nn.CrossEntropyLoss()
    kd_loss = LogitKDLoss(temperature=float(cfg["train"]["temperature"]))
    feat_kd_loss = FeatureKDLoss()

    teacher_opt = Adam(
        teacher.parameters(),
        lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    student_opt = Adam(
        student.parameters(),
        lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    print(f"Using device: {device}")
    for epoch in range(int(cfg["train"]["teacher_epochs"])):
        teacher_loss = train_teacher_epoch(teacher, train_loader, teacher_opt, ce_loss, cfg["train"], cfg["data"], device)
        teacher_metrics = evaluate_teacher(teacher, val_loader, int(cfg["data"]["num_classes"]), device)
        print(
            f"[Teacher] epoch={epoch + 1:02d} loss={teacher_loss:.4f} "
            f"macro_f1={teacher_metrics['macro_f1']:.4f} acc={teacher_metrics['accuracy']:.4f}"
        )

    for epoch in range(int(cfg["train"]["student_epochs"])):
        student_loss = train_student_epoch(
            teacher,
            student,
            train_loader,
            student_opt,
            ce_loss,
            kd_loss,
            feat_kd_loss,
            cfg["train"],
            device,
        )
        student_metrics = evaluate_student(student, val_loader, int(cfg["data"]["num_classes"]), device)
        print(
            f"[Student] epoch={epoch + 1:02d} loss={student_loss:.4f} "
            f"macro_f1={student_metrics['macro_f1']:.4f} acc={student_metrics['accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
