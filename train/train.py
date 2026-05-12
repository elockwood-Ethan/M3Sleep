"""Minimal training entrypoint for the research project scaffold."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import yaml
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.model import SimpleMLP
from utils.utils import compute_accuracy, generate_dummy_classification_data, set_seed


def load_config(config_path: str) -> Dict:
    """Load YAML configuration from disk."""

    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_dataloaders(config: Dict) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders using synthetic data."""

    num_samples = config["data"]["num_samples"]
    input_dim = config["model"]["input_dim"]
    num_classes = config["model"]["num_classes"]
    batch_size = config["train"]["batch_size"]
    train_split = config["data"]["train_split"]

    features, labels = generate_dummy_classification_data(
        num_samples=num_samples,
        input_dim=input_dim,
        num_classes=num_classes,
    )

    split_index = int(num_samples * train_split)
    train_dataset = TensorDataset(features[:split_index], labels[:split_index])
    val_dataset = TensorDataset(features[split_index:], labels[split_index:])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Adam,
    device: torch.device,
) -> Tuple[float, float]:
    """Run one training epoch."""

    model.train()
    total_loss = 0.0
    total_acc = 0.0

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += compute_accuracy(logits.detach(), labels)

    return total_loss / len(loader), total_acc / len(loader)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Run validation."""

    model.eval()
    total_loss = 0.0
    total_acc = 0.0

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        logits = model(features)
        loss = criterion(logits, labels)

        total_loss += loss.item()
        total_acc += compute_accuracy(logits, labels)

    return total_loss / len(loader), total_acc / len(loader)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a minimal sleep staging baseline.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "config" / "config.yaml"),
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = build_dataloaders(config)

    model = SimpleMLP(
        input_dim=config["model"]["input_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        num_classes=config["model"]["num_classes"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        model.parameters(),
        lr=config["train"]["learning_rate"],
        weight_decay=config["train"]["weight_decay"],
    )

    print(f"Using device: {device}")
    for epoch in range(1, config["train"]["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )


if __name__ == "__main__":
    main()
