"""Configuration IO helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file."""

    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_project_config(root: Path, top_config_path: str | Path) -> Dict[str, Any]:
    """Load the top config and inline child config files."""

    cfg = load_yaml(top_config_path)
    resolved: Dict[str, Any] = {"seed": cfg["seed"]}
    for section in ("data", "model", "train"):
        section_cfg_path = root / cfg[section]["config_path"]
        resolved[section] = load_yaml(section_cfg_path)
    return resolved
