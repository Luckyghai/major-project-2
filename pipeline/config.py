"""Shared configuration and deterministic seeding helpers."""

from __future__ import annotations

import pathlib
import random
from typing import Any

import numpy as np
import yaml


def load_config(path: str | pathlib.Path = "configs/default.yaml") -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Set Python and NumPy random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
