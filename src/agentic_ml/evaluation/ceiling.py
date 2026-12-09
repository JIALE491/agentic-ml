"""Ceiling datasets (docs/adr/0012-ceiling-datasets.md).

A dataset is at the ceiling when default LightGBM's 5-fold CV ROC AUC on its training split,
averaged over seeds 0-2, reaches 0.999. No test split is read.
"""

from __future__ import annotations

import json
from typing import Any

from agentic_ml.paths import CEILING

CEILING_AUC = 0.999
SEEDS = (0, 1, 2)
FEW = 3  # with more benchmark datasets than this at the ceiling, they leave criteria 3 and 4


def load() -> dict[int, dict[str, Any]]:
    return {int(did): entry for did, entry in json.loads(CEILING.read_text())["datasets"].items()}


def at_ceiling(role: str | None = None) -> set[int]:
    return {
        did
        for did, entry in load().items()
        if entry["at_ceiling"] and (role is None or entry["role"] == role)
    }


def excluded(role: str) -> set[int]:
    """Datasets left out of criteria 3 and 4 (and reported on their own)."""
    if len(at_ceiling("benchmark")) <= FEW:
        return set()
    return at_ceiling(role)
