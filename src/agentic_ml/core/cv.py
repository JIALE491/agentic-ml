"""Cross-validation for the tools (docs/adr/0020 and 0021).

Every tool in a run uses the same five folds, made from the run's seed, so their scores are
paired. The locked estimate uses a second set of folds that no other tool sees.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from agentic_ml.core import clock

FOLDS = 5
Folds = Sequence[tuple[np.ndarray, np.ndarray]]


def folds(y: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y))


def fresh_seed(seed: int) -> int:
    """The seed of the locked estimate's folds: made from the run's seed, used for nothing else."""
    return int.from_bytes(hashlib.sha256(f"{seed}|final-folds".encode()).digest()[:4], "big")


@dataclass(frozen=True)
class Scores:
    mean: float
    folds: tuple[float, ...]
    seconds: float
    models: tuple[Any, ...] = ()  # the fitted fold models, only when asked for


def cross_validate(
    make: Callable[[], Any],
    x: pd.DataFrame,
    y: np.ndarray,
    splits: Folds,
    scorer: Callable[[Any, pd.DataFrame, np.ndarray], float],
    keep_models: bool = False,
) -> Scores:
    """Fit a fresh model on each training fold and score it on the fold held out. The seconds
    it took are measured for the record, and decide nothing (docs/adr/0045)."""
    start = clock.monotonic()
    scores, models = [], []
    for train, valid in splits:
        model = make().fit(x.iloc[train], y[train])
        scores.append(float(scorer(model, x.iloc[valid], y[valid])))
        if keep_models:
            models.append(model)
    return Scores(float(np.mean(scores)), tuple(scores), clock.monotonic() - start, tuple(models))
