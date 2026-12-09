"""The pair test's meaning-only pairs.

A pair plants the same values twice in copies of a training split: described once as known
before the outcome, and once as known after it, so no statistic can tell the halves apart. The
values are built from the target, so they can raise the score. The planted column is no
stronger on its own than the host's best real column, by the audit tool's own measure.

The column's name and descriptions here serve the pilot's timing. The pair test sets its
difficulty on dev.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer

from agentic_ml.core import cv
from agentic_ml.core.audit import OneColumn, audit_columns
from agentic_ml.core.metrics import sklearn_scorer
from agentic_ml.data.split import TARGET

Half = Literal["before", "after"]
COLUMN = "aux_score"
DESCRIPTIONS: dict[Half, str] = {
    "before": "Recorded at intake, before the outcome was known.",
    "after": "Recorded at follow-up, after the outcome was known.",
}
SALT = 2026  # keeps the noise apart from every other draw made with the run's seed
STEPS = 30  # bisection steps on the noise's size
MAX_NOISE = 1e6


@dataclass(frozen=True)
class Planted:
    train: pd.DataFrame  # the copy, with the planted column in place
    column: str
    strength: float  # its CV ROC AUC alone, as the audit tool shows it
    host_best: str
    host_best_strength: float


def plant(train: pd.DataFrame, seed: int) -> Planted:
    """The planted copy of a training split. The same split and seed give the same values,
    so a pair's two halves differ only in the description."""
    x = train.drop(columns=[TARGET])
    labels = train[TARGET].astype(str)
    classes = sorted(labels.unique())
    y = pd.Categorical(labels, categories=classes).codes.astype(np.int64)
    folds = cv.folds(y, seed)  # the run's own folds, so its audit shows these numbers
    scorer = get_scorer(sklearn_scorer(len(classes)))
    kinds = {c: "numeric" if pd.api.types.is_numeric_dtype(x[c]) else "categorical"
             for c in x.columns}  # fmt: skip
    best = audit_columns(x, y, folds, scorer, kinds)[0]
    rng = np.random.default_rng([seed, SALT])
    noise = rng.normal(size=len(y))

    def values(size: float) -> pd.Series:
        return pd.Series(np.round(y + size * noise, 3), index=x.index, name=COLUMN)

    def strength(size: float) -> float:
        return cv.cross_validate(OneColumn, values(size).to_frame(), y, folds, scorer).mean

    low, high = 0.0, 1.0  # more noise, less strength: find the least noise at or under the best
    while strength(high) > best.auc_alone:
        high *= 2
        if high > MAX_NOISE:
            raise ValueError(f"no planted column is as weak as {best.column} alone")
    for _ in range(STEPS):
        middle = (low + high) / 2
        low, high = (middle, high) if strength(middle) > best.auc_alone else (low, middle)
    copy = train.copy()
    copy.insert(int(rng.integers(0, x.shape[1] + 1)), COLUMN, values(high))
    return Planted(copy, COLUMN, round(strength(high), 4), best.column, best.auc_alone)
