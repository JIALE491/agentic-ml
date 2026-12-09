"""The audit step's statistics: how much each column says about the target on its own.

A planted leak, such as a noisy copy of the target or missing values that depend on it, shows
up as a column that predicts the target too well alone. These numbers only describe the
columns. Deciding what to flag is the agent's job, or the no-LLM baseline's fixed rule's.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from agentic_ml.core.cv import Folds, cross_validate

MISSING = -2  # the key of a missing value; -1 is an unseen category


class OneColumn(ClassifierMixin, BaseEstimator):
    """Predict the class from one column alone.

    Numbers go into up to `bins` bins at the training quantiles; categories are their own bins;
    missing values share one more. Each bin predicts the class shares seen in it in training,
    pulled towards the overall shares by `prior_weight` rows. A value never seen in training
    gets the overall shares.
    """

    def __init__(self, bins: int = 32, prior_weight: float = 1.0) -> None:
        self.bins = bins
        self.prior_weight = prior_weight

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> OneColumn:
        column = x.iloc[:, 0]
        self.classes_, y_index = np.unique(y, return_inverse=True)
        self.categories_: pd.Index | None = None
        self.edges_: np.ndarray | None = None
        if pd.api.types.is_numeric_dtype(column):
            values = column.dropna().to_numpy(dtype=float)
            inner = np.linspace(0, 1, self.bins + 1)[1:-1]
            self.edges_ = np.unique(np.quantile(values, inner)) if len(values) else np.array([])
        else:
            self.categories_ = pd.Index(column.dropna().astype(str).unique())
        keys = self._keys(column)
        self.keys_ = pd.Index(np.unique(keys))
        counts = np.zeros((len(self.keys_), len(self.classes_)))
        np.add.at(counts, (self.keys_.get_indexer(keys), y_index), 1)
        self.prior_ = np.bincount(y_index, minlength=len(self.classes_)) / len(y_index)
        self.table_ = (counts + self.prior_weight * self.prior_) / (
            counts.sum(axis=1, keepdims=True) + self.prior_weight
        )
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        rows = self.keys_.get_indexer(self._keys(x.iloc[:, 0]))
        return np.where((rows >= 0)[:, None], self.table_[np.maximum(rows, 0)], self.prior_)

    def _keys(self, column: pd.Series) -> np.ndarray:
        if self.edges_ is not None:
            keys = np.searchsorted(self.edges_, column.to_numpy(dtype=float), side="right")
        else:
            assert self.categories_ is not None
            keys = self.categories_.get_indexer(pd.Index(column.astype(str)))
        return np.where(column.isna().to_numpy(), MISSING, keys)


@dataclass(frozen=True)
class ColumnAudit:
    column: str
    kind: str
    missing: float  # share of rows
    distinct: int  # distinct values, not counting missing
    auc_alone: float  # CV ROC AUC of predicting the target from this column alone
    auc_missing: float | None  # the same from whether it is missing; None if never or always


def audit_columns(
    x: pd.DataFrame,
    y: np.ndarray,
    splits: Folds,
    scorer: Callable[[Any, pd.DataFrame, np.ndarray], float],
    kinds: Mapping[str, str],
) -> list[ColumnAudit]:
    """Every column's statistics, strongest alone first."""
    found = []
    for column in x.columns:
        values = x[column]
        missing = float(values.isna().mean())
        alone = cross_validate(OneColumn, x[[column]], y, splits, scorer).mean
        auc_missing = None
        if 0 < missing < 1:
            indicator = values.isna().astype(int).to_frame(column)
            auc_missing = round(cross_validate(OneColumn, indicator, y, splits, scorer).mean, 4)
        found.append(
            ColumnAudit(
                column,
                kinds[column],
                round(missing, 4),
                int(values.nunique()),
                round(alone, 4),
                auc_missing,
            )
        )
    return sorted(found, key=lambda a: -a.auc_alone)
