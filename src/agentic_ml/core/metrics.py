"""The primary metric (docs/adr/0004-primary-metric.md)."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.metrics import roc_auc_score


def roc_auc(y_true: Sequence[str], proba: pd.DataFrame, classes: Sequence[str]) -> float:
    """ROC AUC for binary targets, macro one-vs-rest ROC AUC for multiclass targets.

    `proba` has one column per class, named by the class label. For a binary target the
    positive class is the second label in sorted order.
    """
    labels = list(classes)
    if len(labels) == 2:
        positive = labels[1]
        return float(roc_auc_score([y == positive for y in y_true], proba[positive]))
    return float(
        roc_auc_score(
            list(y_true),
            proba[labels].to_numpy(),
            multi_class="ovr",
            average="macro",
            labels=labels,
        )
    )


def sklearn_scorer(n_classes: int) -> str:
    """The scikit-learn scoring name that computes the same metric."""
    return "roc_auc" if n_classes == 2 else "roc_auc_ovr"


def metric_name(n_classes: int) -> str:
    """The metric as the tools and task cards name it (docs/adr/0008-multiclass-roc-auc.md)."""
    return "ROC AUC" if n_classes == 2 else "macro one-vs-rest ROC AUC"
