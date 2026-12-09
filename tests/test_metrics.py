import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import get_scorer, roc_auc_score

from agentic_ml.core.metrics import roc_auc, sklearn_scorer


def test_binary_uses_the_second_sorted_class() -> None:
    y = ["bad", "good", "good", "bad", "good"]
    proba = pd.DataFrame({"bad": [0.9, 0.2, 0.3, 0.6, 0.1], "good": [0.1, 0.8, 0.7, 0.4, 0.9]})
    expected = roc_auc_score([v == "good" for v in y], proba["good"])
    assert roc_auc(y, proba, ["bad", "good"]) == pytest.approx(expected)


def test_multiclass_is_macro_one_vs_rest() -> None:
    rng = np.random.default_rng(0)
    y = list(rng.choice(["a", "b", "c"], size=60))
    raw = rng.uniform(size=(60, 3))
    proba = pd.DataFrame(raw / raw.sum(axis=1, keepdims=True), columns=["a", "b", "c"])
    expected = roc_auc_score(y, proba.to_numpy(), multi_class="ovr", average="macro")
    assert roc_auc(y, proba, ["a", "b", "c"]) == pytest.approx(expected)


class FixedProba(ClassifierMixin, BaseEstimator):
    """A classifier that returns given probabilities, to score through scikit-learn."""

    def __init__(self, proba: np.ndarray | None = None) -> None:
        self.proba = proba

    def fit(self, x: np.ndarray, y: list[str]) -> "FixedProba":
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        assert self.proba is not None
        return self.proba


@pytest.mark.parametrize("classes", [["no", "yes"], ["a", "b", "c", "d"]])
def test_vault_cv_and_flaml_compute_the_same_metric(classes: list[str]) -> None:
    from flaml.automl.ml import sklearn_metric_loss_score

    rng = np.random.default_rng(1)
    y = list(rng.choice(classes, size=200))
    raw = (
        rng.uniform(size=(200, len(classes))) + np.eye(len(classes))[[classes.index(v) for v in y]]
    )
    proba = pd.DataFrame(raw / raw.sum(axis=1, keepdims=True), columns=classes)
    vault = roc_auc(y, proba, classes)

    x = np.zeros((200, 1))
    cv = get_scorer(sklearn_scorer(len(classes)))(FixedProba(proba.to_numpy()).fit(x, y), x, y)
    searched = proba.to_numpy()[:, 1] if len(classes) == 2 else proba.to_numpy()
    flaml = 1 - sklearn_metric_loss_score(sklearn_scorer(len(classes)), searched, y)
    assert vault == pytest.approx(cv) == pytest.approx(flaml)
