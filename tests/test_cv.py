import time
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import get_scorer

from agentic_ml.baselines.systems import cv_estimate, lgbm_model
from agentic_ml.core.cv import cross_validate, folds, fresh_seed
from agentic_ml.core.features import FeatureSpec
from agentic_ml.core.learners import LEARNERS, Context
from agentic_ml.core.metrics import sklearn_scorer


@pytest.mark.parametrize("n_classes", [2, 3])
def test_the_tools_cv_matches_the_lightgbm_baselines_estimate(n_classes: int) -> None:
    """Default LightGBM through the tools gives the LightGBM baseline's own estimate:
    the same folds, the same metric."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=300), "c": pd.Categorical(rng.choice(list("pq"), 300))})
    codes = (np.digitize(x["a"] + rng.normal(size=300), [-0.5, 0.5]) % n_classes).astype(np.int64)
    labels = pd.Series(np.array(["no", "yes", "maybe"])[codes])
    classes = sorted(labels.unique())
    y = pd.Categorical(labels, categories=classes).codes.astype(np.int64)

    expected = cv_estimate(lgbm_model(seed=0, threads=1), x, labels, seed=0)
    learner, ctx = LEARNERS["lgbm"], Context(300, n_classes, 2, seed=0, threads=1)
    scores = cross_validate(
        lambda: learner.pipeline(learner.resolve({}, ctx), FeatureSpec(), ctx),
        x,
        y,
        folds(y, seed=0),
        get_scorer(sklearn_scorer(n_classes)),
    )
    assert scores.mean == pytest.approx(expected, abs=1e-12)


def test_the_estimates_folds_are_not_the_search_folds() -> None:
    y = np.array([0, 1] * 50)
    search, again, final = folds(y, 0), folds(y, 0), folds(y, fresh_seed(0))
    assert all(np.array_equal(s[1], a[1]) for s, a in zip(search, again, strict=True))
    assert not any(np.array_equal(s[1], f[1]) for s, f in zip(search, final, strict=True))


class Slow(ClassifierMixin, BaseEstimator):
    def fit(self, x: Any, y: Any) -> "Slow":
        time.sleep(0.05)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        return np.full((len(x), 2), 0.5)


def test_a_slow_cv_runs_every_fold_and_only_measures_its_time() -> None:
    y = np.array([0, 1] * 20)
    x = pd.DataFrame({"a": np.arange(40)})
    scores = cross_validate(Slow, x, y, folds(y, 0), get_scorer("roc_auc"))
    assert len(scores.folds) == 5  # no time limit cuts it short
    assert scores.seconds >= 5 * 0.05
