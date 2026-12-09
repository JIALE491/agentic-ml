"""The baseline systems. Each is a registry entry: fit on the training split, return
the fitted model and its own validation estimate of the test score.

Models are complete pipelines, so the scoring container needs only `predict_proba`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from agentic_ml.core import limits
from agentic_ml.core.metrics import sklearn_scorer

# Saved dev models refer to ToCategory and as_object by this module's path, so both stay here.
from agentic_ml.core.prep import ToCategory, as_object, onehot_scaled  # noqa: F401

CV_FOLDS = 5


@dataclass(frozen=True)
class Fitted:
    model: Any
    estimate: float
    details: dict[str, Any] = field(default_factory=dict)  # what a search chose, for the record


def cv_estimate(model: Any, x: pd.DataFrame, y: pd.Series, seed: int) -> float:
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    scores = cross_val_score(model, x, y, cv=folds, scoring=sklearn_scorer(y.nunique()))
    return float(np.mean(scores))


def fit_logreg(x: pd.DataFrame, y: pd.Series, seed: int, _work: int, threads: int) -> Fitted:
    model = Pipeline([("prep", onehot_scaled()), ("model", LogisticRegression(max_iter=2000))])
    estimate = cv_estimate(model, x, y, seed)
    return Fitted(model.fit(x, y), estimate)


def lgbm_model(seed: int, threads: int) -> Pipeline:
    from lightgbm import LGBMClassifier

    # Default hyperparameters; `deterministic` and `force_col_wise` only fix run-to-run noise.
    classifier = LGBMClassifier(
        random_state=seed, n_jobs=threads, deterministic=True, force_col_wise=True, verbose=-1
    )
    return Pipeline([("cat", ToCategory()), ("model", classifier)])


def fit_lgbm(x: pd.DataFrame, y: pd.Series, seed: int, _work: int, threads: int) -> Fitted:
    model = lgbm_model(seed, threads)
    estimate = cv_estimate(model, x, y, seed)
    return Fitted(model.fit(x, y), estimate)


def flaml_memory_settings(n_classes: int, n_features: int) -> dict[str, Any]:
    """Keep FLAML's search inside the sandbox's 3 GB (docs/adr/0016-memory-caps.md).

    `mem_thres` bounds FLAML's estimate of each model's size. The two histogram caches bound
    training memory, which that estimate leaves out.
    """
    nodes = limits.xgb_max_cached_nodes(n_features)
    return {
        "mem_thres": limits.max_model_bytes(n_classes),
        "custom_hp": {
            "lgbm": {"histogram_pool_size": {"domain": limits.LGBM_HISTOGRAM_MB}},
            "xgboost": {"max_cached_hist_node": {"domain": nodes}},
            "xgb_limitdepth": {"max_cached_hist_node": {"domain": nodes}},
        },
    }


def fit_flaml(
    x: pd.DataFrame, y: pd.Series, seed: int, configurations: int, threads: int
) -> Fitted:
    """FLAML with the work budget: `configurations` trials and no time limit
    (docs/adr/0045-a-work-budget.md). Its search still uses its trials' times to choose, so how
    much load moves its results is measured (docs/adr/0049-flaml-under-load.md)."""
    from flaml import AutoML

    automl = AutoML()
    automl.fit(
        x,
        y,
        task="classification",
        metric=sklearn_scorer(y.nunique()),
        time_budget=-1,
        max_iter=configurations,
        n_jobs=threads,
        seed=seed,
        verbose=0,
        log_file_name="",
        **flaml_memory_settings(y.nunique(), x.shape[1]),
    )
    # FLAML's own estimate is its best validation score, chosen over many configurations.
    chosen = {"learner": automl.best_estimator, "config": automl.best_config}
    return Fitted(automl, 1.0 - float(automl.best_loss), {"chosen": chosen})


SYSTEMS: dict[str, Callable[[pd.DataFrame, pd.Series, int, int, int], Fitted]] = {
    "logreg": fit_logreg,
    "lgbm": fit_lgbm,
    "flaml": fit_flaml,
}
