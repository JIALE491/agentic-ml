"""The learners the tools can fit (docs/adr/0020-ml-core-and-tools.md).

A learner is a registry entry: its parameters with their bounds and defaults, and the memory
limits it always works under (docs/adr/0016-memory-caps.md). Callers can set only the
parameters in its space. The limits are not parameters, so no caller can change them. Every
size setting stays inside FLAML's search space, and `agentic-ml memory-probe` fits each
learner at its largest.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import xgboost
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from agentic_ml.core import deadline, limits
from agentic_ml.core.features import FeatureBuilder, FeatureSpec
from agentic_ml.core.prep import ToCategory, ToCodes, onehot_scaled

MAX_LEAVES = 32767  # FLAML's largest leaf count (its upper bound of 32,768 is exclusive)
FOREST_CHUNKS = 10  # a forest checks its deadline between chunks of trees


class TooLarge(ValueError):
    """A configuration over the memory limit."""


@dataclass(frozen=True)
class Int:
    low: int
    high: int
    log: bool = False

    def sample(self, rng: np.random.Generator) -> int:
        if self.log:
            return round(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))
        return int(rng.integers(self.low, self.high + 1))

    def check(self, value: Any) -> int:
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value != int(value)
        ):
            raise ValueError(f"must be a whole number from {self.low} to {self.high}")
        if not self.low <= value <= self.high:
            raise ValueError(f"must be from {self.low} to {self.high}")
        return int(value)

    def nearest(self, value: Any) -> int | None:
        """The allowed value closest to a number that was refused; None for a non-number."""
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            return None
        return int(min(max(round(value), self.low), self.high))

    def describe(self) -> dict[str, Any]:
        return {"type": "integer", "low": self.low, "high": self.high, "log_scale": self.log}


@dataclass(frozen=True)
class Float:
    low: float
    high: float
    log: bool = False

    def sample(self, rng: np.random.Generator) -> float:
        if self.log:
            return math.exp(rng.uniform(math.log(self.low), math.log(self.high)))
        return float(rng.uniform(self.low, self.high))

    def check(self, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"must be a number from {self.low} to {self.high}")
        if not (math.isfinite(value) and self.low <= value <= self.high):
            raise ValueError(f"must be from {self.low} to {self.high}")
        return float(value)

    def nearest(self, value: Any) -> float | None:
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            return None
        return float(min(max(value, self.low), self.high))

    def describe(self) -> dict[str, Any]:
        return {"type": "number", "low": self.low, "high": self.high, "log_scale": self.log}


@dataclass(frozen=True)
class Choice:
    values: tuple[Any, ...]

    def sample(self, rng: np.random.Generator) -> Any:
        return self.values[int(rng.integers(len(self.values)))]

    def check(self, value: Any) -> Any:
        # The listed value is returned, so that 1 means 1.0 (all features), not one feature.
        for listed in self.values:
            same_kind = isinstance(value, bool | str) == isinstance(listed, bool | str)
            if same_kind and value == listed:
                return listed
        raise ValueError(f"must be one of {list(self.values)}")

    def nearest(self, value: Any) -> Any:
        """For a number, the closest listed number; otherwise None."""
        numbers = [v for v in self.values if isinstance(v, int | float) and not isinstance(v, bool)]
        if isinstance(value, bool) or not isinstance(value, int | float) or not numbers:
            return None
        return min(numbers, key=lambda v: abs(v - value))

    def describe(self) -> dict[str, Any]:
        return {"type": "choice", "values": list(self.values)}


Param = Int | Float | Choice


@dataclass(frozen=True)
class Context:
    """What a learner needs to know about the data it is built for."""

    n_rows: int
    n_classes: int
    n_features: int  # the model's input columns, after the feature set
    seed: int
    threads: int


@dataclass(frozen=True)
class Learner:
    name: str
    summary: str
    space: Mapping[str, Param]
    defaults: Mapping[str, Any]
    prep: Callable[[], Any]
    make: Callable[[dict[str, Any], Context], Any]
    limits: Callable[[dict[str, Any], Context], dict[str, Any]]  # the memory limits it gets
    size: Callable[[dict[str, Any]], tuple[int, int]] | None = None  # (leaves a tree, rounds)

    def resolve(self, params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
        """The defaults with `params` set, each checked against its bounds and the whole against
        the memory limit. Raises ValueError (TooLarge for the limit) saying what to change."""
        unknown = sorted(set(params) - set(self.space))
        if unknown:
            raise ValueError(
                f"{self.name} has no parameter {unknown[0]!r}; it takes {', '.join(self.space)}"
            )
        resolved = dict(self.defaults)
        for key, value in params.items():
            try:
                resolved[key] = self.space[key].check(value)
            except ValueError as error:
                raise ValueError(f"{key} {error}") from None
        if self.size is not None:
            leaves, trees = self.size(resolved)
            limit = limits.max_model_bytes(ctx.n_classes)
            if limits.tree_model_bytes(leaves, trees) > limit:
                fits = int(limit // limits.tree_model_bytes(leaves, 1))
                raise TooLarge(
                    f"too large for the memory limit: with {leaves} leaves a tree and "
                    f"{ctx.n_classes} classes, at most {fits} trees fit"
                )
        return resolved

    def pipeline(self, params: dict[str, Any], features: FeatureSpec, ctx: Context) -> Pipeline:
        return Pipeline(
            [
                ("features", FeatureBuilder(features)),
                ("prep", self.prep()),
                ("model", self.make(params, ctx)),
            ]
        )


class _StopAtDeadline:
    """A LightGBM callback, run after each round."""

    order = 100  # after LightGBM's own callbacks

    def __call__(self, env: Any) -> None:
        deadline.check()


class StoppableLGBM(LGBMClassifier):
    """LightGBM that stops at the current deadline (`core.deadline`)."""

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        kwargs["callbacks"] = [*(kwargs.get("callbacks") or []), _StopAtDeadline()]
        return super().fit(*args, **kwargs)


class XGBoostDeadline(xgboost.callback.TrainingCallback):
    """Stop XGBoost at the current deadline, checked after each round."""

    def after_iteration(self, model: Any, epoch: int, evals_log: Any) -> bool:
        deadline.check()
        return False


class GrowingForest(ClassifierMixin, BaseEstimator):
    """A random forest or extra-trees model, grown a chunk of trees at a time so that a fit can
    stop at the current deadline. Growing with `warm_start` builds the same trees as one fit."""

    def __init__(
        self,
        kind: str = "random_forest",
        n_estimators: int = 100,
        max_features: Any = "sqrt",
        min_samples_leaf: int = 1,
        criterion: str = "gini",
        max_leaf_nodes: int | None = None,
        random_state: int | None = None,
        n_jobs: int | None = None,
    ) -> None:
        self.kind = kind
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.max_leaf_nodes = max_leaf_nodes
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, x: Any, y: Any) -> GrowingForest:
        forest_class = (
            RandomForestClassifier if self.kind == "random_forest" else ExtraTreesClassifier
        )
        step = math.ceil(self.n_estimators / FOREST_CHUNKS)
        forest = forest_class(
            n_estimators=step,
            warm_start=True,
            max_features=self.max_features,
            min_samples_leaf=self.min_samples_leaf,
            criterion=self.criterion,
            max_leaf_nodes=self.max_leaf_nodes,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        for trees in range(step, self.n_estimators + step, step):
            deadline.check()
            forest.set_params(n_estimators=min(trees, self.n_estimators))
            forest.fit(x, y)
        self.forest_ = forest
        self.classes_ = forest.classes_
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        return np.asarray(self.forest_.predict_proba(x))


def forest_leaf_cap(trees: int, ctx: Context) -> int:
    """The most leaves a forest's tree may have: as many as the memory limit allows with this
    many trees, and no more than FLAML allows (half the rows, at most 32,767)."""
    by_memory = math.floor((limits.max_model_bytes(ctx.n_classes) / (8 * trees) + 3) / 7)
    return max(4, min(by_memory, ctx.n_rows // 2, MAX_LEAVES))


def _lgbm_limits(params: dict[str, Any], ctx: Context) -> dict[str, Any]:
    return {"histogram_pool_size": limits.LGBM_HISTOGRAM_MB}


def _make_lgbm(params: dict[str, Any], ctx: Context) -> Any:
    # `deterministic` and `force_col_wise` only fix run-to-run noise, as in the baseline.
    return StoppableLGBM(
        **params,
        **_lgbm_limits(params, ctx),
        subsample_freq=1 if params["subsample"] < 1 else 0,
        random_state=ctx.seed,
        n_jobs=ctx.threads,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )


def _xgb_limits(params: dict[str, Any], ctx: Context) -> dict[str, Any]:
    return {
        "max_bin": limits.XGB_MAX_BIN,
        "max_cached_hist_node": limits.xgb_max_cached_nodes(ctx.n_features),
    }


def _make_xgb(params: dict[str, Any], ctx: Context) -> Any:
    return xgboost.XGBClassifier(
        **params,
        **_xgb_limits(params, ctx),
        tree_method="hist",
        random_state=ctx.seed,
        n_jobs=ctx.threads,
        verbosity=0,
        callbacks=[XGBoostDeadline()],
    )


def _forest_limits(params: dict[str, Any], ctx: Context) -> dict[str, Any]:
    return {"max_leaf_nodes": forest_leaf_cap(params["n_estimators"], ctx)}


def _forest(kind: str) -> Callable[[dict[str, Any], Context], Any]:
    def make(params: dict[str, Any], ctx: Context) -> Any:
        return GrowingForest(
            kind, **params, **_forest_limits(params, ctx), random_state=ctx.seed, n_jobs=ctx.threads
        )

    return make


def _make_logreg(params: dict[str, Any], ctx: Context) -> Any:
    return LogisticRegression(C=params["C"], max_iter=2000)


REG_LAMBDA = Choice((0.0, 0.001, 0.01, 0.1, 1.0, 10.0))
FOREST_SPACE: dict[str, Param] = {
    "n_estimators": Int(10, 1000, log=True),
    "max_features": Choice(("sqrt", "log2", 0.25, 0.5, 0.75, 1.0)),
    "min_samples_leaf": Int(1, 32, log=True),
    "criterion": Choice(("gini", "entropy")),
}
FOREST_DEFAULTS = {
    "n_estimators": 100,
    "max_features": "sqrt",
    "min_samples_leaf": 1,
    "criterion": "gini",
}

LEARNERS: dict[str, Learner] = {
    "lgbm": Learner(
        name="lgbm",
        summary="LightGBM boosted trees",
        space={
            "n_estimators": Int(10, 2000, log=True),
            "learning_rate": Float(0.005, 0.5, log=True),
            "num_leaves": Int(2, 1024, log=True),
            "min_child_samples": Int(2, 200, log=True),
            "subsample": Float(0.3, 1.0),
            "colsample_bytree": Float(0.3, 1.0),
            "reg_lambda": REG_LAMBDA,
            "max_bin": Choice((63, 127, 255, 511, 1023)),
        },
        defaults={
            "n_estimators": 100,
            "learning_rate": 0.1,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_lambda": 0.0,
            "max_bin": 255,
        },
        prep=ToCategory,
        make=_make_lgbm,
        limits=_lgbm_limits,
        size=lambda p: (p["num_leaves"], p["n_estimators"]),
    ),
    "xgboost": Learner(
        name="xgboost",
        summary="XGBoost boosted trees, grown depth-wise; categories as codes",
        space={
            "n_estimators": Int(10, 2000, log=True),
            "learning_rate": Float(0.005, 0.5, log=True),
            "max_depth": Int(1, 12),
            "min_child_weight": Float(0.01, 100.0, log=True),
            "subsample": Float(0.3, 1.0),
            "colsample_bytree": Float(0.3, 1.0),
            "reg_lambda": REG_LAMBDA,
        },
        defaults={
            "n_estimators": 100,
            "learning_rate": 0.3,
            "max_depth": 6,
            "min_child_weight": 1.0,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_lambda": 1.0,
        },
        prep=ToCodes,
        make=_make_xgb,
        limits=_xgb_limits,
        size=lambda p: (2 ** p["max_depth"], p["n_estimators"]),
    ),
    "random_forest": Learner(
        name="random_forest",
        summary="scikit-learn random forest; categories as codes",
        space=FOREST_SPACE,
        defaults=FOREST_DEFAULTS,
        prep=ToCodes,
        make=_forest("random_forest"),
        limits=_forest_limits,
    ),
    "extra_trees": Learner(
        name="extra_trees",
        summary="scikit-learn extremely randomized trees; categories as codes",
        space=FOREST_SPACE,
        defaults=FOREST_DEFAULTS,
        prep=ToCodes,
        make=_forest("extra_trees"),
        limits=_forest_limits,
    ),
    "logreg": Learner(
        name="logreg",
        summary="logistic regression on scaled numbers and one-hot categories",
        space={"C": Float(1e-4, 1e4, log=True)},
        defaults={"C": 1.0},
        prep=onehot_scaled,
        make=_make_logreg,
        limits=lambda p, ctx: {},
    ),
}


class FinalModel:
    """The finished model: a pipeline trained on class codes that answers in class labels,
    as the scoring container expects (`sandbox/jobs/predict.py`)."""

    def __init__(self, pipeline: Pipeline, classes: Sequence[str]) -> None:
        if list(pipeline.classes_) != list(range(len(classes))):
            raise ValueError("the final model must be trained on every class")
        self.pipeline = pipeline
        self.classes_ = np.array(classes, dtype=object)

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.pipeline.predict_proba(x))


def describe() -> dict[str, Any]:
    return {
        name: {
            "summary": learner.summary,
            "parameters": {
                key: {**param.describe(), "default": learner.defaults[key]}
                for key, param in learner.space.items()
            },
        }
        for name, learner in LEARNERS.items()
    }
