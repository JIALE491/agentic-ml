"""Runs inside the sandbox: fit the largest configuration one learner can still pick.

For a FLAML learner, that takes every size setting at the top of FLAML's search space, and as
many trees as `mem_thres` allows, with the caches capped as in `flaml_memory_settings`. For a
tools learner (`core.learners`), it takes every size setting at the top of the tools' bounds,
and as many trees as the same memory limit allows. Reads only the training split,
/data/train.parquet, and writes /out/probe.json (docs/adr/0016-memory-caps.md).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd

from agentic_ml.baselines.systems import flaml_memory_settings
from agentic_ml.core import deadline, limits
from agentic_ml.core.features import FeatureSpec
from agentic_ml.core.learners import LEARNERS as TOOL_LEARNERS
from agentic_ml.core.learners import Choice, Context, Float, Int
from agentic_ml.core.memory import peak_memory_mb

TARGET = "__target__"
LEARNERS = ("lgbm", "xgboost", "xgb_limitdepth", "rf", "extra_tree", "sgd", "lrl1")
SMALLEST_IS_LARGEST = ("min_child_samples", "min_child_weight", "min_samples_leaf")


def largest_tools_params(name: str, ctx: Context) -> dict[str, Any]:
    """Each size setting at its largest (the least regularised, for logistic regression), then
    as many trees as the memory limit allows."""
    learner = TOOL_LEARNERS[name]
    params: dict[str, Any] = {}
    for key, param in learner.space.items():
        if isinstance(param, Choice):
            numbers = [v for v in param.values if isinstance(v, float | int)]
            params[key] = max(numbers) if numbers else learner.defaults[key]
        elif isinstance(param, Int | Float):
            params[key] = param.low if key in SMALLEST_IS_LARGEST else param.high
    if learner.size is not None:
        leaves, _ = learner.size(params)
        fits = int(limits.max_model_bytes(ctx.n_classes) // limits.tree_model_bytes(leaves, 1))
        params["n_estimators"] = min(params["n_estimators"], fits)
    return params


def largest_config(learner: str, rows: int, n_classes: int, n_features: int) -> dict[str, Any]:
    """FLAML's upper bounds are exclusive, hence the `- 1`s (flaml/automl/model.py)."""
    upper = max(5, min(32768, rows)) - 1
    if learner == "lgbm":
        config: dict[str, Any] = {"num_leaves": upper, "log_max_bin": 10, "min_child_samples": 2}
    elif learner == "xgboost":
        config = {"max_leaves": upper, "max_depth": 0, "min_child_weight": 0.001}
    elif learner == "xgb_limitdepth":
        config = {"max_depth": min(max(6, int(math.log2(rows))), 16) - 1, "min_child_weight": 0.001}
    elif learner in ("rf", "extra_tree"):
        config = {"max_leaves": max(5, min(32768, rows >> 1)) - 1, "max_features": 1.0}
        upper = max(5, min(2048, rows)) - 1
    else:
        return {}  # linear models: no size settings
    for name, setting in (
        flaml_memory_settings(n_classes, n_features)["custom_hp"].get(learner, {}).items()
    ):
        config[name] = setting["domain"]
    return config


def what_was_built(learner: str, fitted: Any) -> dict[str, int]:
    """Trees in the fitted model (rounds times classes, for boosting) and leaves in its first tree,
    to show the configuration was really built."""
    if learner == "lgbm":
        booster = fitted.booster_
        first = booster.dump_model(num_iteration=1)["tree_info"][0]
        return {"trees_built": booster.num_trees(), "first_tree_leaves": first["num_leaves"]}
    if learner in ("xgboost", "xgb_limitdepth"):
        dump = fitted.get_booster().get_dump()
        return {"trees_built": len(dump), "first_tree_leaves": dump[0].count("leaf=")}
    if learner in ("rf", "extra_tree", "random_forest", "extra_trees"):
        return {
            "trees_built": len(fitted.estimators_),
            "first_tree_leaves": int(fitted.estimators_[0].tree_.n_leaves),
        }
    return {}


def probe_tools_learner(
    name: str, train: pd.DataFrame, budget: int, threads: int
) -> dict[str, Any]:
    """Fit one tools learner at its largest on every row, stopping at the budget if need be."""
    x = train.drop(columns=[TARGET])
    y = train[TARGET].astype("category").cat.codes.to_numpy()
    ctx = Context(len(x), int(y.max()) + 1, x.shape[1], seed=0, threads=threads)
    params = largest_tools_params(name, ctx)
    pipeline = TOOL_LEARNERS[name].pipeline(params, FeatureSpec(), ctx)
    start = time.monotonic()
    stopped = False
    try:
        with deadline.until(start + budget):
            pipeline.fit(x, y)
    except deadline.DeadlinePassed:
        stopped = True
    seconds = time.monotonic() - start
    peak = peak_memory_mb()
    fitted = pipeline.named_steps["model"]
    built = {} if stopped else what_was_built(name, getattr(fitted, "forest_", fitted))
    return {
        "learner": name,
        "rows": len(x),
        "features": x.shape[1],
        "classes": ctx.n_classes,
        "config": params,
        "limits": TOOL_LEARNERS[name].limits(params, ctx),
        "stopped_at_budget": stopped,
        "seconds": round(seconds, 1),
        "peak_memory_mb": peak,
        **built,
    }


def probe_flaml_learner(
    learner: str, train: pd.DataFrame, budget: int, threads: int, out: Path
) -> None:
    from flaml.automl import model
    from flaml.automl.task.factory import task_factory

    if learner not in LEARNERS:
        raise ValueError(f"FLAML has no learner {learner!r} here")
    y = train.pop(TARGET).astype("category").cat.codes
    x = train.apply(lambda c: c if pd.api.types.is_numeric_dtype(c) else c.astype("category"))
    n_classes = int(y.nunique())
    classes = {
        "lgbm": model.LGBMEstimator,
        "xgboost": model.XGBoostSklearnEstimator,
        "xgb_limitdepth": model.XGBoostLimitDepthEstimator,
        "rf": model.RandomForestEstimator,
        "extra_tree": model.ExtraTreesEstimator,
        "sgd": model.SGDEstimator,
        "lrl1": model.LRL1Classifier,
    }
    config = largest_config(learner, len(x), n_classes, x.shape[1])
    estimator_class = classes[learner]
    size_mib = None
    if config:
        threshold = flaml_memory_settings(n_classes, x.shape[1])["mem_thres"]
        one_tree = estimator_class.size({**config, "n_estimators": 1})
        upper = max(5, min(2048 if learner in ("rf", "extra_tree") else 32768, len(x))) - 1
        config["n_estimators"] = min(upper, int(threshold // one_tree))
        size_mib = round(estimator_class.size(config) / 2**20, 1)
    task = task_factory("binary" if n_classes == 2 else "multiclass")
    estimator = estimator_class(task=task, n_jobs=threads, **config)
    start = time.monotonic()
    estimator.fit(x, y, budget=budget)
    seconds = time.monotonic() - start
    peak = peak_memory_mb()  # read before the checks below, which use memory of their own
    report = {
        "learner": learner,
        "rows": len(x),
        "features": x.shape[1],
        "classes": n_classes,
        "config": config,
        "flaml_size_mib": size_mib,
        "seconds": round(seconds, 1),
        "peak_memory_mb": peak,
        **what_was_built(learner, estimator.model),
    }
    (out / "probe.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("flaml", "tools"), default="flaml")
    parser.add_argument("--learner", required=True)
    parser.add_argument("--budget-seconds", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--train", type=Path, default=Path("/data/train.parquet"))
    parser.add_argument("--out", type=Path, default=Path("/out"))
    args = parser.parse_args()

    train = pd.read_parquet(args.train)
    if args.family == "tools":
        report = probe_tools_learner(args.learner, train, args.budget_seconds, args.threads)
        (args.out / "probe.json").write_text(json.dumps(report, indent=2) + "\n")
        return
    probe_flaml_learner(args.learner, train, args.budget_seconds, args.threads, args.out)


if __name__ == "__main__":
    main()
