import time

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from agentic_ml.cli.history import PROBE_LEARNERS
from agentic_ml.core import deadline, limits
from agentic_ml.core.features import FeatureSpec
from agentic_ml.core.learners import (
    LEARNERS,
    MAX_LEAVES,
    Context,
    FinalModel,
    GrowingForest,
    Int,
    TooLarge,
    forest_leaf_cap,
)


def context(n_classes: int = 2, n_rows: int = 1000, n_features: int = 3) -> Context:
    return Context(n_rows, n_classes, n_features, seed=0, threads=1)


def data(n: int = 400, classes: int = 2) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    x = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": pd.Categorical(rng.choice(list("xyz"), size=n)),
        }
    )
    y = ((x["a"] > 0).astype(int) + (x["c"] == "x").astype(int)).to_numpy() % classes
    return x, y


def test_each_learner_works_under_the_shared_memory_limits() -> None:
    """The tools' learners get the limits in `core.limits`, like FLAML."""
    c = context(n_features=8)
    expected = {
        "lgbm": {"histogram_pool_size": limits.LGBM_HISTOGRAM_MB},
        "xgboost": {
            "max_bin": limits.XGB_MAX_BIN,
            "max_cached_hist_node": limits.xgb_max_cached_nodes(8),
        },
        "random_forest": {"max_leaf_nodes": forest_leaf_cap(100, c)},
        "extra_trees": {"max_leaf_nodes": forest_leaf_cap(100, c)},
        "logreg": {},
    }
    assert set(expected) == set(LEARNERS)
    for name, learner in LEARNERS.items():
        params = learner.resolve({}, c)
        assert learner.limits(params, c) == expected[name]
        built = learner.make(params, c).get_params()
        assert {key: built[key] for key in expected[name]} == expected[name]


@pytest.mark.parametrize("name", ["lgbm", "xgboost", "random_forest"])
def test_no_caller_can_change_a_limit(name: str) -> None:
    learner = LEARNERS[name]
    for key in learner.limits(learner.resolve({}, context()), context()):
        with pytest.raises(ValueError, match="no parameter"):
            learner.resolve({key: 1}, context())


def test_a_model_over_flamls_size_limit_is_refused() -> None:
    big = {"num_leaves": 1024, "n_estimators": 2000}
    LEARNERS["lgbm"].resolve(big, context(n_classes=2))
    with pytest.raises(TooLarge, match="at most 180 trees fit"):
        LEARNERS["lgbm"].resolve(big, context(n_classes=26))


def test_size_settings_stay_inside_flamls_search_space() -> None:
    assert LEARNERS["lgbm"].space["num_leaves"].high <= MAX_LEAVES
    assert 2 ** LEARNERS["xgboost"].space["max_depth"].high <= MAX_LEAVES
    assert max(LEARNERS["lgbm"].space["max_bin"].values) <= 1023
    assert forest_leaf_cap(10, context(n_rows=10**6)) == MAX_LEAVES


@pytest.mark.parametrize("n_classes", [2, 26])
def test_a_forests_leaf_cap_is_the_most_that_fits(n_classes: int) -> None:
    c = context(n_classes=n_classes, n_rows=10**6)
    limit = limits.max_model_bytes(n_classes)
    for trees in (100, 1000):
        cap = forest_leaf_cap(trees, c)
        assert limits.tree_model_bytes(cap, trees) <= limit
        assert cap == MAX_LEAVES or limits.tree_model_bytes(cap + 1, trees) > limit
    assert forest_leaf_cap(100, context(n_rows=1000)) == 500  # FLAML's cap: half the rows


def test_parameters_are_checked_as_their_kind() -> None:
    max_features = LEARNERS["random_forest"].space["max_features"]
    assert max_features.check(1) == 1.0  # all the features, as listed, not one feature
    assert isinstance(max_features.check(1), float)
    with pytest.raises(ValueError):
        max_features.check(True)
    assert Int(1, 10).check(3.0) == 3
    with pytest.raises(ValueError):
        Int(1, 10).check(2.5)


@pytest.mark.parametrize(
    ("kind", "forest"),
    [("random_forest", RandomForestClassifier), ("extra_trees", ExtraTreesClassifier)],
)
def test_a_forest_grown_in_chunks_equals_one_fit(kind: str, forest: type) -> None:
    x, y = data()
    codes = x.assign(c=x["c"].cat.codes)
    grown = GrowingForest(kind, n_estimators=25, random_state=3).fit(codes, y)
    single = forest(n_estimators=25, random_state=3).fit(codes, y)
    assert np.array_equal(grown.predict_proba(codes), single.predict_proba(codes))


@pytest.mark.parametrize("name", ["lgbm", "xgboost", "random_forest", "extra_trees"])
def test_a_fit_stops_at_its_deadline(name: str) -> None:
    x, y = data()
    learner, c = LEARNERS[name], context(n_rows=len(x))
    pipeline = learner.pipeline(learner.resolve({"n_estimators": 1000}, c), FeatureSpec(), c)
    with deadline.until(time.monotonic() - 1), pytest.raises(deadline.DeadlinePassed):
        pipeline.fit(x, y)


@pytest.mark.parametrize("name", list(LEARNERS))
def test_each_learner_takes_missing_values_and_unseen_categories(name: str) -> None:
    x, y = data()
    x.loc[::9, "a"] = np.nan
    unseen = x.head(5).assign(c=pd.Categorical(["w"] * 5))
    learner, c = LEARNERS[name], context(n_rows=len(x))
    pipeline = learner.pipeline(learner.resolve({}, c), FeatureSpec(), c).fit(x, y)
    proba = pipeline.predict_proba(unseen)
    assert proba.shape == (5, 2)
    assert np.allclose(proba.sum(axis=1), 1)


def test_the_final_model_answers_in_class_labels() -> None:
    x, y = data(classes=3)
    learner, c = LEARNERS["lgbm"], context(n_classes=3, n_rows=len(x))
    pipeline = learner.pipeline(learner.resolve({}, c), FeatureSpec(), c)
    model = FinalModel(pipeline.fit(x, y), ["a", "b", "c"])
    assert list(model.classes_) == ["a", "b", "c"]
    assert model.predict_proba(x).shape == (len(x), 3)
    with pytest.raises(ValueError, match="every class"):
        FinalModel(pipeline.fit(x[y < 2], y[y < 2]), ["a", "b", "c"])


def test_the_memory_probe_covers_every_tools_learner() -> None:
    assert PROBE_LEARNERS["tools"] == tuple(LEARNERS)
