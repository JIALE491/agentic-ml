import numpy as np
import pandas as pd
import pytest

from agentic_ml.baselines.systems import flaml_memory_settings
from agentic_ml.core import limits


def test_flaml_threshold_allows_for_one_tree_per_class() -> None:
    assert flaml_memory_settings(2, 8)["mem_thres"] == limits.MODEL_BYTES
    assert flaml_memory_settings(26, 8)["mem_thres"] == limits.MODEL_BYTES / 26


def test_xgboost_cache_holds_512_mb_of_full_width_nodes() -> None:
    assert limits.xgb_max_cached_nodes(8) == 16384
    assert limits.xgb_max_cached_nodes(100) == 1310


@pytest.mark.parametrize(
    ("learner", "param", "expected"),
    [
        ("lgbm", "histogram_pool_size", limits.LGBM_HISTOGRAM_MB),
        ("xgboost", "max_cached_hist_node", limits.xgb_max_cached_nodes(2)),
        ("xgb_limitdepth", "max_cached_hist_node", limits.xgb_max_cached_nodes(2)),
    ],
)
def test_flaml_passes_each_cache_cap(learner: str, param: str, expected: int) -> None:
    from flaml import AutoML

    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    y = pd.Series(np.where(x["a"] + rng.normal(size=300) > 0, "yes", "no"))
    automl = AutoML()
    automl.fit(
        x, y, task="classification", estimator_list=[learner], max_iter=2, verbose=0,
        log_file_name="", **flaml_memory_settings(2, x.shape[1]),
    )  # fmt: skip
    assert automl.model.estimator.get_params()[param] == expected
