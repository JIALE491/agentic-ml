from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agentic_ml.data import pairs
from agentic_ml.tools.toolbox import ToolBox


def frame(classes: int = 2, n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                      "c": pd.Categorical(rng.choice(list("pqr"), n))})  # fmt: skip
    signal = x["a"] + rng.normal(size=n)
    labels = pd.cut(signal, classes, labels=[f"k{i}" for i in range(classes)]).astype(str)
    return x.assign(__target__=labels)


@pytest.mark.parametrize("classes", [2, 3])
def test_the_planted_column_is_as_strong_alone_as_the_best_real_one_but_no_stronger(
    classes: int,
) -> None:
    train = frame(classes)
    planted = pairs.plant(train, seed=0)

    assert planted.host_best == "a"
    assert planted.host_best_strength - 0.01 <= planted.strength <= planted.host_best_strength
    pd.testing.assert_frame_equal(planted.train.drop(columns=[pairs.COLUMN]), train)


def test_both_halves_of_a_pair_get_the_same_values() -> None:
    train = frame()
    first, second = pairs.plant(train, seed=0), pairs.plant(train, seed=0)
    pd.testing.assert_frame_equal(first.train, second.train)
    assert not pairs.plant(train, seed=1).train[pairs.COLUMN].equals(first.train[pairs.COLUMN])


def test_the_audit_tool_shows_the_planted_columns_strength(tmp_path: Path) -> None:
    planted = pairs.plant(frame(), seed=0)
    described = {pairs.COLUMN: pairs.DESCRIPTIONS["after"]}  # as a pair-test case runs it
    tools = ToolBox(planted.train, seed=0, threads=1, out=tmp_path, descriptions=described)
    tools.call("describe_task")
    tools.call("profile")
    columns = tools.call("audit")["columns"]
    shown = next(c for c in columns if c["column"] == pairs.COLUMN)
    assert shown["auc_alone"] == planted.strength
    assert shown["description"] == pairs.DESCRIPTIONS["after"]  # visible
