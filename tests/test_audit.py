import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer

from agentic_ml.core.audit import ColumnAudit, OneColumn, audit_columns
from agentic_ml.core.cv import folds


def audit(x: pd.DataFrame, y: np.ndarray) -> dict[str, ColumnAudit]:
    kinds = {c: "numeric" if c != "colour" else "categorical" for c in x.columns}
    return {a.column: a for a in audit_columns(x, y, folds(y, 0), get_scorer("roc_auc"), kinds)}


def test_a_column_close_to_the_target_stands_out_and_noise_does_not() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=1000)
    x = pd.DataFrame(
        {
            "close": y + rng.normal(scale=0.3, size=1000),
            "noise": rng.normal(size=1000),
            "colour": pd.Categorical(rng.choice(list("abc"), size=1000)),
        }
    )
    found = audit(x, y)
    assert found["close"].auc_alone > 0.9
    assert abs(found["noise"].auc_alone - 0.5) < 0.06
    assert abs(found["colour"].auc_alone - 0.5) < 0.06
    assert found["noise"].auc_missing is None


def test_missing_values_that_depend_on_the_target_show_up() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=1000)
    holes = rng.normal(size=1000)
    holes[(y == 1) & (rng.random(1000) < 0.6)] = np.nan
    found = audit(pd.DataFrame({"holes": holes}), y)
    assert found["holes"].auc_missing > 0.75


def test_one_column_gives_a_value_it_never_saw_the_overall_shares() -> None:
    model = OneColumn().fit(pd.DataFrame({"c": ["a", "a", "b", "b"]}), np.array([0, 0, 1, 1]))
    proba = model.predict_proba(pd.DataFrame({"c": ["a", "z", None]}))
    assert proba[0, 0] > 0.8
    assert proba[1].tolist() == [0.5, 0.5]
    assert proba[2].tolist() == [0.5, 0.5]  # no missing value in training either
