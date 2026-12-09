import numpy as np
import pandas as pd
import pytest

from agentic_ml.core.features import FeatureBuilder, FeatureSpec, Transform

KINDS = {"a": "numeric", "b": "numeric", "c": "categorical"}


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "a": np.array([3, 1, 0], dtype="uint8"),
            "b": np.array([1, 5, 0], dtype="uint8"),
            "c": pd.Categorical(["x", "y", None]),
        }
    )


def test_each_transform_makes_what_it_says() -> None:
    spec = FeatureSpec(
        add=(
            Transform("difference", ("a", "b")),
            Transform("ratio", ("a", "b")),
            Transform("product", ("a", "b")),
            Transform("log", ("a",)),
            Transform("is_missing", ("c",)),
        )
    )
    out = FeatureBuilder(spec).fit_transform(frame())
    assert out["a_minus_b"].tolist() == [2.0, -4.0, 0.0]  # small integers don't wrap around
    assert out["a_per_b"].tolist()[:2] == [3.0, 0.2]
    assert np.isnan(out["a_per_b"].iloc[2])  # division by 0 gives a missing value
    assert out["a_times_b"].tolist() == [3.0, 5.0, 0.0]
    assert out["log_a"].tolist() == pytest.approx([np.log(4), np.log(2), 0.0])
    assert out["c_is_missing"].tolist() == [0.0, 0.0, 1.0]


def test_frequency_is_learned_from_the_training_rows_only() -> None:
    train = pd.DataFrame({"c": ["x", "x", "y", None]})
    later = pd.DataFrame({"c": ["x", "y", "z", None]})
    builder = FeatureBuilder(FeatureSpec(add=(Transform("frequency", ("c",)),))).fit(train)
    assert builder.transform(later)["c_frequency"].tolist() == [0.5, 0.25, 0.0, 0.25]


def test_dropped_columns_leave_the_model_inputs() -> None:
    out = FeatureBuilder(FeatureSpec(drop=("b",))).fit_transform(frame())
    assert list(out.columns) == ["a", "c"]
    assert FeatureSpec(drop=("b",)).columns(KINDS) == {"a": "numeric", "c": "categorical"}


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (FeatureSpec(drop=("nope",)), "no column"),
        (FeatureSpec(add=(Transform("log", ("c",)),)), "needs numeric"),
        (FeatureSpec(drop=("a",), add=(Transform("log", ("a",)),)), "is dropped"),
        (FeatureSpec(add=(Transform("ratio", ("a", "a")),)), "two different"),
        (FeatureSpec(add=(Transform("log", ("a",)), Transform("log", ("a",)))), "already"),
        (FeatureSpec(add=(Transform("square", ("a",)),)), "no transform"),
    ],
)
def test_a_feature_set_that_does_not_fit_the_data_is_refused(
    spec: FeatureSpec, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        spec.columns(KINDS)


def test_a_transform_with_the_wrong_number_of_columns_shows_its_form_with_no_column_of_ours() -> (
    None
):
    with pytest.raises(ValueError) as refused:
        FeatureSpec(add=(Transform("difference", ("a",)),)).columns(KINDS)
    assert str(refused.value) == (
        'difference takes 2 columns, not 1: {"kind": "difference", "columns": '
        '["a", "<another numeric column>"]}'
    )


def test_a_misspelt_column_names_the_closest_real_ones() -> None:
    with pytest.raises(ValueError, match="no column 'A' to drop; the closest is a"):
        FeatureSpec(drop=("A",)).columns({"a": "numeric", "b": "numeric"})
