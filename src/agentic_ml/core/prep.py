"""Preprocessing shared by the baselines and the tools' learners."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def _categories(x: pd.DataFrame) -> dict[str, pd.Index]:
    return {
        column: pd.Categorical(x[column]).categories
        for column in x.columns
        if not pd.api.types.is_numeric_dtype(x[column])
    }


def _known(values: pd.Series, categories: pd.Index) -> pd.Categorical:
    """The values as the categories seen in training; any other value becomes missing. An
    ordered column stays ordered: LightGBM splits only unordered categories natively, and
    treats ordered ones, as every categorical column in these splits is, as their codes."""
    ordered = isinstance(values.dtype, pd.CategoricalDtype) and bool(values.cat.ordered)
    known = values.astype(object).where(values.isin(categories))
    return pd.Categorical(known, categories=categories, ordered=ordered)


class ToCategory(BaseEstimator, TransformerMixin):
    """Give every non-numeric column the categories seen in training."""

    def fit(self, x: pd.DataFrame, y: Any = None) -> ToCategory:
        self.categories_ = _categories(x)
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        out = x.copy()
        for column, categories in self.categories_.items():
            out[column] = _known(out[column], categories)
        return out


class ToCodes(BaseEstimator, TransformerMixin):
    """Replace every non-numeric column by its category's code in training, as FLAML does for
    XGBoost and the forests. Missing and unseen values become NaN, which those learners treat
    as missing."""

    def fit(self, x: pd.DataFrame, y: Any = None) -> ToCodes:
        self.categories_ = _categories(x)
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        out = x.copy()
        for column, categories in self.categories_.items():
            codes = _known(x[column], categories).codes.astype(float)
            codes[codes < 0] = np.nan
            out[column] = codes
        return out


def as_object(x: pd.DataFrame) -> pd.DataFrame:
    return x.astype(object)


def onehot_scaled() -> ColumnTransformer:
    """Logistic regression's inputs: numbers get the median for missing values and are scaled;
    categories get the most frequent value for missing values and one column each."""
    categorical = make_pipeline(
        FunctionTransformer(as_object),
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    return ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include=np.number)),
            ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
        ]
    )
