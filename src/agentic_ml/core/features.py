"""Feature sets: which columns to drop and which to add (docs/adr/0020-ml-core-and-tools.md).

A feature set is the first step of every model pipeline, so in cross-validation it is fitted
on each training fold alone. Only `frequency` learns anything from the data, and it never
sees the target.
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# kind: (number of input columns, whether they must be numeric, what it makes from a and b)
TRANSFORMS: dict[str, tuple[int, bool, str]] = {
    "log": (1, True, "sign(a) * log(1 + |a|)"),
    "ratio": (2, True, "a / b, missing where b is 0"),
    "difference": (2, True, "a - b"),
    "product": (2, True, "a * b"),
    "is_missing": (1, False, "1 where a is missing, else 0"),
    "frequency": (1, False, "the share of training rows that have the same value of a"),
}


@dataclass(frozen=True)
class Transform:
    kind: str
    columns: tuple[str, ...]

    @property
    def name(self) -> str:
        a, b = self.columns[0], self.columns[-1]
        return {
            "log": f"log_{a}",
            "ratio": f"{a}_per_{b}",
            "difference": f"{a}_minus_{b}",
            "product": f"{a}_times_{b}",
            "is_missing": f"{a}_is_missing",
            "frequency": f"{a}_frequency",
        }[self.kind]


@dataclass(frozen=True)
class FeatureSpec:
    drop: tuple[str, ...] = ()
    add: tuple[Transform, ...] = ()

    @classmethod
    def from_json(cls, drop: Sequence[str], add: Sequence[Mapping[str, Any]]) -> FeatureSpec:
        return cls(tuple(drop), tuple(Transform(t["kind"], tuple(t["columns"])) for t in add))

    def to_json(self) -> dict[str, Any]:
        return {
            "drop": list(self.drop),
            "add": [{"kind": t.kind, "columns": list(t.columns)} for t in self.add],
        }

    def columns(self, kinds: Mapping[str, str]) -> dict[str, str]:
        """The model's input columns and their kinds. Raises ValueError, saying what is wrong,
        if the set doesn't fit these columns."""
        for column in self.drop:
            if column not in kinds:
                raise ValueError(f"there is no column {column!r} to drop{closest(column, kinds)}")
        if len(set(self.drop)) < len(self.drop):
            raise ValueError("a column is dropped twice")
        out = {column: kind for column, kind in kinds.items() if column not in self.drop}
        for t in self.add:
            if t.kind not in TRANSFORMS:
                raise ValueError(f"there is no transform {t.kind!r}")
            arity, numeric, _ = TRANSFORMS[t.kind]
            if len(t.columns) != arity:
                kind = "numeric column" if numeric else "column"
                given = [*t.columns[:arity], *[f"<another {kind}>"] * (arity - len(t.columns))]
                form = json.dumps({"kind": t.kind, "columns": given[:arity]})
                raise ValueError(
                    f"{t.kind} takes {arity} column{'s' if arity > 1 else ''}, not "
                    f"{len(t.columns)}: {form}"
                )
            if len(set(t.columns)) < arity:
                raise ValueError(f"{t.kind} needs two different columns")
            for column in t.columns:
                if column not in kinds:
                    raise ValueError(f"there is no column {column!r}{closest(column, kinds)}")
                if column in self.drop:
                    raise ValueError(f"{column!r} is dropped, so no feature can use it")
                if numeric and kinds[column] != "numeric":
                    raise ValueError(f"{t.kind} needs numeric columns; {column!r} is categorical")
            if t.name in out:
                raise ValueError(f"there is already a column {t.name!r}")
            out[t.name] = "numeric"
        return out


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Apply a feature set to a frame of the original columns."""

    def __init__(self, spec: FeatureSpec | None = None) -> None:
        self.spec = spec

    def fit(self, x: pd.DataFrame, y: Any = None) -> FeatureBuilder:
        self.frequencies_: dict[str, tuple[dict[Any, float], float]] = {}
        for t in (self.spec or FeatureSpec()).add:
            if t.kind == "frequency":
                values = x[t.columns[0]]
                shares = values.dropna().astype(object).value_counts() / len(values)
                self.frequencies_[t.name] = (shares.to_dict(), float(values.isna().mean()))
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        spec = self.spec or FeatureSpec()
        out = x.drop(columns=list(spec.drop))
        for t in spec.add:
            out[t.name] = self._make(t, x)
        return out

    def _make(self, t: Transform, x: pd.DataFrame) -> pd.Series:
        if t.kind == "is_missing":
            return x[t.columns[0]].isna().astype(float)
        if t.kind == "frequency":
            shares, missing = self.frequencies_[t.name]
            values = x[t.columns[0]]
            made = values.astype(object).map(shares).astype(float).fillna(0.0)  # 0: never seen
            return made.mask(values.isna(), missing)
        a = x[t.columns[0]].astype(float)  # floats, so that small integer types can't wrap
        if t.kind == "log":
            return pd.Series(np.sign(a) * np.log1p(a.abs()), index=x.index)
        b = x[t.columns[1]].astype(float)
        if t.kind == "ratio":
            return a / b.where(b != 0)
        if t.kind == "difference":
            return a - b
        return a * b


def closest(column: str, columns: Iterable[str]) -> str:
    """'; the closest are ...', naming the real columns a misspelt name may have meant."""
    by_lower: dict[str, str] = {}
    for name in columns:
        by_lower.setdefault(name.lower(), name)
    matches = difflib.get_close_matches(column.lower(), list(by_lower), n=3, cutoff=0.6)
    near = [by_lower[m] for m in matches]
    return f"; the closest {'is' if len(near) == 1 else 'are'} {', '.join(near)}" if near else ""


def describe() -> dict[str, Any]:
    return {
        kind: {"columns": arity, "numeric_only": numeric, "makes": makes}
        for kind, (arity, numeric, makes) in TRANSFORMS.items()
    }
