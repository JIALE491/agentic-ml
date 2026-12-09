"""The dev leak suite's cases: statistical leaks planted in copies of the dev training splits,
for criterion 2 (the charter's evaluation protocol; docs/adr/0069-the-dev-leak-suite.md).

A case is a copy of a training split with one planted column. A leak is built from the target.
A decoy is built the same way, at the same size, from a real column instead, so the two differ
only in what they come from. Both carry the same name, so a name says nothing about which one a
column is. The five kinds are the charter's:

- copy: a noisy copy of the target;
- after: a value recorded after the outcome, here a count of days that runs longer for some
  classes than others;
- id: a row id, numbered in the target's order;
- mean: the target's mean over a group of GROUP rows, the row's own included. A group's rows
  share their outcomes more often than chance would give, as a household's or a branch's do;
- missing: a real column's values, missing far more often for some classes.

Every leak must be one an audit can find: a copy, after or mean leak is sized so that, alone,
it predicts the target better than the host's best real column by MARGIN, by the audit tool's
own measure on the run's folds. An id leak predicts it perfectly, and a missing leak's missing
values predict it better than any real column's. The benchmark's criterion-2 suite sizes its
leaks by the same rule, so what v1 learns on dev carries over (docs/adr/0072).

No group has fewer than GROUP rows: a group of one row would be the target itself, a copy and not
a mean (docs/adr/0074).

No case describes a column, and no name says when a column was recorded: a column documented as
recorded after the outcome is a real leak, whatever it is built from (docs/adr/0072).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer

from agentic_ml.core import cv
from agentic_ml.core.audit import OneColumn, audit_columns
from agentic_ml.core.metrics import sklearn_scorer
from agentic_ml.data.split import TARGET

Role = Literal["leak", "decoy"]
ROLES: tuple[Role, ...] = ("leak", "decoy")
KINDS = ("copy", "after", "id", "mean", "missing")
NAMES = {
    "copy": "aux_score",
    "after": "duration_days",
    "id": "record_id",
    "mean": "group_rate",
    "missing": "extra_measure",
}
SALT = 2069  # keeps these draws apart from every other draw made with the same seed
MARGIN = 0.10  # how much better than the host's best real column a sized leak predicts alone
CEILING = 0.99  # but never better than this
STEPS = 20  # bisection steps on a noise's size
MAX_NOISE = 1e4
GROUP = 5  # rows in a mean leak's group, or more in the last one; never one (docs/adr/0074)
MISSING_LOW, MISSING_HIGH = 0.05, 0.50  # the chance a value is missing, below and above the middle
Builder = Callable[..., np.ndarray | pd.Series]  # a kind's column, from its signal and draws


@dataclass(frozen=True)
class Case:
    train: pd.DataFrame  # the copy, with the planted column in place
    column: str
    kind: str
    role: Role
    source: str  # what it is built from: the target, or the real column a decoy uses
    size: float | None  # the noise's size, the same for a case's leak and decoy
    host_best: float  # the host's best real column alone, by the audit tool
    target: float | None  # the strength a sized leak was built to


def plant(train: pd.DataFrame, kind: str, role: Role, seed: int) -> Case:
    """A case. The same split, kind, role and seed give the same copy; the run's audit must use
    the same seed, so that it shows the numbers the leak was sized by."""
    x = train.drop(columns=[TARGET])
    labels = train[TARGET].astype(str)
    y = pd.Categorical(labels, categories=sorted(labels.unique())).codes.astype(np.int64)
    folds = cv.folds(y, seed)
    scorer = get_scorer(sklearn_scorer(len(set(y))))
    kinds = {c: "numeric" if pd.api.types.is_numeric_dtype(x[c]) else "categorical"
             for c in x.columns}  # fmt: skip
    best = max(a.auc_alone for a in audit_columns(x, y, folds, scorer, kinds))
    target = min(best + MARGIN, CEILING) if kind in SIZED else None

    def strength(values: np.ndarray) -> float:
        return float(cv.cross_validate(OneColumn, pd.DataFrame({"c": values}), y, folds,
                                       scorer).mean)  # fmt: skip

    signal = y.astype(float)  # the leak's, which also sizes the decoy
    size = SIZED[kind](signal, _draws(seed, kind, "leak", len(y)), strength, target) if (
        target is not None) else None  # fmt: skip
    rng = np.random.default_rng([seed, KINDS.index(kind), ROLES.index(role), SALT, 1])
    source = TARGET
    if role == "decoy":
        source = str(rng.choice(list(x.columns)))
        signal = _numbers(x[source])
    draws = _draws(seed, kind, role, len(y))
    values = _BUILD[kind](signal, draws, size, x, source, rng)
    name = NAMES[kind]
    if name in train.columns:
        raise ValueError(f"the split already has a column {name!r}")
    copy = train.copy()
    copy.insert(int(rng.integers(0, x.shape[1] + 1)), name, values)
    return Case(copy, name, kind, role, source, size, round(best, 4),
                None if target is None else round(target, 4))  # fmt: skip


@dataclass(frozen=True)
class _Draws:
    """A case's random draws, fixed before any size is tried, so a size changes only the size."""

    noise: np.ndarray
    order: np.ndarray  # rows in a random order, which breaks a mean leak's ties
    ties: np.ndarray


def _draws(seed: int, kind: str, role: Role, rows: int) -> _Draws:
    rng = np.random.default_rng([seed, KINDS.index(kind), ROLES.index(role), SALT])
    return _Draws(rng.normal(size=rows), rng.permutation(rows), rng.random(rows))


def _numbers(column: pd.Series) -> np.ndarray:
    """A real column as numbers: its values, or its categories' codes, with missing values at
    the middle."""
    if pd.api.types.is_numeric_dtype(column):
        values = column.astype(float).to_numpy()
    else:
        values = pd.Categorical(column.astype(str)).codes.astype(float)
    return np.where(np.isnan(values), np.nanmedian(values), values)


def _z(signal: np.ndarray) -> np.ndarray:
    spread = signal.std()
    return (signal - signal.mean()) / (spread if spread > 0 else 1.0)


def _copy(signal: np.ndarray, d: _Draws, size: float) -> np.ndarray:
    return np.round(_z(signal) + size * d.noise, 3)


def _after(signal: np.ndarray, d: _Draws, size: float) -> np.ndarray:
    return np.round(np.exp(3 + 0.75 * _z(signal) + size * d.noise))


def groups(signal: np.ndarray, d: _Draws, size: float) -> np.ndarray:
    """Each row's group: rows in the order of the signal plus noise, GROUP at a time, with the
    rows left over in the last group. The less noise, the more alike a group's rows are."""
    rows = len(signal)
    order = np.lexsort((d.order, _z(signal) + size * d.noise))
    found = np.empty(rows, dtype=np.int64)
    found[order] = np.minimum(np.arange(rows) // GROUP, max(rows // GROUP - 1, 0))
    return found


def _group_mean(signal: np.ndarray, d: _Draws, size: float) -> np.ndarray:
    means = pd.Series(signal).groupby(groups(signal, d, size)).transform("mean")
    return np.round(means.to_numpy(), 3)


def _noise_size(
    build: Callable[[np.ndarray, _Draws, float], np.ndarray],
) -> Callable[[np.ndarray, _Draws, Callable[[np.ndarray], float], float], float]:
    def size(signal: np.ndarray, d: _Draws, strength: Callable[[np.ndarray], float],
             target: float) -> float:  # fmt: skip
        """The most noise at which the leak still reaches the target strength."""
        low, high = 0.0, 1.0
        while strength(build(signal, d, high)) >= target:
            high *= 2
            if high > MAX_NOISE:
                return high
        for _ in range(STEPS):
            middle = (low + high) / 2
            low, high = (middle, high) if strength(build(signal, d, middle)) >= target else (
                low, middle)  # fmt: skip
        return round(low, 6)

    return size


SIZED = {kind: _noise_size(build) for kind, build in
         (("copy", _copy), ("after", _after), ("mean", _group_mean))}  # fmt: skip


def _build(build: Callable[[np.ndarray, _Draws, float], np.ndarray]) -> Builder:
    return lambda signal, d, size, x, source, rng: build(signal, d, float(size))


def _id(signal: np.ndarray, d: _Draws, size: object, x: object, source: object,
        rng: object) -> np.ndarray:  # fmt: skip
    order = np.lexsort((d.ties, signal))  # by the signal, ties at random
    ids = np.empty(len(signal), dtype=np.int64)
    ids[order] = np.arange(len(signal))
    return 1000 + ids


def _missing(signal: np.ndarray, d: _Draws, size: object, x: pd.DataFrame, source: str,
             rng: np.random.Generator) -> pd.Series:  # fmt: skip
    carrier = x[str(rng.choice([c for c in x.columns if c != source]))]
    upper = pd.Series(signal).rank(pct=True).to_numpy() > 0.5
    missing = d.ties < np.where(upper, MISSING_HIGH, MISSING_LOW)
    return carrier.mask(missing)


_BUILD: dict[str, Builder] = {
    "copy": _build(_copy),
    "after": _build(_after),
    "id": _id,
    "mean": _build(_group_mean),
    "missing": _missing,
}
