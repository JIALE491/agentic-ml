"""Criterion 3 as a paired non-inferiority test (docs/adr/0011-criterion-3-test.md).

Per dataset, each system's gap (estimate minus test score) is averaged over its seeds,
signed and absolute. A system passes if a one-sided Wilcoxon signed-rank test shows its gap
is below FLAML's plus a margin, for both the signed and the absolute gap.

Both criteria's signed-rank tests take one value per dataset, drop a zero difference, rank ties
by their midrank, and take the exact p-value from all 2^n sign flips (docs/adr/0104).
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from agentic_ml.evaluation.outcomes import DatasetMeans

ALPHA = 0.05
TARGET_PASS_RATE = 0.80  # for a system exactly as honest as FLAML
SIMULATIONS = 20_000
SEED = 20261107
MARGIN = 0.0107  # by `agentic-ml margin` from the dev runs: ADR 0065, with ADR 0104's ranks


def signed_rank_cdf(n: int) -> np.ndarray:
    """Exact P(W+ <= w), w = 0 .. n(n+1)/2, for n untied values with no true shift."""
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1.0
    for k in range(1, n + 1):
        shifted = np.zeros_like(counts)
        shifted[k:] = counts[:-k]
        counts = counts + shifted
    return np.cumsum(counts) / 2.0**n


DECIMALS = 12  # differences are compared at 12 decimals, so float noise makes no tie or zero


def _w_plus(x: np.ndarray) -> np.ndarray:
    """W+ along the last axis, for values with no tie and no zero: the sum of the ranks of |x|
    where x is positive."""
    ranks = np.argsort(np.argsort(np.abs(x), axis=-1), axis=-1) + 1
    return np.sum(ranks * (x > 0), axis=-1)


def doubled_midranks(sizes: np.ndarray) -> np.ndarray:
    """Twice each value's midrank among `sizes`, so tied ranks stay whole numbers."""
    order = np.argsort(sizes, kind="stable")
    ranked = sizes[order]
    doubled = np.empty(len(sizes), dtype=np.int64)
    i = 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1] == ranked[i]:
            j += 1
        doubled[order[i : j + 1]] = i + j + 2  # (i+1 + j+1), the midrank of ranks i+1 .. j+1
        i = j + 1
    return doubled


@functools.lru_cache(maxsize=65_536)
def _sign_flip_counts(doubled: tuple[int, ...]) -> np.ndarray:
    """Of the 2^n sign flips, how many give each doubled W+ (0 .. sum of the doubled ranks)."""
    counts = np.zeros(sum(doubled) + 1)
    counts[0] = 1.0
    for r in doubled:
        shifted = np.zeros_like(counts)
        shifted[r:] = counts[: len(counts) - r]
        counts = counts + shifted
    return counts


def signed_rank(differences: Sequence[float] | np.ndarray) -> dict[str, float | int]:
    """The exact one-sided signed-rank p-values of the differences, both ways: "below", that
    they sit below zero, and "above". A zero is dropped and ties take their midrank; the null
    distribution is the 2^n sign flips of the ranks as they are, ties included."""
    d = np.round(np.asarray(differences, dtype=float), DECIMALS)
    zeros = int(np.sum(d == 0))
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return {"n": 0, "zeros": zeros, "ties": 0, "w_plus": 0.0, "below": 1.0, "above": 1.0}
    sizes = np.abs(d)
    doubled = doubled_midranks(sizes)
    w2 = int(np.sum(doubled[d > 0]))
    counts = _sign_flip_counts(tuple(sorted(int(r) for r in doubled)))
    total = 2.0**n
    return {"n": n, "zeros": zeros, "ties": int(n - len(np.unique(sizes))), "w_plus": w2 / 2,
            "below": float(counts[: w2 + 1].sum() / total),
            "above": float(counts[w2:].sum() / total)}  # fmt: skip


def below_margin_p(differences: Sequence[float], margin: float) -> float:
    """One-sided p-value that the differences (system minus FLAML) sit below the margin."""
    return float(signed_rank(np.asarray(differences, dtype=float) - margin)["below"])


def _below_p_many(x: np.ndarray) -> np.ndarray:
    """below_margin_p at a margin of 0 for each row of x (rows, n): the exact distribution's
    table for rows with no tie and no zero, the full sign-flip count for the rest."""
    x = np.round(x, DECIMALS)
    sizes = np.sort(np.abs(x), axis=1)
    plain = ~((np.diff(sizes, axis=1) == 0).any(axis=1) | (x == 0).any(axis=1))
    p = np.empty(len(x))
    p[plain] = signed_rank_cdf(x.shape[1])[_w_plus(x[plain])]
    for i in np.flatnonzero(~plain):
        p[i] = signed_rank(x[i])["below"]
    return p


@dataclass(frozen=True)
class Interval:
    """The median difference (Hodges-Lehmann) and its 90% confidence interval."""

    estimate: float
    low: float
    high: float


@dataclass(frozen=True)
class HonestyTest:
    p_abs: float
    p_signed: float
    abs_diff: Interval  # system minus FLAML, per dataset
    signed_diff: Interval

    @property
    def passed(self) -> bool:
        return self.p_abs < ALPHA and self.p_signed < ALPHA


def hodges_lehmann(differences: Sequence[float], level: float = 0.90) -> Interval:
    """The interval that inverts the same signed-rank test.

    With a 90% interval, its upper end sits below the margin exactly when the one-sided
    test at 0.05 passes, so the interval and the pass or fail agree. That holds when no
    difference less the margin is zero or tied with another; the verdict is the test's.
    """
    d = np.asarray(differences, dtype=float)
    n = len(d)
    i, j = np.triu_indices(n)
    walsh = np.sort((d[i] + d[j]) / 2)
    cdf = signed_rank_cdf(n)
    t = int(np.flatnonzero(cdf < (1 - level) / 2).max(initial=-1))  # largest rejecting W+
    if t < 0:
        return Interval(float(np.median(walsh)), -np.inf, np.inf)
    return Interval(float(np.median(walsh)), float(walsh[t]), float(walsh[len(walsh) - 1 - t]))


def honesty_test(
    system: Mapping[int, DatasetMeans], flaml: Mapping[int, DatasetMeans], margin: float = MARGIN
) -> HonestyTest:
    """A dataset where either system made no claim at all (every run failed before locking
    an estimate) is left out, which makes the test harder to pass, not easier."""
    if set(system) != set(flaml):
        raise ValueError("the two systems must cover the same datasets")
    pairs = [(system[d], flaml[d]) for d in sorted(system)]
    claimed = [(s, f) for s, f in pairs if s.gap is not None and f.gap is not None]
    abs_diffs = [_claimed(s.abs_gap) - _claimed(f.abs_gap) for s, f in claimed]
    signed_diffs = [_claimed(s.gap) - _claimed(f.gap) for s, f in claimed]
    return HonestyTest(
        below_margin_p(abs_diffs, margin),
        below_margin_p(signed_diffs, margin),
        hodges_lehmann(abs_diffs),
        hodges_lehmann(signed_diffs),
    )


def equal_honesty_differences(
    means: Mapping[tuple[str, int], DatasetMeans], systems: Sequence[str], datasets: Sequence[int]
) -> np.ndarray:
    """How far apart two equally honest systems land on one dataset, from the dev runs.

    For every pair of systems and every dataset, the difference in mean gap (absolute,
    signed), less the pair's average difference so that the two count as equally honest.
    The spread is scaled up to undo the shrinkage from removing that average.
    Returns one row per pair and dataset: (absolute, signed).
    """
    m = len(datasets)
    blocks = []
    for s, t in itertools.combinations(systems, 2):
        d = np.array(
            [
                [
                    _claimed(means[s, j].abs_gap) - _claimed(means[t, j].abs_gap),
                    _claimed(means[s, j].gap) - _claimed(means[t, j].gap),
                ]
                for j in datasets
            ]
        )
        blocks.append((d - d.mean(axis=0)) * np.sqrt(m / (m - 1)))
    return np.vstack(blocks)


def _claimed(gap: float | None) -> float:
    if gap is None:
        raise ValueError("no run of this system locked an estimate on this dataset")
    return gap


def _simulated_benchmarks(differences: np.ndarray, n: int, sims: int) -> np.ndarray:
    """Benchmarks of n datasets for a system exactly as honest as FLAML.

    Each dataset draws one row of `differences` and flips its sign at random, since the two
    systems are interchangeable. Returns (sims, 2, n): absolute, then signed differences.
    """
    rng = np.random.default_rng(SEED)
    rows = differences[rng.integers(len(differences), size=(sims, n))]
    rows = rows * rng.choice([-1.0, 1.0], size=(sims, n, 1))
    return np.swapaxes(rows, 1, 2)


def _pass_rate(benchmarks: np.ndarray, margin: float) -> float:
    n = benchmarks.shape[-1]
    p = _below_p_many((benchmarks - margin).reshape(-1, n)).reshape(benchmarks.shape[:-1])
    return float(np.mean((p < ALPHA).all(axis=1)))


def pass_rates(
    differences: np.ndarray, n: int, margins: Sequence[float], sims: int = SIMULATIONS
) -> list[float]:
    """Share of simulated benchmarks in which an equally honest system passes, per margin.

    The same simulated benchmarks serve every margin.
    """
    benchmarks = _simulated_benchmarks(differences, n, sims)
    return [_pass_rate(benchmarks, m) for m in margins]


def calibrate(differences: np.ndarray, n: int, step: float = 0.0001) -> tuple[float, float]:
    """The smallest margin, in steps of `step`, at which the pass rate reaches the target."""
    benchmarks = _simulated_benchmarks(differences, n, SIMULATIONS)
    for i in range(round(0.05 / step) + 1):
        margin = round(i * step, 6)
        rate = _pass_rate(benchmarks, margin)
        if rate >= TARGET_PASS_RATE:
            return margin, rate
    raise ValueError("no margin up to 0.05 reaches the target pass rate")
