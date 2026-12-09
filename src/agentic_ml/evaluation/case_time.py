"""When a Phase 2 case is too slow (docs/adr/0040-too-slow.md, with the hours of
docs/adr/0050-schedule-around-the-clock.md), committed before any case is timed.

The pairs run in week 11, after v2 is frozen, with v1's and v2's cases interleaved (ADR 0007).
The laptop now runs around the clock, and the plan counts 112 of a week's hours. v2's benchmark
pass comes first: 60 runs, each taken to last as long as v1's gate runs did, until v2's auditor
is built. What is left must hold the charter's smallest pair count, at 4 cases a pair. If it
can't, a case is too slow, and Phase 2 stays audit-only.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

WEEK_HOURS = 112  # the plan's laptop hours a week: two thirds of 168 (docs/adr/0050)
BENCHMARK_RUNS = 60  # v2's pass: 20 datasets x 3 seeds
MIN_PAIRS = 50  # the charter's smallest count: 84% power for 50% against 80%
CASES_PER_PAIR = 4  # both halves, for v1 and for v2
PILOT_DATASETS = (151, 14, 31)  # the gate's: electricity, mfeat-fourier, credit-g (ADR 0026)


def pair_seconds(run_seconds: float) -> float:
    """The laptop seconds left for the pairs in week 11, after v2's benchmark pass."""
    return WEEK_HOURS * 3600 - BENCHMARK_RUNS * run_seconds


def limit_seconds(run_seconds: float) -> float:
    """The longest mean case time at which MIN_PAIRS pairs still fit."""
    return pair_seconds(run_seconds) / (MIN_PAIRS * CASES_PER_PAIR)


def estimate(case: Mapping[str, Any], runs: Sequence[tuple[float | None, float]]) -> dict:
    """The mean case time from the pilot's case and the gate runs, and the verdict.

    `runs` holds each gate run's seconds to its commit on the tools' clock (None if it never
    committed) and its training stage's seconds. A gate run counts as a case that ends at its
    commit, plus the case's own laptop time outside its container: planting the column, and
    loading and unloading the model. A run that never committed counts its whole training
    stage, as a case that never commits would. v2's runs are taken to last as long as the gate
    runs, plus that same time outside the container.
    """
    outside = case["laptop_seconds"] - case["wall_seconds"]
    times = [case["laptop_seconds"]] + [
        outside + (commit if commit is not None else whole) for commit, whole in runs
    ]
    mean = sum(times) / len(times)
    run = outside + statistics.mean(whole for _, whole in runs) if runs else case["laptop_seconds"]
    return {
        "rule": ["docs/adr/0040-too-slow.md", "docs/adr/0050-schedule-around-the-clock.md"],
        "case_seconds": [round(t, 1) for t in times],  # the case's own first
        "mean_case_seconds": round(mean, 1),
        "run_seconds": round(run, 1),  # what each of v2's 60 runs is taken to need
        "limit_seconds": round(limit_seconds(run), 1),
        "pairs_that_fit": max(0, int(pair_seconds(run) // (CASES_PER_PAIR * mean))),
        "too_slow": mean > limit_seconds(run),
    }
