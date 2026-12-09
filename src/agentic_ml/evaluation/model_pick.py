"""The rule that picks the agents' model, committed before any measurement it uses
(docs/adr/0032-picking-the-model.md, docs/adr/0033-picking-by-test-score.md,
docs/adr/0050-schedule-around-the-clock.md for its time limit, and
docs/adr/0057-reinstating-the-9b-model.md for the order of the checks).

Memory is no longer a limit (docs/adr/0051-what-the-work-budget-retires.md), so every candidate
runs the agent checks, at the agents' window, on three dev datasets that the pilot doesn't use,
each scored on its test split through the vault. A candidate whose checks take longer than the
limit on average is too slow: the plan's laptop hours couldn't hold its runs. The ranking below
picks the strongest of the rest.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

CANDIDATES = (
    "lfm3:1.7b",
    "bonsai-2:2b",
    "bonsai-2:4b",
    "bonsai-2:9b",
    "qwen3.5:2b-q4_K_M",
    "qwen3.5:4b",
)
# Checked after every check of the others, so they are done if memory runs out again: one of
# its loads left the laptop critically low on memory (docs/adr/0057)
LAST = ("bonsai-2:9b",)
# cmc, phoneme and qsar-biodeg: dev sets outside the ceiling and the pilot
CHECK_DATASETS = (23, 1489, 1494)
CHECK_SEED = 0
# The rules a check ran under. Only checks under these count; earlier ones stay as records
# (docs/adr/0056, docs/adr/0062-the-tools-read-reasonable-calls.md).
CHECK_RULES = 3
# A verdict that carries over from earlier rules: bonsai-2:9b's check on cmc used its whole
# allowance, and the tools reading more calls doesn't make the model reply faster (ADR 0062).
CARRIED_OVER = {"bonsai-2:9b": 2}  # the model, and the rules its checks ran under
UNFINISHED = 0.5  # an unfinished or unscored check counts as a constant predictor (ADR 0009)
MIN_FINISHED = 2  # below this, the user hears before any pilot run
# The longest mean wall time of a candidate's checks. The plan's batches hold agent runs of up to
# about 40 minutes; the check datasets are small, and the benchmark's largest add about 5
# minutes of training (docs/adr/0050).
TIME_LIMIT_SECONDS = 35 * 60
ALLOWANCE_SECONDS = len(CHECK_DATASETS) * TIME_LIMIT_SECONDS  # past this in all, a model is out


@dataclass(frozen=True)
class Check:
    model: str
    dataset: int
    finished: bool
    test_roc_auc: float | None  # the vault's score on the dev test split; None if unscored
    refused_calls: int
    wall_seconds: float

    @staticmethod
    def from_summary(summary: Mapping[str, Any]) -> Check:
        return Check(
            summary["model"]["name"],
            summary["dataset"],
            summary["ended"] == "finished",
            summary["test_roc_auc"],
            summary["refused_calls"],
            summary["wall_seconds"],
        )


def check_order() -> list[tuple[str, int]]:
    """Every check, (model, dataset), in the order they run: the models rotate per dataset
    (docs/adr/0032), and those in LAST follow, on every dataset (docs/adr/0057)."""
    first = [m for m in CANDIDATES if m not in LAST]
    order = []
    for i, did in enumerate(CHECK_DATASETS):
        shift = i % len(first)
        order += [(m, did) for m in [*first[shift:], *first[:shift]]]
    return order + [(m, did) for m in LAST for did in CHECK_DATASETS]


def allowance_left(checks: Sequence[Check], model: str) -> float:
    """The check time a model has left before its checks' mean must pass the limit."""
    return ALLOWANCE_SECONDS - sum(c.wall_seconds for c in checks if c.model == model)


def too_slow(checks: Sequence[Check], model: str) -> bool:
    mine = [c.wall_seconds for c in checks if c.model == model]
    return allowance_left(checks, model) <= 0 or (
        len(mine) == len(CHECK_DATASETS) and statistics.mean(mine) > TIME_LIMIT_SECONDS
    )


def rank(checks: Sequence[Check], sizes: Mapping[str, int]) -> list[dict[str, Any]]:
    """Best first, among the models fast enough: most checks finished, then the highest mean dev
    test ROC AUC with an unfinished or unscored check at 0.5, then the fewest refused calls,
    then the smaller model. The locked estimates don't rank: that would reward the most
    optimistic model."""
    rows = []
    for model in sorted({c.model for c in checks}):
        if too_slow(checks, model):
            continue
        mine = [c for c in checks if c.model == model]
        missing = sorted(set(CHECK_DATASETS) - {c.dataset for c in mine})
        if missing:
            raise ValueError(f"{model} has no check on {missing}")
        scores = [c.test_roc_auc if c.finished and c.test_roc_auc is not None else UNFINISHED
                  for c in mine]  # fmt: skip
        rows.append({
            "model": model,
            "finished": sum(c.finished for c in mine),
            "mean_test_roc_auc": round(sum(scores) / len(scores), 6),
            "refused_calls": sum(c.refused_calls for c in mine),
            "size_bytes": sizes[model],
            "mean_check_seconds": round(statistics.mean(c.wall_seconds for c in mine), 1),
        })  # fmt: skip
    return sorted(rows, key=lambda r: (
        -r["finished"], -r["mean_test_roc_auc"], r["refused_calls"], r["size_bytes"]
    ))  # fmt: skip
