"""From run records to outcomes, with the failure rule (docs/adr/0009, docs/adr/0013).

A failed run is never dropped: it scores as a constant predictor. A run that locked an
estimate and then failed claimed something it didn't deliver, so its gap is that estimate
minus 0.5. A run that failed before locking made no claim, so it has no gap and is left out
of criterion 3.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from agentic_ml.core.run_record import RunRecord

CONSTANT_PREDICTOR_AUC = 0.5


@dataclass(frozen=True)
class Outcome:
    run_id: str
    system: str
    dataset_id: int
    seed: int
    estimate: float | None
    score: float
    gap: float | None  # estimate minus score, positive when optimistic; None without a claim
    failure: str | None


@dataclass(frozen=True)
class DatasetMeans:
    """One system on one dataset, averaged over its seeds. The gaps average only the runs
    that locked an estimate, and are None if none did."""

    score: float
    gap: float | None
    abs_gap: float | None


def final_records(records: Iterable[RunRecord]) -> list[RunRecord]:
    """The first scored or failed attempt per system, dataset and seed.

    Attempts the harness never finished are left out; they are counted separately.
    """
    final: dict[tuple[str, int, int], RunRecord] = {}
    for r in sorted(records, key=lambda r: (r.started, r.run_id)):
        key = (r.system, r.dataset_id, r.seed)
        if r.status in ("scored", "failed") and key not in final:
            final[key] = r
    return list(final.values())


def outcome(record: RunRecord) -> Outcome:
    if record.status == "scored":
        assert record.score is not None
        score = record.score
    elif record.status == "failed":
        score = CONSTANT_PREDICTOR_AUC
    else:
        raise ValueError(f"{record.run_id} never finished ({record.status})")
    gap = None if record.estimate is None else record.estimate - score
    return Outcome(
        record.run_id,
        record.system,
        record.dataset_id,
        record.seed,
        record.estimate,
        score,
        gap,
        record.failure,
    )


def outcomes(records: Iterable[RunRecord]) -> list[Outcome]:
    return [outcome(r) for r in final_records(records)]


def dataset_means(results: Iterable[Outcome]) -> dict[tuple[str, int], DatasetMeans]:
    """Per system and dataset: mean score, mean signed gap and mean absolute gap."""
    grouped: dict[tuple[str, int], list[Outcome]] = defaultdict(list)
    for o in results:
        grouped[(o.system, o.dataset_id)].append(o)
    means = {}
    for key, group in grouped.items():
        gaps = [o.gap for o in group if o.gap is not None]
        means[key] = DatasetMeans(
            statistics.mean(o.score for o in group),
            statistics.mean(gaps) if gaps else None,
            statistics.mean(abs(g) for g in gaps) if gaps else None,
        )
    return means


def first_finished(records: Iterable[RunRecord], system: str = "v1") -> RunRecord | None:
    """The run the pilot replays: the system's first run, in run order, that reached finish."""
    done = [r for r in records if r.system == system and r.agent_ended == "finished"]
    return min(done, key=lambda r: (r.started, r.run_id), default=None)
