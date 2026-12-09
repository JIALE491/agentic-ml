"""The results table (docs/adr/0108): every final run of one role, by system, dataset and seed,
with each system's means. The criteria and the write-up read the same final runs. It is rebuilt
from the run records alone, so a clone regenerates it byte for byte, and it carries no time.

A failed run scores as a constant predictor, 0.5, as everywhere (docs/adr/0009).
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence
from typing import Any

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation.outcomes import final_records, outcome

DECIMALS = 6


def table(records: Iterable[RunRecord], role: str, datasets: Sequence[int]) -> dict[str, Any]:
    """The table of one role's final runs on these datasets."""
    wanted = set(datasets)
    final = sorted(
        (r for r in final_records(records) if r.role == role and r.dataset_id in wanted),
        key=lambda r: (r.system, r.dataset_id, r.seed),
    )
    runs: list[dict[str, Any]] = []
    for r in final:
        o = outcome(r)
        runs.append({
            "run_id": r.run_id, "system": r.system, "dataset": r.dataset_id, "seed": r.seed,
            "status": r.status, "score": round(o.score, DECIMALS),
            "estimate": None if r.estimate is None else round(r.estimate, DECIMALS),
            "failure": r.failure,
        })  # fmt: skip
    systems: dict[str, Any] = {}
    for name in sorted({row["system"] for row in runs}):
        mine = [row for row in runs if row["system"] == name]
        by_dataset = {
            str(did): round(statistics.mean(row["score"] for row in there), DECIMALS)
            for did in sorted(wanted)
            if (there := [row for row in mine if row["dataset"] == did])
        }
        complete = [did for did in sorted(wanted)
                    if sum(row["dataset"] == did for row in mine) == 3]  # fmt: skip
        systems[name] = {
            "runs": len(mine),
            "failed": sum(row["status"] == "failed" for row in mine),
            "datasets": len(by_dataset),
            "complete_datasets": len(complete),
            "mean_score": round(statistics.mean(by_dataset.values()), DECIMALS),
            "by_dataset": by_dataset,
        }
    return {"rule": "docs/adr/0108", "role": role, "datasets": sorted(wanted),
            "systems": systems, "runs": runs}  # fmt: skip
