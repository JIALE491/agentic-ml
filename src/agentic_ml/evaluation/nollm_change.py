"""Where a new no-LLM version's scores part from the old one's, in the dev report
(docs/adr/0096-v1v11-on-dev.md).

The no-LLM baseline runs the tools in a fixed order, so a new version changes its scores only
where its rule makes another choice. Here that is the columns it drops: for each run, the
columns the new version drops and the old one kept, each dataset's share of the gap between the
two means, and whether v1 kept those columns in the same run, all read from the runs' traces
(docs/adr/0101), since a column one system drops
and the other keeps can account for much of the lead between them.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation.run_files import model_drops


def change(
    records: Iterable[RunRecord], v1: str, runs: Path, before: str, after: str
) -> dict[str, Any]:
    scored = {(r.system, r.dataset_id, r.seed): r for r in records
              if r.status == "scored" and r.score is not None}  # fmt: skip
    pairs = sorted((d, s) for system, d, s in scored if system == after
                   and (before, d, s) in scored)  # fmt: skip
    if not pairs:
        return {}

    def score(system: str, d: int, s: int) -> float:
        value = scored[(system, d, s)].score
        assert value is not None
        return value

    n = len(pairs)
    by_dataset: dict[str, float] = {}
    for d, s in pairs:
        share = (score(before, d, s) - score(after, d, s)) / n
        by_dataset[str(d)] = by_dataset.get(str(d), 0.0) + share
    columns: list[dict[str, Any]] = []
    for d, s in pairs:
        new = [c for c in model_drops(scored[(after, d, s)], runs)
               if c not in model_drops(scored[(before, d, s)], runs)]  # fmt: skip
        if not new:
            continue
        row: dict[str, Any] = {"dataset": d, "seed": s, "dropped": new}
        if (v1, d, s) in scored:
            v1_drops = model_drops(scored[(v1, d, s)], runs)
            row["v1_kept"] = [c for c in new if c not in v1_drops]
        columns.append(row)
    gap = statistics.mean(score(before, d, s) - score(after, d, s) for d, s in pairs)
    entry: dict[str, Any] = {
        "before": before,
        "after": after,
        "runs": n,
        "gap": round(gap, 4),
        "gap_by_dataset": {d: round(g, 4) for d, g in by_dataset.items() if round(g, 4)},
        "columns": columns,
    }
    with_v1 = [(d, s) for d, s in pairs if (v1, d, s) in scored]
    if with_v1:
        lead = [score(v1, d, s) - score(after, d, s) for d, s in with_v1]
        where = {row["dataset"] for row in columns}
        from_drops = sum(x for (d, _), x in zip(with_v1, lead, strict=True) if d in where)
        entry["v1_lead"] = round(statistics.mean(lead), 4)
        entry["v1_lead_from_those_datasets"] = round(from_drops / len(with_v1), 4)
    return entry
