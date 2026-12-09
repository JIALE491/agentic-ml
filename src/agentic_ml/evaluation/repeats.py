"""How often fresh runs commit the same configuration as earlier runs of the same dataset and
seed (docs/adr/0111). It shows how much v1's results depend on the model's replies: if the same
requests get the same replies, fresh runs of a version repeat its dev runs exactly.

Two configurations are the same if the runs committed the same feature set and finish's locked
estimate has the same fold scores. Those scores come from fitting the configuration on fixed
folds, so two runs that finished different configurations almost never share them. A
configuration's id isn't compared: ids count scoring order, which changes when the same
configuration is scored at another point in the run.

Everything is read from tracked files: each run's record and trace (docs/adr/0101).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation.run_files import trace


def configuration(train_dir: Path) -> str | None:
    """The run's committed feature set and its locked estimate's fold scores, or None if it
    never finished."""
    committed = None
    for entry in trace(train_dir):
        result = entry.get("result") or {}
        if "error" in result:
            continue
        if entry.get("tool") == "commit_features":
            committed = result.get("committed")
        if entry.get("tool") == "finish" and "estimate_folds" in result:
            return json.dumps({"features": committed, "folds": result["estimate_folds"]},
                              sort_keys=True)  # fmt: skip
    return None


def fresh_runs(folder: Path) -> list[tuple[RunRecord, Path]]:
    """The final runs in a check's runs folder, with each one's folder."""
    found = []
    for path in sorted(folder.glob("*/record.json")):
        record = RunRecord.load(path)
        if record.status in ("scored", "failed"):
            found.append((record, path.parent))
    return found


def compare(
    fresh: list[tuple[RunRecord, Path]], earlier: Mapping[tuple[int, int], Path]
) -> dict[str, Any]:
    """How many fresh runs committed the configuration their earlier run did, by dataset and
    seed."""
    same, differ, unmatched = [], [], []
    for record, folder in fresh:
        before = earlier.get((record.dataset_id, record.seed))
        if before is None:
            unmatched.append(record.run_id)
            continue
        mine = configuration(folder / "train")
        if mine is not None and mine == configuration(before / "train"):
            same.append(record.run_id)
        else:
            differ.append(record.run_id)
    return {"runs": len(same) + len(differ), "same_configuration": len(same),
            "different": differ, "no_earlier_run": unmatched}  # fmt: skip
