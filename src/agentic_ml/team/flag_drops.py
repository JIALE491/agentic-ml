"""Does v1 ever drop a column it flags? (docs/adr/0110)

For every column v1 flags in any dev or Phase 2 run, whether the run's committed feature set left
it out. The flags are the run's last accepted record_audit's, the tools' forced flags included;
the drops are its last commit_features' before finish, from the tracked trace (docs/adr/0101).

If v1 never drops a column it flags, the write-up says v1 doesn't act on its flags, not that it
keeps leaks once it has seen them raise its score.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentic_ml.data import registry
from agentic_ml.evaluation.outcomes import final_records
from agentic_ml.evaluation.run_files import RunFileError, committed_drops, last_flagged
from agentic_ml.harness.runner import Harness
from agentic_ml.paths import FLAG_DROPS, V2_TRIALS, data_root, shown


def runs(kind: str, folders: Sequence[Path]) -> list[dict[str, Any]]:
    """Each run's flags and what it did with them. A run that never committed has no drops to
    show, and is listed as such."""
    found = []
    for folder in folders:
        train = folder / "train"
        record = folder / "record.json"
        system = json.loads(record.read_text())["system"] if record.is_file() else f"v1, {kind}"
        flagged = last_flagged(train)
        try:
            dropped = committed_drops(train)
        except RunFileError:
            found.append({"run": folder.name, "kind": kind, "system": system,
                          "flagged": flagged, "committed": False})  # fmt: skip
            continue
        found.append({"run": folder.name, "kind": kind, "system": system, "flagged": flagged,
                      "committed": True,
                      "dropped": sorted(set(flagged) & set(dropped)),
                      "kept": sorted(set(flagged) - set(dropped))})  # fmt: skip
    return found


def summary(found: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The counts over all runs, and by system: each v1 version decided its flags its own way."""

    def counts(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        committed = [r for r in rows if r["committed"]]
        flags = sum(len(r["flagged"]) for r in committed)
        dropped = sum(len(r["dropped"]) for r in committed)
        return {"runs": len(rows), "committed": len(committed),
                "runs_with_a_flag": sum(bool(r["flagged"]) for r in committed),
                "flags": flags, "dropped": dropped, "kept": flags - dropped,
                "ever_drops": dropped > 0}  # fmt: skip

    systems = sorted({r["system"] for r in found})
    return {
        **counts(found),
        "by_system": {s: counts([r for r in found if r["system"] == s]) for s in systems},
    }


def write() -> int:
    """Whether v1 ever drops a column it flags, over every dev and Phase 2 run of v1 on record:
    its dev runs of every version, the gate checks' and ablation checks' runs, the pilot's
    Phase 2 cases and v1's dev trials of the pairs. Writes registry/v1-flag-drops.json from
    tracked traces alone."""
    root = data_root()
    dev = {d["did"] for d in registry.load_datasets("dev")}
    found = runs(
        "dev",
        [
            root / "runs" / r.run_id
            for r in final_records(Harness(root).records())
            if r.system.startswith("v1") and r.dataset_id in dev
        ],
    )
    found += runs(
        "gate check",
        sorted(p.parent for p in (root / "freeze-checks").glob("*/runs/*/record.json")),
    )
    found += runs(
        "ablation check",
        sorted(p.parent for p in (root / "ablation-checks").glob("*/runs/*/record.json")),
    )
    found += runs(
        "phase 2 pilot case",
        sorted(p.parent.parent for p in (root / "cases").glob("*/train/trace.jsonl")),
    )
    found += runs(
        "pair trial",
        sorted(p.parent.parent for p in (root / V2_TRIALS).glob("v1-*/train/trace.jsonl")),
    )
    total = summary(found)
    FLAG_DROPS.write_text(json.dumps({"summary": total, "runs": found}, indent=2) + "\n")
    for name, s in [("all", total), *total["by_system"].items()]:
        print(f"{name}: {s['runs']} runs, {s['committed']} committed; {s['flags']} flags, "
              f"{s['dropped']} dropped, {s['kept']} kept")  # fmt: skip
    print(f"written: {shown(FLAG_DROPS)}")
    return 0
