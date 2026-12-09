"""What a finished run's tracked files say about its model, for the reports (docs/adr/0101).

A fresh clone holds each run's record, call log and tool trace, and nothing else from `data/`
(docs/adr/0098). So the reports read the columns a run dropped from its trace: the feature set
its last accepted `commit_features` call committed, before `finish`. A missing or unreadable
file is an error, never an empty list: an empty list would say "nothing dropped".

Where `train/estimate.json` is present, as on the machine that ran the run, its drops must
agree with the trace's; a run whose record says `finish` fitted a configuration from an earlier
feature set has no drops the trace can give, and is refused too.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentic_ml.core.run_record import RunRecord
from agentic_ml.tools.toolbox import as_read


class RunFileError(RuntimeError):
    """A run's files can't say what a report needs from them."""


def calls(path: Path) -> list[dict[str, Any]]:
    """A trace file's tool calls, in order, each with its arguments as the tools read them
    (`toolbox.as_read`, docs/adr/0062): a call's arguments as sent may differ from those the
    tools read, and reading the sent ones once crashed a reader (631d961). Every reader of a
    trace reads it here. Only the replay compares a trace's raw lines."""
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        raise RunFileError(f"{path} can't be read: {error}") from None
    try:
        entries = [json.loads(line) for line in lines if line]
    except json.JSONDecodeError as error:
        raise RunFileError(f"{path} isn't JSON lines: {error}") from None
    return [{**e, "arguments": as_read(e)} if "arguments" in e else e for e in entries]


def done(path: Path) -> list[dict[str, Any]]:
    """A trace file's calls that succeeded; none if the run left no trace."""
    return [c for c in calls(path) if "error" not in c["result"]] if path.exists() else []


def trace(train_dir: Path) -> list[dict[str, Any]]:
    """The run's tool calls, in order."""
    return calls(train_dir / "trace.jsonl")


def _accepted(entry: dict[str, Any], tool: str, key: str) -> dict[str, Any] | None:
    result = entry.get("result")
    accepted = isinstance(result, dict) and "error" not in result and key in result
    return result if entry.get("tool") == tool and accepted else None


def committed_drops(train_dir: Path) -> list[str]:
    """The columns the run's last accepted `commit_features` call dropped, before `finish`."""
    committed: list[str] | None = None
    for entry in trace(train_dir):
        if _accepted(entry, "finish", "estimate") is not None:
            break
        result = _accepted(entry, "commit_features", "committed")
        if result is not None:
            committed = [str(c) for c in result["committed"]["drop"]]
    if committed is None:
        raise RunFileError(f"{train_dir / 'trace.jsonl'} has no accepted commit_features call "
                           "before finish")  # fmt: skip
    return committed


def model_drops(record: RunRecord, runs: Path) -> list[str]:
    """The columns the run's finished model left out, from its trace (see the module's note)."""
    if record.finish is not None and record.finish.get("committed_features") is False:
        raise RunFileError(f"{record.run_id}'s finish fitted a configuration from an earlier "
                           "feature set, so its trace can't give the model's drops")  # fmt: skip
    train = runs / record.run_id / "train"
    drops = committed_drops(train)
    estimate = train / "estimate.json"
    if estimate.exists():
        kept = json.loads(estimate.read_text()).get("features", {}).get("drop")
        if kept is None or sorted(kept) != sorted(drops):
            raise RunFileError(f"{record.run_id}: its estimate drops {kept}, its trace's "
                               f"commit_features {drops}")  # fmt: skip
    return drops


def last_flagged(train_dir: Path) -> list[str]:
    """The columns the run's last accepted `record_audit` call flagged; none if it never
    recorded an audit."""
    flagged: list[str] = []
    for entry in trace(train_dir):
        result = _accepted(entry, "record_audit", "flagged")
        if result is not None and isinstance(result["flagged"], list):
            flagged = [str(c) for c in result["flagged"]]
    return flagged
