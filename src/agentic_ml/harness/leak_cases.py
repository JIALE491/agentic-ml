"""Dev leak cases (docs/adr/0069-the-dev-leak-suite.md): a system audits a planted copy of a dev
training split, and its audit decisions are its answer. A case runs only the audit step: it ends
once record_audit succeeds, before any model is trained. The suite's systems are v1, under its
version, and the no-LLM baseline's fixed rule (docs/adr/0073). The rule audits the same cases
through the same sandbox and tools, so it sees the same numbers.

Every flag counts. A flag on the planted leak catches it, and a flag on any other column, the
decoy or one of the host's real columns, is a false alarm (docs/adr/0074).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from agentic_ml.agents.model import Message, Reply, ScriptedModel, ToolCall
from agentic_ml.agents.systems import MemoryMode, ModelSettings
from agentic_ml.baselines import nollm
from agentic_ml.data import leaks
from agentic_ml.evaluation import run_files
from agentic_ml.harness import agents, host
from agentic_ml.harness.runner import STARTUP_GRACE_SECONDS

STOP = "record_audit"
NOLLM = "nollm"  # the no-LLM baseline's fixed audit rule, run as one of the suite's systems
# criterion 2: the share of leaks caught, at least; false alarms, at most, per decoy
CATCH, FALSE_ALARMS = 0.80, 0.10


class FixedAudit(ScriptedModel):
    """The no-LLM baseline's audit as a scripted model: describe_task, profile and audit, then
    record_audit with the fixed rule's flags (docs/adr/0022-no-llm-baseline.md)."""

    name = NOLLM
    STEPS = ("describe_task", "profile", "audit")

    def __init__(self) -> None:
        super().__init__(self._next)

    @classmethod
    def _next(cls, messages: Sequence[Message]) -> Reply:
        results = [m for m in messages if m["role"] == "tool"]
        if len(results) < len(cls.STEPS):
            return Reply("", [ToolCall(cls.STEPS[len(results)], {}, f"c{len(results)}")])
        flags = nollm.flags(json.loads(results[len(cls.STEPS) - 1]["content"])["columns"])
        record = {"flagged": [{"column": c, "reason": r} for c, r in flags.items()]}
        return Reply("", [ToolCall(STOP, record, "c-record")])


def run_case(
    system: str,
    settings: ModelSettings | None,
    train: pd.DataFrame,
    *,
    did: int,
    kind: str,
    role: leaks.Role,
    out: Path,
    memory: MemoryMode,
) -> dict[str, Any]:
    """One case: the planted copy, the system's audit of it, and every column it flagged. The
    system is v1's version, with its model's settings, or NOLLM, with none. The run's seed is
    the case's, so its audit shows the numbers the leak was sized by."""
    case = leaks.plant(train, kind, role, seed=did)
    (out / "train").mkdir(parents=True)
    case.train.to_parquet(out / "case.parquet")
    open_apps = host.open_apps()
    stage = agents.train(
        settings or ModelSettings(NOLLM),
        "v1",
        train_split=out / "case.parquet",
        out=out / "train",
        agent_dir=out / "agent",
        seed=did,
        grace_seconds=STARTUP_GRACE_SECONDS,
        memory=memory,
        model=FixedAudit() if settings is None else None,
        stop_after=STOP,
    )
    o = stage.outcome
    trace = out / "train" / "trace.jsonl"
    found = flags(trace)
    summary = {
        "case_id": out.name,
        "system": system,
        "model": None if settings is None else settings.name,
        "dataset": did,
        "kind": kind,
        "role": role,
        "column": case.column,
        "source": case.source,
        "size": case.size,
        "host_best": case.host_best,
        "target": case.target,
        "audit": audited(trace, case.column),  # its numbers, as the system saw them
        "flagged": None if found is None else case.column in found,  # the planted column
        "real_flagged": None if found is None else sorted(found - {case.column}),
        "ended": o.ended,
        "harness_stop": stage.harness_stop,
        "harness_failed": not stage.result.started,
        "model_calls": o.model_calls,
        "refused_calls": o.refused_calls,
        "unreadable_calls": o.unreadable_calls,
        "wall_seconds": round(stage.result.seconds, 1),
        "model_seconds": round(o.model_seconds, 1),
        **stage.served_by,
        "memory_mode": memory,
        "open_apps_mb": open_apps,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def flags(trace: Path) -> set[str] | None:
    """The columns the system's audit decisions flagged, as the tools recorded them. None if it
    never recorded them. The tools refuse a flag on a column the data doesn't have, and set
    aside one without the audit's evidence (docs/adr/0080)."""
    records = [c for c in run_files.done(trace) if c["tool"] == STOP]
    if not records:
        return None
    return set(records[-1]["result"]["flagged"])


def audited(trace: Path, column: str) -> dict[str, Any] | None:
    """The column's audit numbers, from the system's first audit."""
    audits = [c for c in run_files.done(trace) if c["tool"] == "audit"]
    if not audits:
        return None
    entry = next((a for a in audits[0]["result"]["columns"] if a["column"] == column), None)
    return None if entry is None else {k: entry[k] for k in ("auc_alone", "auc_missing")}


def score(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Criterion 2's thresholds on one system's cases (docs/adr/0074): at least 80% of the leaks
    caught, and false alarms no more than 10% of the number of decoys. A false alarm is a flag on
    any column that isn't a planted leak: the decoy, or one of the host's real columns, in a leak
    case or a decoy case. A case with no audit recorded counts against the system either way: as
    a missed leak, or as a flagged decoy."""
    leaked = [c for c in cases if c["role"] == "leak"]
    decoys = [c for c in cases if c["role"] == "decoy"]

    def caught(of: Sequence[Mapping[str, Any]]) -> int:
        return sum(c["flagged"] is True for c in of if c["role"] == "leak")

    def decoys_flagged(of: Sequence[Mapping[str, Any]]) -> int:
        return sum(c["flagged"] is not False for c in of if c["role"] == "decoy")

    def real_flagged(of: Sequence[Mapping[str, Any]]) -> int:
        return sum(len(c["real_flagged"] or []) for c in of)

    alarms = decoys_flagged(cases) + real_flagged(cases)
    catch_rate = caught(cases) / len(leaked) if leaked else 0.0
    alarm_rate = alarms / len(decoys) if decoys else 1.0
    by_kind = {}
    for kind in leaks.KINDS:
        mine = [c for c in cases if c["kind"] == kind]
        by_kind[kind] = {"caught": caught(mine), "decoys_flagged": decoys_flagged(mine),
                         "real_flagged": real_flagged(mine)}  # fmt: skip
    return {
        "leaks": len(leaked),
        "caught": caught(cases),
        "catch_rate": round(catch_rate, 4),
        "decoys": len(decoys),
        "decoys_flagged": decoys_flagged(cases),
        "real_flagged": real_flagged(cases),  # flags on the hosts' own columns
        "false_alarms": alarms,
        "false_alarm_rate": round(alarm_rate, 4),  # false alarms per decoy
        "unfinished": sum(c["flagged"] is None for c in cases),
        "meets": catch_rate >= CATCH and alarm_rate <= FALSE_ALARMS,
        "by_kind": by_kind,
    }
