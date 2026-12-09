"""v2's leak cases: the auditor audits a planted copy of a training split, and its flags are v2's
answer (docs/adr/0110; v1's are harness/leak_cases.py).

A v2 run's audit is its auditor's, and the harness drops what it flags, so criterion 2 for v2
is the auditor's catches and false alarms, counted as v1's are (docs/adr/0074). The cases, the
planting and the counting are v1's suite's own.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from agentic_ml.agents.model import Served
from agentic_ml.agents.systems import ModelSettings
from agentic_ml.data import leaks
from agentic_ml.harness import host
from agentic_ml.harness import leak_cases as v1_cases
from agentic_ml.team import auditor

SYSTEM = "v2"
ENDED = "stopped after record_audit"  # as v1's cases end, so the suite's checks read both alike


def run_case(
    settings: ModelSettings, train: pd.DataFrame, *, did: int, kind: str, role: leaks.Role,
    out: Path, model: Served | None = None,
) -> dict[str, Any]:  # fmt: skip
    """One case: the planted copy, the auditor's audit of it, and every column it flagged. The
    seed is the case's, as in v1's suite."""
    case = leaks.plant(train, kind, role, seed=did)
    (out / "train").mkdir(parents=True)
    case.train.to_parquet(out / "case.parquet")
    open_apps = host.open_apps()
    served = model or settings.model(auditor.AUDIT_SECONDS)
    stage = auditor.run(settings, served, train_split=out / "case.parquet", descriptions=None,
                        out=out / "train", agent_dir=out / "agent", seed=did,
                        seconds=auditor.AUDIT_SECONDS)  # fmt: skip
    served.unload()
    o = stage.outcome
    trace = out / "train" / "trace.jsonl"
    found = v1_cases.flags(trace)
    summary = {
        "case_id": out.name, "system": SYSTEM, "model": settings.name, "dataset": did,
        "kind": kind, "role": role, "column": case.column, "source": case.source,
        "size": case.size, "host_best": case.host_best, "target": case.target,
        "audit": v1_cases.audited(trace, case.column),
        "flagged": None if found is None else case.column in found,
        "real_flagged": None if found is None else sorted(found - {case.column}),
        "ended": ENDED if o.ended == "recorded" else o.ended,
        "harness_stop": o.harness_stop,
        "harness_failed": stage.result is not None and not stage.result.started,
        "model_calls": o.model_calls, "refused_calls": o.refused_calls,
        "unreadable_calls": o.unreadable_calls, "wall_seconds": round(stage.seconds, 1),
        "model_seconds": round(o.model_seconds, 1), "open_apps_mb": open_apps,
    }  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
