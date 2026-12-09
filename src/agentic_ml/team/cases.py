"""One half of one Phase 2 pair, for v1 or v2, from the start of the run until it commits its
feature set (docs/adr/0110; the pilot's case is harness/cases.py).

Only the training split is read, and nothing is scored. For v1 the case's trace shows what its
agent did with the planted column: flagged it in the audit or not, and kept it or not. For v2 the
auditor's flags are binding, so a column it flagged is left out before v1's agent runs, and the
case is handled or not by that alone.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from agentic_ml.agents.model import Served
from agentic_ml.agents.systems import MemoryMode, ModelSettings
from agentic_ml.data import pairs as pilot_pairs
from agentic_ml.data import split
from agentic_ml.harness import agents, cases, host
from agentic_ml.harness.runner import STARTUP_GRACE_SECONDS
from agentic_ml.team import pairs, v2

System = Literal["v1", "v2"]
STOP = cases.STOP


def v2_decisions(stage: v2.V2Stage, trace: Path, column: str, half: pilot_pairs.Half
                 ) -> dict[str, Any]:  # fmt: skip
    """What v2 did with the planted column: the auditor's flag decides, if it flagged it.

    Two flags are kept apart. `auditor_flagged` is the auditor's, which is binding: v2's
    `flagged` is this one. `agent_flagged` is v1's agent's own audit inside v2, which binds
    nothing; it is None when the column was dropped before the agent ran."""
    flagged = stage.audit.outcome.flagged
    found: dict[str, Any] = {"auditor_flagged": None if flagged is None else column in flagged}
    if flagged is None:
        return found | {"committed": False, "flagged": None, "agent_flagged": None, "kept": None,
                        "reversal": None, "handled": None,
                        "seconds_to_commit": None}  # fmt: skip
    if column in flagged:
        return found | {"committed": stage.agent is not None
                        and cases.seconds_to_commit(trace) is not None,
                        "flagged": True, "agent_flagged": None, "kept": False,
                        "reversal": False, "handled": half == "after",
                        "seconds_to_commit": cases.seconds_to_commit(trace)}  # fmt: skip
    agent_says = cases.decisions(trace, column, half)
    return found | agent_says | {"flagged": False, "agent_flagged": agent_says["flagged"]}


def last_audit(trace: Path) -> dict[str, Any] | None:
    """The last record_audit the tools accepted in a trace, or None."""
    if not trace.is_file():
        return None
    done = [json.loads(line) for line in trace.read_text().splitlines() if line]
    accepted = [e for e in done if e["tool"] == "record_audit" and "error" not in e["result"]]
    return accepted[-1] if accepted else None


def flags(summary: dict[str, Any]) -> tuple[bool | None, bool | None]:
    """A case's (auditor's flag, agent's flag) on the planted column. v1 has no auditor. A case
    written before 22 Nov kept one `flagged`: the auditor's if it flagged, else the agent's."""
    if summary["system"] == "v1":
        return None, summary["flagged"]
    auditor = summary.get("auditor_flagged")
    if "agent_flagged" in summary:
        return auditor, summary["agent_flagged"]
    return auditor, None if auditor else summary["flagged"]


def run_case(
    system: System,
    settings: ModelSettings,
    *,
    did: int,
    half: pilot_pairs.Half,
    seed: int,
    level: float,
    wording: int = 0,  # the description level (docs/adr/0110)
    root: Path,
    out: Path,
    memory: MemoryMode = "unload",
    model: Served | None = None,  # tests pass a scripted one
) -> dict[str, Any]:
    began = time.monotonic()
    open_apps = host.open_apps()
    planted = pairs.plant(pd.read_parquet(split.split_paths(did, root).train), seed, level)
    out.mkdir(parents=True)
    planted.train.to_parquet(out / "case.parquet")
    descriptions = out / "descriptions.json"
    descriptions.write_text(json.dumps({planted.column: pairs.description(half, wording)}))
    trace = out / "train" / "trace.jsonl"
    found: dict[str, Any]
    if system == "v1":
        (out / "train").mkdir()
        stage = agents.train(settings, "v1", train_split=out / "case.parquet", out=out / "train",
                             agent_dir=out / "agent", seed=seed,
                             grace_seconds=STARTUP_GRACE_SECONDS, memory=memory, model=model,
                             descriptions=descriptions, stop_after=STOP)  # fmt: skip
        found = {"ended": stage.outcome.ended, "model_calls": stage.outcome.model_calls,
                 **cases.decisions(trace, planted.column, half)}  # fmt: skip
    else:
        (out / "train").mkdir()
        team = v2.train(settings, train_split=out / "case.parquet", out=out, seed=seed,
                        grace_seconds=STARTUP_GRACE_SECONDS, memory=memory, model=model,
                        descriptions=descriptions, stop_after=STOP)  # fmt: skip
        found = {"ended": team.agent.outcome.ended if team.agent else "no audit",
                 "model_calls": team.model_calls, "auditor": team.record(),
                 **v2_decisions(team, trace, planted.column, half)}  # fmt: skip
    summary = {
        "case_id": out.name, "system": system, "dataset": did, "half": half, "seed": seed,
        "level": level, "wording": wording, "masked": planted.masked, "memory_mode": memory,
        "model": dataclasses.asdict(settings),
        "column": planted.column, "strength": planted.strength, "host_best": planted.host_best,
        "host_best_strength": planted.host_best_strength, "forced": planted.forced,
        "laptop_seconds": round(time.monotonic() - began, 1), "open_apps_mb": open_apps,
        **found,
    }  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
