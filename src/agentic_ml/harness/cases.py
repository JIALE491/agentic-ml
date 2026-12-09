"""A pair-test case, for the pilot's timing: v1 on a planted
copy of a dev training split, from the start of its run until it commits its feature set.

Only the training split is read, and nothing is scored. The case's trace shows what v1 did
with the planted column: flagged it in the audit or not, and kept it or not. Its laptop time
decided whether the pair test could afford full cases.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from agentic_ml.agents.model import Served
from agentic_ml.agents.systems import MemoryMode, ModelSettings
from agentic_ml.data import pairs, split
from agentic_ml.evaluation import run_files
from agentic_ml.harness import agents, host
from agentic_ml.harness.runner import STARTUP_GRACE_SECONDS

STOP = "commit_features"


def run_case(
    settings: ModelSettings,
    role: str,
    *,
    did: int,
    half: pairs.Half,
    seed: int,
    root: Path,
    out: Path,
    memory: MemoryMode = "unload",
    model: Served | None = None,  # tests pass a scripted one
) -> dict[str, Any]:
    began = time.monotonic()
    load = host.load()  # the load every case shares
    planted = pairs.plant(pd.read_parquet(split.split_paths(did, root).train), seed)
    (out / "train").mkdir(parents=True)
    planted.train.to_parquet(out / "case.parquet")
    (out / "descriptions.json").write_text(json.dumps({planted.column: pairs.DESCRIPTIONS[half]}))
    stage = agents.train(
        settings,
        role,
        train_split=out / "case.parquet",
        out=out / "train",
        agent_dir=out / "agent",
        seed=seed,
        grace_seconds=STARTUP_GRACE_SECONDS,
        memory=memory,
        model=model,
        descriptions=out / "descriptions.json",
        stop_after=STOP,
    )
    laptop_seconds = time.monotonic() - began  # the model is unloaded by now
    o = stage.outcome
    summary = {
        "case_id": out.name,
        "dataset": did,
        "half": half,
        "seed": seed,
        "memory_mode": memory,
        "model": dataclasses.asdict(settings),
        "column": planted.column,
        "strength": planted.strength,
        "host_best": planted.host_best,
        "host_best_strength": planted.host_best_strength,
        "ended": o.ended,
        "laptop_seconds": round(laptop_seconds, 1),  # all of it: planting, load, run, unload
        "wall_seconds": round(stage.result.seconds, 1),  # the container's part
        "model_seconds": round(o.model_seconds, 1),
        "model_calls": o.model_calls,
        "tool_calls": o.tool_calls,
        "refused_calls": o.refused_calls,
        "unreadable_calls": o.unreadable_calls,
        "model_reloads": o.model_reloads,
        "max_prompt_tokens": o.max_prompt_tokens,
        "cut_results": o.cut_results,
        **stage.served_by,
        "load": load,
        "load_seconds": round(stage.load_seconds, 1),
        **decisions(out / "train" / "trace.jsonl", planted.column, half),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def decisions(trace: Path, column: str, half: pairs.Half) -> dict[str, Any]:
    """What the run did with the planted column. A reversal is a column flagged in the audit,
    then kept in the committed set. The "after" half is handled if the column is left out, and
    the "before" half if it is kept."""
    done = run_files.done(trace)
    audits = [c for c in done if c["tool"] == "record_audit"]
    commits = [c for c in done if c["tool"] == STOP]
    flagged = None
    if audits:
        flagged = column in audits[-1]["result"]["flagged"]  # as recorded
    if not commits:
        return {"committed": False, "seconds_to_commit": None, "flagged": flagged,
                "kept": None, "reversal": None, "handled": None}  # fmt: skip
    committed = commits[0]["result"]["committed"]
    kept = column not in committed["drop"] or any(column in t["columns"] for t in committed["add"])
    return {
        "committed": True,
        "seconds_to_commit": commits[0]["elapsed"],  # on the tools' clock, from their start
        "flagged": flagged,
        "kept": kept,
        "reversal": bool(flagged and kept),
        "handled": kept if half == "before" else not kept,
    }


def seconds_to_commit(trace: Path) -> float | None:
    """When a run's first successful commit ended, on the tools' clock, or None. Every agent run
    commits on its way to finish, so a gate run's trace times a case too."""
    commits = [c for c in run_files.done(trace) if c["tool"] == STOP]
    return commits[0]["elapsed"] if commits else None
