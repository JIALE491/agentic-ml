"""A v2 run, run again from its recorded model calls (docs/adr/0110; v1's is harness/replay.py).

v2's run has two call logs: the auditor's, then v1's agent's. The replay answers both, in the
order they were recorded, through one InOrder model, since the auditor always runs first. It
passes only if v1's agent's run matches as a v1 replay must, and the auditor's trace is the
same too: the same flags, so the same drop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentic_ml.agents.systems import ModelSettings
from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import split
from agentic_ml.harness import rebuild
from agentic_ml.harness import replay as v1_replay
from agentic_ml.harness.runner import STARTUP_GRACE_SECONDS
from agentic_ml.team import v2

AUDITOR_LOG = Path("auditor") / "agent" / "calls.jsonl"
AGENT_LOG = Path("agent") / "calls.jsonl"
AUDITOR_TRACE = Path("auditor") / "train" / "trace.jsonl"


def replay(
    record: RunRecord, run_dir: Path, out: Path, root: Path, run: dict[str, str | None],
    image: dict[str, str] | None, here: str,
) -> dict[str, Any]:  # fmt: skip
    """Run it again, and compare, as v1's replay does, with the auditor's trace compared too."""
    if record.system.partition(".")[0] != "v2" or record.model_settings is None:
        raise v1_replay.CannotReplay(f"{record.run_id} is not a v2 run")
    refused = v1_replay.accepts(run, image, here)
    if refused:
        raise v1_replay.CannotReplay(f"{record.run_id}: " + "; ".join(refused))
    needed = [AUDITOR_LOG, AUDITOR_TRACE] + (
        [AGENT_LOG] if record.auditor and record.auditor.get("flagged") is not None else []
    )
    for path in needed:
        if not (run_dir / path).exists():
            raise v1_replay.CannotReplay(f"{record.run_id} has no {path}")
    out.mkdir(parents=True)
    calls = out / "recorded-calls.jsonl"  # the auditor's, then the agent's
    calls.write_text("".join((run_dir / p).read_text() for p in (AUDITOR_LOG, AGENT_LOG)
                             if (run_dir / p).exists()))  # fmt: skip
    settings = ModelSettings(**record.model_settings)
    model = v1_replay.InOrder(calls, settings.name, settings.model(0).settings())
    (out / "train").mkdir()
    stage = v2.train(settings, train_split=split.split_paths(record.dataset_id, root).train,
                     out=out, seed=record.seed, grace_seconds=STARTUP_GRACE_SECONDS,
                     model=model)  # fmt: skip
    ended = stage.agent.outcome.ended if stage.agent else f"the auditor ended: " \
        f"{stage.audit.outcome.ended}"  # fmt: skip
    report = v1_replay.compare(record, run_dir, out, ended, model.recorded, model.answered)
    run_audit, replay_audit = (v1_replay._lines(d / AUDITOR_TRACE) for d in (run_dir, out))
    same = len(run_audit) == len(replay_audit) and all(
        v1_replay.close(a, b) for a, b in zip(run_audit, replay_audit, strict=True)
    )
    report["auditor"] = {"same": same, "exact": run_audit == replay_audit,
                         "flagged": stage.audit.outcome.flagged}  # fmt: skip
    report["exact"] = report["exact"] and run_audit == replay_audit
    report["matches"] = report["matches"] and same
    report["answered_by_order"] = model.by_order
    return report


rebuild.REPLAYERS["v2"] = replay  # the rebuild replays v2's runs, both logs
