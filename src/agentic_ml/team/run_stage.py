"""v2's training stage in the runner (docs/adr/0110): the auditor, the binding drop, then v1's
frozen agent, recorded beside v1's usual record.

The runner looks a team's stage up by system, and this module registers v2's when it is
imported, so the harness imports nothing from `team` (docs/conventions.md). The host's entry
points import it: `team/cli.py` and `team/checks.py`. The package itself doesn't, since the
container imports it for the auditor's tool server, and this module is the host's.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from agentic_ml.agents.systems import agent, memory_mode
from agentic_ml.core.run_record import RunRecord
from agentic_ml.harness import runner
from agentic_ml.harness.versions import v1_code_digest
from agentic_ml.sandbox import docker
from agentic_ml.team import v2


def train_stage(
    spec: runner.RunSpec, record: RunRecord, train_split: Path, run_dir: Path
) -> tuple[docker.Result, str | None]:
    """v2's training stage, and why the harness stopped it, if it did."""
    model = agent("v1").model
    record.code_digest = v1_code_digest()  # v1's agent, pinned by v2's record
    stage = v2.train(model, train_split=train_split, out=run_dir, seed=spec.seed,
                     grace_seconds=runner.STARTUP_GRACE_SECONDS, memory=memory_mode(),
                     cutoff_seconds=spec.cutoff_seconds + runner.LIMIT_MARGIN_SECONDS)  # fmt: skip
    record.auditor = stage.record()
    record.model, record.model_settings = model.name, dataclasses.asdict(model)
    audit = stage.audit.outcome
    if stage.agent is None:
        record.model_calls = audit.model_calls
        record.agent_ended = f"the auditor ended: {audit.ended}"
        record.log(f"the auditor ended without an accepted audit: {audit.ended}")
        stop = f"the harness stopped the auditor: {audit.ended}" if audit.harness_stop else None
        result = stage.audit.result or docker.Result(1, False, 0.0, "no auditor session")
        return result, stop
    o = stage.agent.outcome
    record.memory_mode, record.unloads = stage.agent.memory, o.unloads
    record.reload_seconds = round(o.reload_seconds, 1)
    record.model_reloads, record.max_prompt_tokens = o.model_reloads, o.max_prompt_tokens
    record.cut_results = o.cut_results
    record.ollama_version = stage.agent.served_by.get("ollama_version")
    record.model_digest = stage.agent.served_by.get("model_digest")
    record.model_calls = stage.model_calls  # the auditor's and the agent's, out of 100
    record.model_seconds = round(o.model_seconds + audit.model_seconds, 1)
    record.tool_calls = o.tool_calls + audit.tool_calls
    record.refused_calls = o.refused_calls + audit.refused_calls
    record.unreadable_calls = o.unreadable_calls + audit.unreadable_calls
    record.agent_ended, record.loop_tunes = o.ended, o.loop_tunes
    dropped = ", ".join(stage.dropped.columns) if stage.dropped else ""
    record.log(f"the auditor flagged {dropped or 'nothing'}, in {audit.model_calls} model "
               f"calls; the agent ended: {o.ended}")  # fmt: skip
    stop = f"the harness stopped the agent: {o.ended}" if stage.agent.harness_stop else None
    return stage.agent.result, stop


def test_drops(record: RunRecord) -> list[str]:
    """The columns v2's binding drop left out of training, which scoring leaves out too
    (docs/adr/0116, fix (a)): none if the auditor never recorded or dropped nothing."""
    return list((record.auditor or {}).get("dropped") or [])


runner.TEAM_STAGES["v2"] = train_stage
runner.TEST_DROPS["v2"] = test_drops
