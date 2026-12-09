"""v2's training stage: the auditor, the binding drop, then v1's frozen agent on what is left
(docs/adr/0110), as one LangGraph StateGraph (docs/adr/0119, section 9).

- **The binding drop.** The harness writes the training split without every column the auditor's
  accepted record_audit flagged, the tools' forced flags included, and the descriptions without
  theirs. v1's agent never sees those columns, so it can't keep them.
- **The budget.** The auditor's model calls come out of v2's 100, and its time out of the safety
  cutoff, so v2 gets no more than v1. The audit scores no configuration, so the work budget
  stays v1's.
- **An auditor that never records** ends the run: the audit is v2's first step, as it is v1's,
  and nothing assumes a decision it didn't make.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from agentic_ml.agents import loop
from agentic_ml.agents.model import Served
from agentic_ml.agents.systems import MemoryMode, ModelSettings
from agentic_ml.data.split import TARGET
from agentic_ml.harness import agents
from agentic_ml.team import auditor

ROLE = "v1"  # v1's frozen agent, after the auditor


@dataclass(frozen=True)
class Dropped:
    train: Path
    descriptions: Path | None
    columns: list[str]  # the columns left out, in the split's order


def binding_drop(
    train_split: Path, descriptions: Path | None, flagged: Sequence[str], out: Path
) -> Dropped:
    """The split and descriptions without the flagged columns."""
    frame = pd.read_parquet(train_split)
    if TARGET in flagged:
        raise ValueError("the target can't be flagged")
    unknown = sorted(set(flagged) - set(frame.columns))
    if unknown:
        raise ValueError(f"flagged columns not in the split: {unknown}")
    columns = [c for c in frame.columns if c in set(flagged)]
    out.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=columns).to_parquet(out / "train.parquet")
    kept = None
    if descriptions is not None:
        found = json.loads(descriptions.read_text())
        kept = out / "descriptions.json"
        kept.write_text(json.dumps({c: d for c, d in found.items() if c not in set(flagged)}))
    return Dropped(out / "train.parquet", kept, columns)


@dataclass(frozen=True)
class V2Stage:
    audit: auditor.AuditStage
    dropped: Dropped | None
    agent: agents.AgentStage | None  # None if the auditor never recorded

    @property
    def model_calls(self) -> int:
        calls = self.audit.outcome.model_calls
        return calls + (self.agent.outcome.model_calls if self.agent else 0)

    def record(self) -> dict[str, Any]:
        """What the run record keeps of the auditor, beside v1's usual record."""
        o = self.audit.outcome
        return {"ended": o.ended, "flagged": o.flagged, "model_calls": o.model_calls,
                "model_seconds": round(o.model_seconds, 1), "tool_calls": o.tool_calls,
                "refused_calls": o.refused_calls, "unreadable_calls": o.unreadable_calls,
                "seconds": round(self.audit.seconds, 1),
                "dropped": self.dropped.columns if self.dropped else None}  # fmt: skip


@dataclass
class _Team:
    """v2's state between its three graph steps: the project's own types."""

    settings: ModelSettings
    model: Served
    train_split: Path
    out: Path
    seed: int
    grace_seconds: float
    memory: MemoryMode
    descriptions: Path | None
    stop_after: str | None
    cutoff_seconds: int
    max_calls: int
    trials: int | None
    began: float
    audit: auditor.AuditStage | None = None
    dropped: Dropped | None = None
    agent: agents.AgentStage | None = None


class _State(TypedDict):
    run: _Team


def _audit(state: _State) -> _State:
    """The auditor, in its own container, served only the audit tools."""
    r = state["run"]
    r.audit = auditor.run(
        r.settings, r.model, train_split=r.train_split, descriptions=r.descriptions,
        out=r.out / "auditor" / "train", agent_dir=r.out / "auditor" / "agent", seed=r.seed,
        seconds=r.cutoff_seconds, max_calls=min(auditor.AUDITOR_CALLS, r.max_calls),
    )  # fmt: skip
    if r.audit.outcome.flagged is None:  # it never recorded: the run ends here
        r.model.unload()
    return state


def _drop(state: _State) -> _State:
    """The harness's binding drop, a fixed step: no model, no choice."""
    r = state["run"]
    assert r.audit is not None and r.audit.outcome.flagged is not None
    r.dropped = binding_drop(r.train_split, r.descriptions, r.audit.outcome.flagged,
                             r.out / "split")  # fmt: skip
    return state


def _agent(state: _State) -> _State:
    """v1's frozen agent on what is left, with the calls and time the auditor left."""
    r = state["run"]
    assert r.audit is not None and r.dropped is not None
    r.agent = agents.train(
        r.settings, ROLE, train_split=r.dropped.train, out=r.out / "train",
        agent_dir=r.out / "agent", seed=r.seed, grace_seconds=r.grace_seconds, memory=r.memory,
        model=r.model, descriptions=r.dropped.descriptions, stop_after=r.stop_after,
        cutoff_seconds=max(1, round(r.cutoff_seconds - (time.monotonic() - r.began))),
        max_calls=r.max_calls - r.audit.outcome.model_calls, trials=r.trials,
    )  # fmt: skip
    return state


def _recorded(state: _State) -> str:
    audit = state["run"].audit
    return "drop" if audit is not None and audit.outcome.flagged is not None else "end"


def graph() -> Any:
    """v2 as one LangGraph StateGraph: the auditor, the harness's drop as a fixed step, then v1's
    agent, one step at a time (docs/adr/0119, section 9). Each agent's own loop is its own graph
    inside its step, so the auditor and the agent stay in separate containers."""
    built = StateGraph(_State)
    built.add_node("auditor", _audit)
    built.add_node("drop", _drop)
    built.add_node("agent", _agent)
    built.add_edge(START, "auditor")
    built.add_conditional_edges("auditor", _recorded, {"drop": "drop", "end": END})
    built.add_edge("drop", "agent")
    built.add_edge("agent", END)
    return built.compile()


_GRAPH = graph()
STEPS = 3  # auditor, drop, agent: the graph's largest number of steps


def train(
    settings: ModelSettings,
    *,
    train_split: Path,
    out: Path,
    seed: int,
    grace_seconds: float,
    memory: MemoryMode = "unload",
    model: Served | None = None,  # tests pass a scripted one
    descriptions: Path | None = None,
    stop_after: str | None = None,
    cutoff_seconds: int = agents.CUTOFF_SECONDS,
    max_calls: int = loop.MODEL_CALLS,
    trials: int | None = None,
) -> V2Stage:
    """v2 on one training split. `out` gets auditor/ (its trace and calls), split/ (the split
    after the drop), and train/ and agent/ as a v1 run has them."""
    keep_alive = cutoff_seconds + round(grace_seconds) + agents.KEEP_ALIVE_MARGIN
    model = model or settings.model(keep_alive)
    state = _Team(settings=settings, model=model, train_split=train_split, out=out, seed=seed,
                  grace_seconds=grace_seconds, memory=memory, descriptions=descriptions,
                  stop_after=stop_after, cutoff_seconds=cutoff_seconds, max_calls=max_calls,
                  trials=trials, began=time.monotonic())  # fmt: skip
    loop.invoke(_GRAPH, {"run": state}, STEPS)
    assert state.audit is not None
    return V2Stage(state.audit, state.dropped, state.agent)
