"""The auditor: a separate agent on v1's model and settings, served only v1's audit tools, that
ends at its first accepted record_audit (docs/adr/0110).

Its loop is its own and short: v1's loop holds rules for finish and the work budget that don't
apply to an audit. Like v1's, it runs on LangGraph's StateGraph (docs/adr/0119, section 9).
Its model calls and its time come out of v2's budget, so v1's agent gets what the auditor
leaves.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from langgraph.graph import START as START_NODE

from agentic_ml.agents import loop
from agentic_ml.agents.calls import Recorded
from agentic_ml.agents.model import Message, Model, Reply, Served, ToolSpec, assistant_message
from agentic_ml.agents.systems import ModelSettings
from agentic_ml.harness.agents import STARTUP_SECONDS, McpTools
from agentic_ml.sandbox import docker
from agentic_ml.tools import mcp

AUDITOR_CALLS = 10  # at most, out of v2's 100 (docs/adr/0110)
AUDIT_SECONDS = 1800  # a leak case's safety cutoff: the audit alone, which only catches a hang
AUDIT_SERVER = "agentic_ml.team.jobs.audit_server"
START = "Start with audit."
NUDGE = (
    "Reply with a tool call. Nobody reads plain text here, and only record_audit ends the audit."
)
STOP = "record_audit"


def role() -> str:
    return resources.files("agentic_ml.team").joinpath("roles/auditor.md").read_text()


@dataclass
class AuditOutcome:
    ended: str = ""  # recorded, model calls, no tool call, cutoff, tools gone: ..., model server
    flagged: list[str] | None = None  # the accepted record_audit's flags, the tools' included
    harness_stop: bool = False
    model_calls: int = 0
    model_seconds: float = 0.0
    tool_calls: int = 0
    refused_calls: int = 0
    unreadable_calls: int = 0
    transcript: list[Message] = field(default_factory=list)


@dataclass
class _Audit:
    """The auditor's state between graph steps: the project's own types."""

    model: Model
    tools: loop.Tools
    seed: int
    context: int
    max_calls: int
    clock: Callable[[], float]
    cutoff: float
    specs: list[ToolSpec]
    messages: list[Message]
    outcome: AuditOutcome
    misses: int = 0
    reply: Reply | None = None
    next: str = ""  # "request", "calls" or "end"


class _State(TypedDict):
    run: _Audit


def _request(state: _State) -> _State:
    """One model request, with the checks before it (docs/loop-contract.md, section 7)."""
    r = state["run"]
    o = r.outcome
    r.next = "end"
    if o.model_calls >= r.max_calls:
        o.ended = "model calls"
        return state
    left = r.cutoff - r.clock()
    if left <= 0:
        o.ended, o.harness_stop = "cutoff", True
        return state
    loop.cut(r.messages, r.specs, r.context)
    began = r.clock()
    try:
        reply = r.model.reply(r.messages, r.specs, r.seed, left)
    except Exception as error:  # a model server that fails or hangs: the harness's stop
        o.model_seconds += r.clock() - began
        o.ended, o.harness_stop = f"model server: {error!r}", True
        return state
    o.model_calls += 1
    o.model_seconds += r.clock() - began
    r.messages.append(assistant_message(reply))
    if reply.unreadable:
        o.unreadable_calls += 1
    if not reply.tool_calls:
        r.misses += 1
        if r.misses == loop.MAX_REPLIES_WITHOUT_A_CALL:
            o.ended = "no tool call"
            return state
        nudge = loop.UNREADABLE.format(error=reply.unreadable) if reply.unreadable else NUDGE
        r.messages.append({"role": "user", "content": nudge})
        r.next = "request"
        return state
    r.misses = 0
    r.reply, r.next = reply, "calls"
    return state


def _calls(state: _State) -> _State:
    """The reply's tool calls, in order, until record_audit is accepted."""
    r = state["run"]
    o = r.outcome
    assert r.reply is not None
    r.next = "end"
    for call in r.reply.tool_calls:
        try:
            result: dict[str, Any] = r.tools.call(call.name, call.arguments)
        except Exception as error:  # the server stopped answering
            o.ended = f"tools gone: {error!r}"
            return state
        result = {**result, "model_calls_left": r.max_calls - o.model_calls}
        o.tool_calls += 1
        r.messages.append({"role": "tool", "tool_name": call.name, "tool_call_id": call.id,
                           "content": json.dumps(result)})  # fmt: skip
        if "error" in result:
            o.refused_calls += 1
        elif call.name == STOP:
            o.flagged = [str(c) for c in result["flagged"]]
            o.ended = "recorded"
            return state
    r.next = "request"
    return state


def _next(state: _State) -> str:
    return state["run"].next


def graph() -> Any:
    """The auditor's loop as a LangGraph StateGraph, built as v1's is (agents/loop.py)."""
    built = StateGraph(_State)
    built.add_node("request", _request)
    built.add_node("calls", _calls)
    built.add_edge(START_NODE, "request")
    built.add_conditional_edges("request", _next, {"request": "request", "calls": "calls",
                                                   "end": END})  # fmt: skip
    built.add_conditional_edges("calls", _next, {"request": "request", "end": END})
    return built.compile()


_GRAPH = graph()


def run_loop(
    model: Model,
    tools: loop.Tools,
    prompt: str,
    *,
    seed: int,
    seconds: float,
    context: int,
    max_calls: int = AUDITOR_CALLS,
    clock: Callable[[], float] = time.monotonic,
) -> AuditOutcome:
    """Run the auditor until record_audit is accepted, its calls run out, or it stops calling
    tools."""
    cutoff = clock() + seconds
    specs = tools.specs()
    messages: list[Message] = [{"role": "system", "content": prompt},
                               {"role": "user", "content": START}]  # fmt: skip
    outcome = AuditOutcome(transcript=messages)
    state = _Audit(model=model, tools=tools, seed=seed, context=context, max_calls=max_calls,
                   clock=clock, cutoff=cutoff, specs=specs, messages=messages,
                   outcome=outcome)  # fmt: skip
    loop.invoke(_GRAPH, {"run": state}, loop.steps_at_most(max_calls))
    return outcome


@dataclass(frozen=True)
class AuditStage:
    result: docker.Result | None
    outcome: AuditOutcome
    seconds: float  # all of it, the container's start included


def run(
    settings: ModelSettings,
    model: Served,
    *,
    train_split: Path,
    descriptions: Path | None,
    out: Path,
    agent_dir: Path,
    seed: int,
    seconds: float,
    max_calls: int = AUDITOR_CALLS,
) -> AuditStage:
    """The auditor on one training split, in the sandbox. The model is loaded first and left
    loaded for v1's agent."""
    began = time.monotonic()
    model.load()
    command = ["python", "-m", AUDIT_SERVER, "--seed", str(seed), "--threads", str(docker.THREADS)]
    mounts = [docker.Mount(train_split, "/data/train.parquet"),
              docker.Mount(out, "/out", writable=True)]  # fmt: skip
    if descriptions is not None:
        command += ["--descriptions", "/data/descriptions.json"]
        mounts.append(docker.Mount(descriptions, "/data/descriptions.json"))
    out.mkdir(parents=True, exist_ok=True)
    agent_dir.mkdir(parents=True, exist_ok=True)
    session = docker.Session(command, mounts=mounts, timeout_seconds=seconds)
    try:
        client = mcp.Client(session.send, session.receive)
        try:
            client.initialize(STARTUP_SECONDS)
        except mcp.ServerGone as error:
            outcome = AuditOutcome(ended=f"tools never started: {error}", harness_stop=True)
        else:
            tools = McpTools(client, lambda: session.deadline - time.monotonic())
            try:
                outcome = run_loop(Recorded(model, agent_dir / "calls.jsonl"), tools, role(),
                                   seed=seed, seconds=seconds - (time.monotonic() - began),
                                   context=settings.context, max_calls=max_calls)  # fmt: skip
            except mcp.ServerGone as error:
                outcome = AuditOutcome(ended=f"tools gone: {error}")
    finally:
        result = session.close()
    (agent_dir / "transcript.json").write_text(json.dumps(outcome.transcript, indent=1) + "\n")
    return AuditStage(result, outcome, time.monotonic() - began)
