"""The LangGraph port's own rules: the project's own state
types, one step at a time, no retries, no node time limits, a recursion limit above the largest
possible number of steps, and no LangSmith, tracing or network call. That the ported loops send
every recorded request exactly is the loop-contract test's job (tests/test_loop_contract.py)."""

import ast
import socket
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tracers.langchain import wait_for_all_tracers

from agentic_ml.agents import loop
from agentic_ml.agents.model import Reply, ScriptedModel, ToolCall
from agentic_ml.agents.model import ToolSpec as Spec
from agentic_ml.paths import REPO_ROOT
from agentic_ml.team import auditor, v2

PORTED = [REPO_ROOT / "src" / "agentic_ml" / p for p in
          ("agents/loop.py", "team/auditor.py", "team/v2.py")]  # fmt: skip
GRAPHS = {"v1's loop": loop.graph(), "the auditor's loop": auditor.graph(), "v2": v2.graph()}


class EchoTools:
    def specs(self) -> list[Spec]:
        return [{"name": "probe", "description": "", "parameters": {"type": "object"}}]

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return {"done": name}

    def fits(self, name: str, arguments: Mapping[str, Any]) -> bool:
        return False


def test_the_ported_modules_import_no_langchain_messages_and_no_prebuilt_graphs() -> None:
    for path in PORTED:
        tree = ast.parse(path.read_text())
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
        }
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                 for a in n.names}  # fmt: skip
        assert not any(m and m.startswith("langchain") for m in imported), path
        assert not any(m and "prebuilt" in m for m in imported), path
        assert not names & {"MessagesState", "add_messages", "BaseMessage", "AIMessage",
                            "HumanMessage", "ToolMessage", "SystemMessage"}, path  # fmt: skip


@pytest.mark.parametrize("name", GRAPHS)
def test_each_graph_has_no_retries_no_time_limits_and_no_checkpointer(name: str) -> None:
    compiled = GRAPHS[name]
    assert compiled.checkpointer is None
    for node_name, node in compiled.builder.nodes.items():
        assert not node.retry_policy, (name, node_name)
        assert getattr(node, "timeout", None) is None, (name, node_name)


@pytest.mark.parametrize("name", GRAPHS)
def test_each_graph_runs_one_step_at_a_time(name: str) -> None:
    """No node fans out: every node has one way on, a plain edge or one conditional route."""
    builder = GRAPHS[name].builder
    plain: dict[str, int] = {}
    for start, _ in builder.edges:
        plain[start] = plain.get(start, 0) + 1
    for node in [*builder.nodes, "__start__"]:
        routes = len(builder.branches.get(node, {}))
        assert plain.get(node, 0) + routes <= 1, (name, node)


def test_the_recursion_limit_is_above_the_largest_number_of_steps() -> None:
    """A model that never calls a tool ends after 3 replies; one that always calls a tool runs
    every model call it has, two steps each. Both stay inside the limit the loop sets."""
    calls = 0

    def busy(messages: Any) -> Reply:
        nonlocal calls
        calls += 1
        return Reply("", [ToolCall("probe", {"n": calls}, f"c{calls}")])

    outcome = loop.run(ScriptedModel(busy), EchoTools(), "p", seed=0, seconds=60, context=32768,
                       max_calls=40)  # fmt: skip
    assert (outcome.ended, outcome.model_calls) == ("model calls", 40)
    assert loop.steps_at_most(40) == 81


def test_no_network_call_even_with_tracing_switched_on_in_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2"):
        monkeypatch.setenv(name, "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "not-a-key")
    attempts: list[Any] = []

    def refuse(self: socket.socket, address: Any) -> None:
        attempts.append(address)
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: refuse(None, a))  # type: ignore[arg-type]
    replies = [Reply("", [ToolCall("probe", {}, "c1")]), Reply("no call")] * 2
    outcome = loop.run(ScriptedModel(replies), EchoTools(), "p", seed=0, seconds=60,
                       context=32768, max_calls=4)  # fmt: skip
    audit = auditor.run_loop(ScriptedModel(replies), EchoTools(), "p", seed=0, seconds=60,
                             context=32768, max_calls=4)  # fmt: skip
    wait_for_all_tracers()  # a tracer posts from a thread of its own: let any post happen
    assert outcome.model_calls == 4 and audit.model_calls == 4
    assert attempts == []


def test_v2s_graph_ends_after_an_auditor_that_never_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drop and the agent run only after an accepted record_audit."""
    ran: list[str] = []
    stage = auditor.AuditStage(None, auditor.AuditOutcome(ended="no tool call"), 1.0)
    monkeypatch.setattr(auditor, "run", lambda *a, **k: ran.append("auditor") or stage)
    monkeypatch.setattr(v2, "binding_drop", lambda *a, **k: ran.append("drop"))
    monkeypatch.setattr(v2.agents, "train", lambda *a, **k: ran.append("agent"))
    model = ScriptedModel([])
    result = v2.train(None, train_split=tmp_path / "t.parquet", out=tmp_path, seed=0,  # type: ignore[arg-type]
                      grace_seconds=1, model=model)  # fmt: skip
    assert ran == ["auditor"] and result.dropped is None and result.agent is None
