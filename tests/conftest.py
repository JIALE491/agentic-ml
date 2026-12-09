"""Shared fixtures. No test reaches a model or any API."""

import urllib.request
from collections.abc import Sequence
from typing import Any

import pytest

from agentic_ml.agents.model import Message, Reply, ScriptedModel, ToolCall
from agentic_ml.sandbox import docker

# The protocol in order, one call per reply, finishing with default LightGBM on every column.
# column `a` carries real signal, so it has the audit's evidence and is kept
AUDIT_DECISIONS = {"flagged": [], "kept": [{"column": "a", "reason": "lead_alone: real"}]}
PROTOCOL_CALLS: list[tuple[str, dict[str, Any]]] = [
    ("describe_task", {}), ("profile", {}), ("audit", {}), ("record_audit", AUDIT_DECISIONS),
    ("baseline", {}), ("commit_features", {}), ("finish", {"learner": "lgbm"}),
]  # fmt: skip


@pytest.fixture(autouse=True)
def own_machine_lock(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
                     ) -> None:  # fmt: skip
    """Each test has its own laptop lock, so a real batch never blocks a test, nor a test it."""
    monkeypatch.setenv("AGENTIC_ML_MACHINE", str(tmp_path_factory.mktemp("machine")))
    monkeypatch.delenv("AGENTIC_ML_BATCH", raising=False)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("tests make no network calls; use a scripted model")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


@pytest.fixture(scope="session")
def checked_image() -> None:
    docker.check_image()  # the Docker tests check the code in the working tree, not an older build


@pytest.fixture(autouse=True)
def current_image(request: pytest.FixtureRequest) -> None:
    """Every Docker test runs on an image built from the working tree's code, checked once."""
    if request.node.get_closest_marker("docker"):
        request.getfixturevalue("checked_image")


@pytest.fixture
def protocol_agent() -> ScriptedModel:
    def next_call(messages: Sequence[Message]) -> Reply:
        done = sum(m["role"] == "tool" for m in messages)
        name, arguments = PROTOCOL_CALLS[done]
        return Reply("", [ToolCall(name, arguments, f"c{done}")])

    return ScriptedModel(next_call)
