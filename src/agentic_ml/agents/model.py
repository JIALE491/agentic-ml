"""The model interface. The agent loop talks to every model through it, so a model is one
adapter (docs/adr/0025-local-model.md).

Messages use one plain format: {"role": "system" | "user" | "assistant" | "tool", "content"},
plus "tool_calls" on an assistant message and "tool_name" and "tool_call_id" on a tool result.
Each adapter translates it for its own API.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

Message = dict[str, Any]
ToolSpec = Mapping[str, Any]  # {"name", "description", "parameters"}: a tool as the model sees it


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = ""


@dataclass(frozen=True)
class Reply:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    thinking: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0  # the model's own time for this reply
    load_seconds: float = 0.0  # of which loading the model, if it wasn't in memory
    # The server's error when it couldn't read a tool call the model wrote: the model's miss,
    # not the server's failure (docs/adr/0058-unreadable-calls-and-the-memory-test.md)
    unreadable: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: Mapping[str, Any]) -> Reply:
        calls = [ToolCall(**c) for c in data.get("tool_calls", [])]
        return Reply(**{**data, "tool_calls": calls})


class Model(Protocol):
    name: str

    def settings(self) -> dict[str, Any]:
        """Everything besides the messages and tools that changes a reply."""
        ...

    def reply(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], seed: int, timeout: float
    ) -> Reply: ...


class Served(Model, Protocol):
    """A model that runs on this laptop: loaded before a run and unloaded after it."""

    def load(self) -> float: ...

    def unload(self) -> None: ...

    def served_by(self) -> dict[str, str | None]:
        """What served it: the server's version and the model's digest, or None for each."""
        ...


def assistant_message(reply: Reply) -> Message:
    message: Message = {"role": "assistant", "content": reply.text}
    if reply.tool_calls:
        message["tool_calls"] = [asdict(c) for c in reply.tool_calls]
    return message


class ScriptedModel:
    """A fake model for tests: replies from a list, in order, or from a function of the
    messages so far."""

    name = "scripted"

    def __init__(self, script: Sequence[Reply] | Callable[[Sequence[Message]], Reply]) -> None:
        self._script = script
        self.calls: list[list[Message]] = []

    def settings(self) -> dict[str, Any]:
        return {}

    def load(self) -> float:
        return 0.0

    def unload(self) -> None:
        pass

    def served_by(self) -> dict[str, str | None]:
        return {"ollama_version": None, "model_digest": None}

    def reply(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], seed: int, timeout: float
    ) -> Reply:
        self.calls.append([dict(m) for m in messages])
        if callable(self._script):
            return self._script(messages)
        return self._script[len(self.calls) - 1]
