"""Every model call goes into the run's call log, which is also its replay cache
(docs/adr/0027-agent-loop.md).

A call's key is the SHA-256 of everything that can change its reply: the model, its settings,
the messages, the tools and the seed. A replay answers each request from the log, and a request
the log doesn't hold stops the replay instead of calling a model.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from agentic_ml.agents.model import Message, Model, Reply, ToolSpec
from agentic_ml.agents.ollama import OllamaModel


def request_key(
    model: str,
    settings: Mapping[str, Any],
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    seed: int,
) -> str:
    request = {"model": model, "settings": settings, "messages": messages, "tools": tools,
               "seed": seed}  # fmt: skip
    blob = json.dumps(request, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


class Recorded:
    """A model whose every reply is added to the call log as it arrives."""

    def __init__(self, model: Model, log: Path) -> None:
        self.model, self.log = model, log
        self.name = model.name

    def settings(self) -> dict[str, Any]:
        return self.model.settings()

    def reply(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], seed: int, timeout: float
    ) -> Reply:
        key = request_key(self.name, self.settings(), messages, tools, seed)
        began = time.monotonic()
        reply = self.model.reply(messages, tools, seed, timeout)
        entry = {"key": key, "wall_seconds": round(time.monotonic() - began, 3),
                 "reply": reply.to_json()}  # fmt: skip
        with self.log.open("a") as log:
            log.write(json.dumps(entry) + "\n")
        return reply


class ReplayMiss(RuntimeError):
    """The replayed run asked for something the recorded run never did."""


class Replayed:
    """Answers from a call log, without calling any model."""

    def __init__(self, log: Path, name: str, settings: Mapping[str, Any]) -> None:
        self.name, self._settings = name, dict(settings)
        entries = [json.loads(line) for line in log.read_text().splitlines()]
        self.replies = {e["key"]: Reply.from_json(e["reply"]) for e in entries}
        self.recorded, self.answered = len(entries), 0

    def settings(self) -> dict[str, Any]:
        return self._settings

    def load(self) -> float:  # nothing to load: no model runs in a replay
        return 0.0

    def unload(self) -> None:
        pass

    def served_by(self) -> dict[str, str | None]:  # no server: the log answers
        return {"ollama_version": None, "model_digest": None}

    def reply(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], seed: int, timeout: float
    ) -> Reply:
        key = request_key(self.name, self._settings, messages, tools, seed)
        if key not in self.replies:
            raise ReplayMiss(f"call {self.answered + 1}, {len(messages)} messages in: not logged")
        self.answered += 1
        return self.replies[key]


class Timed:
    """A replay that still calls the real model, for its time (docs/adr/0047): each request goes
    to the model, which writes as many tokens as it did in the recording, and the recorded reply
    drives the run. So the run repeats the recorded one exactly, while the model does the same
    work."""

    def __init__(self, model: OllamaModel, log: Path) -> None:
        self.model, self.name = model, model.name
        self.log = Replayed(log, model.name, model.settings())

    def settings(self) -> dict[str, Any]:
        return self.model.settings()

    def load(self) -> float:
        return self.model.load()

    def unload(self) -> None:
        self.model.unload()

    def served_by(self) -> dict[str, str | None]:
        return self.model.served_by()

    def reply(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], seed: int, timeout: float
    ) -> Reply:
        recorded = self.log.reply(messages, tools, seed, timeout)
        # an unreadable call came with no token count: the model writes until it stops, as then
        tokens = recorded.output_tokens or None
        timed = self.model.reply(messages, tools, seed, timeout, max_tokens=tokens)
        return replace(recorded, seconds=timed.seconds, load_seconds=timed.load_seconds,
                       input_tokens=timed.input_tokens)  # fmt: skip
