"""Agent systems: a role and a model with its settings (docs/adr/0027-agent-loop.md).

A role is a prompt file in roles/. v1's model is lfm3:1.7b, read with its record from
registry/v1-model.json (docs/adr/0073-v1s-model-for-the-laptop.md) when it is first used, not
when this module is imported. Without that record v1 has no model, and the harness refuses to
run it (docs/adr/0114): the pick that came before it, registry/model-pick.json
(docs/adr/0043-one-unattended-batch.md), is read only by the commands that made it. Checks name
their model themselves. Whether the model leaves memory while the tools train is measured, and
read from registry/memory-mode.json (docs/adr/0047).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentic_ml.agents.ollama import OllamaModel
from agentic_ml.paths import MEMORY_MODE, V1_MODEL, shown

MemoryMode = Literal["unload", "page"]


@dataclass(frozen=True)
class ModelSettings:
    name: str  # the Ollama tag
    context: int = 32768  # tokens
    think: bool = False
    temperature: float = 0.3

    def model(self, keep_alive: int) -> OllamaModel:
        """The model, kept in memory for `keep_alive` seconds after each request."""
        return OllamaModel(
            self.name,
            context=self.context,
            think=self.think,
            temperature=self.temperature,
            keep_alive=keep_alive,
        )


@dataclass(frozen=True)
class AgentSystem:
    role: str
    model: ModelSettings


@dataclass(frozen=True)
class ModelRecord:
    """A model as it was measured, which runs check Ollama against (docs/adr/0041, 0066)."""

    name: str
    context: int
    ollama_version: str | None
    model_digest: str | None


class NoModel(RuntimeError):
    """v1's model has no record, and nothing takes one from anywhere else (docs/adr/0114)."""


def model_record(chosen: Path | None = None) -> ModelRecord:
    """v1's model as recorded: the model chosen for the laptop (docs/adr/0073)."""
    chosen = chosen or V1_MODEL
    if not chosen.is_file():
        raise NoModel(f"v1 has no model: {shown(chosen)} is missing (docs/adr/0073, 0114)")
    record = json.loads(chosen.read_text())
    return ModelRecord(*(record[k] for k in ("name", "context", "ollama_version",
                                             "model_digest")))  # fmt: skip


def settings(chosen: Path | None = None) -> ModelSettings:
    """v1's model's settings, from its record."""
    record = model_record(chosen)
    return ModelSettings(record.name, context=record.context)


class NoMemoryMode(RuntimeError):
    """The memory test hasn't decided yet, and nothing assumes a mode for it (docs/adr/0058)."""


def memory_mode(path: Path = MEMORY_MODE) -> MemoryMode:
    """Unloading or paging the model, as the memory test decided (docs/adr/0047, 0056)."""
    if not path.exists():
        raise NoMemoryMode("no memory mode yet: run memory-mode first (docs/adr/0058)")
    mode: MemoryMode = json.loads(path.read_text())["mode"]
    return mode


AGENTS = ("v1",)  # the agent systems, by name


def agent(system: str) -> AgentSystem:
    """An agent system, with its model read from its record now."""
    if system not in AGENTS:
        raise KeyError(f"{system} isn't an agent system: they are {', '.join(AGENTS)}")
    return AgentSystem(role=system, model=settings())
