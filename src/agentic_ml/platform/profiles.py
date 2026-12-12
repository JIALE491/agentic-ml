"""Named model settings: a model chosen once, by name, instead of its flags each time.

    agentic-ml model-add big --model qwen3:8b --context 32768
    agentic-ml data-run churn --system v2.strip --profile big
    agentic-ml trial-init big --profile big
    agentic-ml doctor --profile big

A profile holds what `--model`, `--server`, `--context` and `--max-output` say, and the model as
its server served it when the profile was made: Ollama's version and the model's digest, or the
name a local OpenAI-style server lists, as a trial records its model. Giving `--profile` is the
same as giving those flags: the dataset's or the trial's model record is made the same way, and
its runs check it the same way.

Before a profile is used, its model is checked against the profile: a model its server no longer
serves under that name, or one whose digest or Ollama's version changed, is refused, so a name
never stands for two different models. Profiles live in `mydata/models.json`, which git ignores.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_ml.agents import ollama
from agentic_ml.platform import mydata, trial

FILE = "models.json"
PINNED = ("ollama_version", "model_digest")  # what an Ollama profile is pinned to


class ProfileError(RuntimeError):
    """A profile that can't be made or used, with the fix."""


@dataclass(frozen=True)
class Flags:
    """What a profile stands for: the flags it replaces."""

    model: str
    server: str | None
    context: int
    max_output: int | None  # None: no limit, as `--max-output 0`


def path() -> Path:
    return mydata.MYDATA / FILE


def load() -> dict[str, dict[str, Any]]:
    found = path()
    if not found.is_file():
        return {}
    profiles: dict[str, dict[str, Any]] = json.loads(found.read_text())["profiles"]
    return profiles


def add(
    name: str,
    model: str,
    context: int = 32768,
    max_output: int | None = trial.MAX_OUTPUT,
    server: str | None = None,
    replace: bool = False,
    fetch: Callable[[str, float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Save a profile, its model recorded as its server serves it now."""
    if not trial.NAME.fullmatch(name):
        raise ProfileError(f"a profile's name is lowercase letters, digits and dashes: {name!r}")
    profiles = load()
    if name in profiles and not replace:
        raise ProfileError(f"profile {name} exists: give --replace to record it again, or "
                           "use another name")  # fmt: skip
    try:
        record = trial.model_record(model, context, fetch or ollama.get, max_output, server)
    except trial.TrialError as refused:
        raise ProfileError(str(refused)) from None
    profiles[name] = record
    path().parent.mkdir(parents=True, exist_ok=True)
    path().write_text(json.dumps({"profiles": profiles}, indent=2) + "\n")
    return record


def get(name: str) -> dict[str, Any]:
    profiles = load()
    if name not in profiles:
        known = ", ".join(sorted(profiles)) or "none yet"
        raise ProfileError(f"no profile {name!r} (profiles: {known}); make it with "
                           f"`agentic-ml model-add {name} --model TAG`")  # fmt: skip
    return profiles[name]


def flags(record: dict[str, Any]) -> Flags:
    return Flags(record["name"], record.get("server"), record["context"], record["max_output"])


def check(name: str, fetch: Callable[[str, float], dict[str, Any]] | None = None) -> Flags:
    """The profile's flags, once its server still serves its model as the profile recorded it."""
    saved = get(name)
    given = flags(saved)
    redo = (f"agentic-ml model-add {name} --model {given.model} --replace, if the new one is "
            "meant")  # fmt: skip
    try:
        now = trial.model_record(given.model, given.context, fetch or ollama.get,
                                 given.max_output, given.server)  # fmt: skip
    except trial.TrialError as refused:
        raise ProfileError(f"profile {name}: {refused}. If the model was renamed, {redo}") from None
    for key in PINNED:
        if saved.get(key) != now.get(key):
            raise ProfileError(f"profile {name}: {given.model}'s {key.replace('_', ' ')} is "
                               f"{now.get(key)}, not the profile's {saved.get(key)}: the server "
                               f"serves another model under that name. {redo}")  # fmt: skip
    return given


def described(record: dict[str, Any]) -> str:
    """A profile in one line."""
    where = record.get("server") or f"Ollama {record.get('ollama_version')}"
    limit = record.get("max_output")
    return (f"{record['name']} on {where}, context {record['context']:,}, "
            + (f"at most {limit:,} tokens a reply" if limit else "no output limit"))  # fmt: skip
