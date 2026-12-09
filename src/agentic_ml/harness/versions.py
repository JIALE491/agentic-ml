"""v1's versions and the names runs are recorded under (0111).

A version is v1's model with v1's code: its prompt, the agent loop, the model's client, the tools
and what they compute. Changing either makes a new version, recorded in
registry/v1-versions.json, so its runs never mix with an older version's, which stay on record. A
test checks that the code is the current version's. The other systems' versions are numbered
here too, and v1's ablations are named after the version they switch off one thing in.

One function names a version, `name`, so every reader writes the same names.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentic_ml.agents import systems
from agentic_ml.paths import V1_VERSIONS
from agentic_ml.sandbox import docker

# A system whose behaviour changed runs under a new name, so its runs never mix with the old
# version's, which stay on record. Version 3 of the
# no-LLM baseline and FLAML run on the work budget.
VERSIONS = {"nollm": 5, "flaml": 3}  # nollm.v5 finishes with the default


V1_CODE = ("agents", "tools", "core", "sandbox/jobs/tool_server.py", "harness/agents.py")


NOT_V1 = ("core/run_record.py",)  # the run record


class WrongVersion(RuntimeError):
    """v1's model isn't its current version's, so its runs would go under the wrong name."""


def v1_version(path: Path | None = None) -> dict[str, Any]:
    """v1's current version: the last one recorded."""
    version: dict[str, Any] = json.loads((path or V1_VERSIONS).read_text())["versions"][-1]
    return version


def v1_code(package: Path = docker.PACKAGE) -> dict[str, str]:
    """v1's code: each file's path in the package, with its text."""
    found = {}
    for part in V1_CODE:
        base = package / part
        for path in [base] if base.is_file() else base.rglob("*"):
            name = str(path.relative_to(package))
            if path.suffix in (".py", ".md") and "__pycache__" not in name and name not in NOT_V1:
                found[name] = path.read_text()
    return found


def v1_code_digest(code: Mapping[str, str] | None = None) -> str:
    """A digest of v1's code, by path then text."""
    digest = hashlib.sha256()
    for name, text in sorted((v1_code() if code is None else code).items()):
        digest.update(f"{name}\0{text}\0".encode())
    return digest.hexdigest()


def versioned(system: str) -> str:
    """The name a system's runs are recorded under: `nollm.v3` for version 3. v1's is its
    current version's, and its model must be that version's."""
    if system == "v1":
        current = v1_version()
        model = systems.agent("v1").model
        if model.name != current["model"]:
            raise WrongVersion(
                f"v1's model is {model.name}, but its version {current['version']} is "
                f"{current['model']}: record a new version (docs/adr/0075)"
            )
        version = int(current["version"])
    else:
        version = VERSIONS.get(system, 1)
    return named(system, version)


# v1's ablations: the frozen v1 with one switch off, recorded as
# `v1.v12.no-feedback`, so their runs never mix with v1's. The memory ablation comes with
# memory.
ABLATIONS = {"no-feedback": {"feedback": False}}


def ablation_of(system: str) -> str | None:
    """The ablation a recorded system name is, `no-feedback` for `v1.v12.no-feedback`, else
    None."""
    tail = system.rpartition(".")[2]
    return tail if system.startswith("v1.") and tail in ABLATIONS else None


def switches(system: str) -> dict[str, bool]:
    """The switches a recorded system runs with: all on but its ablation's."""
    ablation = ablation_of(system)
    return {"feedback": True} | (ABLATIONS[ablation] if ablation else {})


def run_name(system: str, ablation: str | None = None) -> str:
    """The name a run is recorded under, with its ablation, if any."""
    if ablation is None:
        return versioned(system)
    if system != "v1" or ablation not in ABLATIONS:
        raise ValueError(f"there is no ablation {ablation!r} of {system}; the ablations are "
                         f"{', '.join(ABLATIONS)} of v1 (docs/adr/0108)")  # fmt: skip
    return f"{versioned(system)}.{ablation}"


def named(system: str, number: int) -> str:
    """The name a system's runs are recorded under at a version: `nollm.v3` for version 3,
    and the system's own name for version 1."""
    return system if int(number) == 1 else f"{system}.v{number}"


def name(version: Mapping[str, Any]) -> str:
    """The name a v1 version's runs are recorded under, from its entry in the versions file."""
    return named("v1", int(version["version"]))
