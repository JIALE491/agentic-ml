"""The steps several commands share (docs/conventions.md): pausing between runs, checking the
model server against what was measured, the leak cases and agent checks on record, restoring a
split, and the exit codes a step returns.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentic_ml.agents import ollama
from agentic_ml.agents.systems import (
    ModelSettings,
    memory_mode,
    model_record,
)
from agentic_ml.data import registry, split
from agentic_ml.evaluation import (
    model_pick,
)
from agentic_ml.harness.runner import (
    PAUSE_FILE,
    Harness,
)
from agentic_ml.paths import (
    REPO_ROOT,
)


def restore_split(entry: dict[str, Any], manifest: dict[int, Any], root: Path) -> None:
    """A sealed split whose files are missing comes back from OpenML, byte for byte, or not at
    all; then every file is checked."""
    did = entry["did"]
    if split.missing(manifest[did], root):
        features, labels = split.load_openml(did, entry["target"], root / "openml-cache")
        restored = split.restore(manifest[did], features, labels, root)
        print(f"restored {entry['name']}: {', '.join(restored)}, as sealed")
    split.verify(manifest[did], root)


def restore_train(entry: dict[str, Any], manifest: dict[int, Any], root: Path) -> None:
    """A sealed split's training file, from OpenML, byte for byte, and never its test files:
    what a benchmark replay needs."""
    did = entry["did"]
    if "train" in split.missing(manifest[did], root):
        features, labels = split.load_openml(did, entry["target"], root / "openml-cache")
        split.restore(manifest[did], features, labels, root, only=("train",))
        print(f"restored {entry['name']}: train, as sealed")
    split.verify(manifest[did], root, only=("train",))


RECORDED_COMMITS = REPO_ROOT / "docker" / "recorded-commits.json"


def recorded(kind: str, commit: str) -> str | None:
    """What `docker/recorded-commits.json` records of `kind` at a commit a run record names, or
    None for a commit it doesn't list. The repository's history starts at its first commit, so
    the runs recorded before it are read from this table instead of from git."""
    table = json.loads(RECORDED_COMMITS.read_text())
    found = table[kind].get(commit)
    return str(found) if found is not None else None


def shown_at(commit: str, path: str) -> bytes | None:
    """A file's bytes at a commit in this repository's history, or None if git can't show it."""
    done = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True,
                          cwd=REPO_ROOT)  # fmt: skip
    return done.stdout if done.returncode == 0 else None


def lockfile_at(commit: str) -> str | None:
    """The SHA-256 of uv.lock at a commit: from the table, else from git, else None."""
    found = recorded("lockfile", commit)
    if found is not None:
        return found
    shown = shown_at(commit, "uv.lock")
    return hashlib.sha256(shown).hexdigest() if shown is not None else None


SANDBOX_REQUIREMENTS = "docker/requirements-sandbox.txt"  # what the image installs, hashes included


def _packages(text: str) -> str:
    """The requirements without uv's header, which names the command that wrote them."""
    return "".join(line for line in text.splitlines(keepends=True) if not line.startswith("#"))


def sandbox_requirements_at(commit: str) -> str | None:
    """The SHA-256 of the sandbox's requirements at a commit, without their header: from the
    table, else from git, else None."""
    found = recorded("requirements", commit)
    if found is not None:
        return found
    shown = shown_at(commit, SANDBOX_REQUIREMENTS)
    if shown is None:
        return None
    return hashlib.sha256(_packages(shown.decode()).encode()).hexdigest()


def sandbox_requirements() -> str:
    """The sandbox's requirements in this checkout, which the image here was built from."""
    return _packages((REPO_ROOT / SANDBOX_REQUIREMENTS).read_text())


def sandbox_requirements_digest() -> str:
    """The SHA-256 of the sandbox's requirements in this checkout, without their header."""
    return hashlib.sha256(sandbox_requirements().encode()).hexdigest()


def served_as_recorded() -> None:
    """Refuse to start v1's run, case or probe unless Ollama and v1's model are the ones its
    record names."""
    record = model_record()
    ollama.check_served(record.name, str(record.ollama_version), str(record.model_digest))


def roles() -> dict[int, str]:
    return {d["did"]: d["role"] for d in registry.load_datasets()}


PAUSED = 4  # the exit code of a batch that stopped for a pause request


# Exit codes of a step that did its job, for the batch script. Any other code
# but 0 means it couldn't.
RECORDED = 2  # it recorded a negative result: a failed run, a replay that didn't match, ...


RUNS_AGAIN = 3  # a run stopped for the harness, and runs again once


# A command given wrong arguments. argparse's own code is 2, which a batch reads as RECORDED, so
# the CLI's parser exits with this instead.
USAGE = 64


def paused(harness: Harness) -> bool:
    if harness.pause_requested():
        print(f"paused: {harness.root / PAUSE_FILE} is there; remove it to go on", flush=True)
        return True
    return False


def scored_checks(root: Path) -> set[str]:
    """The checks the vault scored: each is one submission, like a run's."""
    summaries = (json.loads(p.read_text()) for p in (root / "checks").glob("*/summary.json"))
    return {s["check_id"] for s in summaries if s.get("test_roc_auc") is not None}


def check_tries(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Every model check under the current rules, in the mode the memory test
    chose, oldest first, with the ones that run again. A model whose verdict
    carries over counts its checks under the rules it had."""
    mode, found = memory_mode(), []
    for path in sorted((root / "checks").glob("agent-*/summary.json")):
        summary = json.loads(path.read_text())
        rules = summary.get("check_rules")  # none: the first checks, before there were rules
        carried = model_pick.CARRIED_OVER.get(summary["model"]["name"])
        current = rules == model_pick.CHECK_RULES and summary.get("memory_mode") == mode
        if (
            (current or (carried is not None and rules == carried))
            and summary["seed"] == model_pick.CHECK_SEED
            and summary["dataset"] in model_pick.CHECK_DATASETS
            and summary["model"]["name"] in model_pick.CANDIDATES
            and summary["model"]["context"] == ModelSettings.context
        ):
            found.append((path.parent, summary))
    return found


def stopped(summary: Mapping[str, Any]) -> bool:
    """Whether a check stopped for the harness: Docker failed, or a hang."""
    return bool(summary["harness_stop"] or summary["harness_failed"])


def leak_case_summaries(root: Path) -> list[dict[str, Any]]:
    """Every leak case's summary, oldest first."""
    return [json.loads(p.read_text()) for p in sorted((root / "leaks").glob("*/summary.json"))]


def case_key(summary: Mapping[str, Any]) -> tuple[str, int, str, str]:
    return summary["system"], summary["dataset"], summary["kind"], summary["role"]


def measured_as(root: Path, name: str) -> tuple[str, str]:
    """The Ollama version and digest a model was measured with: v1's from its record, another's
    from its latest check."""
    record = model_record()
    if record.name == name:
        return str(record.ollama_version), str(record.model_digest)
    checks = [s for _, s in check_tries(root) if s["model"]["name"] == name]
    if not checks:
        raise ollama.ModelChanged(f"{name} has no record or check to run against")
    return str(checks[-1]["ollama_version"]), str(checks[-1]["model_digest"])
