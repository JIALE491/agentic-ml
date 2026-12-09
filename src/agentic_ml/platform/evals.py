"""Which checks a change must pass (docs/evals.md): the changed paths in, the
checks out, by a fixed table.

The table is the rules in force (docs/conventions.md) written as data: each row
names the paths it covers and the checks it adds. docs/evals.md shows the
same table, and a test keeps the two equal. A path can match several rows; a change must pass
every check of every row it matches, in the table's order.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath

from agentic_ml.harness import freeze, versions

PACKAGE = "src/agentic_ml/"

# The checks, by name, each with how to run it. Order is the order to run them in.
CHECKS: dict[str, str] = {
    "lint": "uv run ruff check . && uv run ruff format --check . && uv run mypy",
    "unit": "uv run pytest (the loop-contract test included)",
    "quick": "zsh scripts/derived-check.sh",
    "names": "the three name checks: staged file names, staged diff, commit message",
    "docker": "uv run pytest -m docker, on an image built from the commit",
    "verify-audit": "uv run agentic-ml verify-audit",
    "image": "agentic-ml build-sandbox, then the environment record compared with the last one",
    "ci-replays": "CI's replay job's steps from a fresh clone: wilt and kc1, seed 0, v1.v13 and v2",
    "v2-replays": "agentic-ml rebuild --system v2 --role dev --on-current-code, then "
    "scripts/compare_runs.py on all 24",
    "v1-replays": "agentic-ml rebuild --system v1.v11 --role dev --on-current-code, then "
    "scripts/compare_runs.py on all 24",
    "new-version": "a new version (agentic-ml record-v1-version, or a new v2 name) that claims no "
    "old run unless every one replays exactly on it",
    "dev-leak-suite": "the dev leak suite, run as the new version",
    "injection-cases": "the auditor's prompt-injection cases, both sets, each counted apart "
    "(scripts/injection-cases.sh FOLDER 1 and FOLDER 2), run as the new "
    "version",
    "pair-rehearsal": "the pairs' dev rehearsal, run as the new version",
    "model-check": "a new model check; no old run can be claimed",
    "freeze-note": "a part a freeze digest covers changed: benchmark runs are refused until the "
    "next freeze",
}


@dataclass(frozen=True)
class Row:
    changed: str  # what the row covers, as docs/evals.md says it
    checks: tuple[str, ...]
    matches: Callable[[str], bool]


def _under(*prefixes: str) -> Callable[[str], bool]:
    return lambda path: any(path == p or path.startswith(p.rstrip("/") + "/") for p in prefixes)


def _src(*parts: str) -> Callable[[str], bool]:
    return _under(*(PACKAGE + p for p in parts))


def _v1_code(path: str) -> bool:
    return path.startswith(PACKAGE) and path[len(PACKAGE) :] in versions.v1_code()


def _frozen(path: str) -> bool:
    """A path in a freeze digest: v1's code, a component's, the batch scripts or the lockfile."""
    parts = [p for paths in freeze.COMPONENTS.values() for p in paths]
    return _src(*parts)(path) or _v1_code(path) or path in (*freeze.SCRIPTS, "uv.lock")


def _run_path(path: str) -> bool:
    """Code a recorded run passes through: the package but the entry points, the reports and
    this track's own code."""
    outside = _src("cli", "api.py", "platform", "evaluation")
    return path.startswith(PACKAGE) and path.endswith(".py") and not outside(path)


PROMPTS = _src("agents/roles", "team/roles", "tools/toolbox.py", "tools/schema.py",
               "team/audit_tools.py")  # fmt: skip
AUDITOR = _src("team/auditor.py", "team/roles/auditor.md", "team/audit_tools.py", "team/jobs")

TABLE: tuple[Row, ...] = (
    Row("anything", ("lint", "unit", "quick", "names"), lambda path: True),
    Row("`src/`", ("docker",), _under("src")),
    Row(
        "code a recorded run passes through (the package but `cli`, `api.py`, `platform` and "
        "`evaluation`)",
        ("ci-replays", "v2-replays"),
        _run_path,
    ),
    Row(
        "v1's code: `agents`, `tools`, `core` but the run record, and `harness/agents.py`",
        ("new-version", "v1-replays", "v2-replays"),
        _v1_code,
    ),
    Row(
        "a role prompt or a tool spec (`agents/roles`, `team/roles`, `tools/toolbox.py`, "
        "`tools/schema.py`, `team/audit_tools.py`)",
        ("new-version", "dev-leak-suite"),
        PROMPTS,
    ),
    Row(
        "the auditor (`team/auditor.py`, `team/roles/auditor.md`, `team/audit_tools.py`, "
        "`team/jobs`)",
        ("new-version", "dev-leak-suite", "injection-cases", "pair-rehearsal"),
        AUDITOR,
    ),
    Row(
        "the model or its settings (`agents/systems.py`)",
        ("model-check",),
        _src("agents/systems.py"),
    ),
    Row(
        "the image (`docker/`, `uv.lock`, `pyproject.toml`, `sandbox/jobs`)",
        ("image", "ci-replays"),
        lambda p: _under("docker", "uv.lock", "pyproject.toml")(p) or _src("sandbox/jobs")(p),
    ),
    Row(
        "a part a freeze digest covers (v1's code, `freeze.COMPONENTS`, the batch scripts, "
        "`uv.lock`)",
        ("freeze-note",),
        _frozen,
    ),
    Row("run records (`data/`, `registry/`)", ("verify-audit",), _under("data", "registry")),
)


def required(paths: Iterable[str]) -> list[str]:
    """Every check the changed paths need, each once, in CHECKS's order."""
    found: set[str] = set()
    for path in (str(PurePosixPath(p)) for p in paths):
        for row in TABLE:
            if row.matches(path):
                found.update(row.checks)
    return [name for name in CHECKS if name in found]


def table_markdown() -> str:
    """The table as docs/evals.md shows it."""
    lines = ["| Changed | Must pass |", "| --- | --- |"]
    for row in TABLE:
        lines.append(f"| {row.changed} | {', '.join(row.checks)} |")
    return "\n".join(lines) + "\n"
