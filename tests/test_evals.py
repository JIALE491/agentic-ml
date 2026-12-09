"""The regression gate (docs/evals.md): which checks a change must pass, by a
fixed table that docs/evals.md shows and the conventions name."""

import os
import subprocess
from pathlib import Path

import pytest

from agentic_ml.harness import versions
from agentic_ml.paths import REPO_ROOT
from agentic_ml.platform import evals

BASE = ["lint", "unit", "quick", "names"]


def test_docs_evals_shows_the_table_the_code_uses() -> None:
    assert evals.table_markdown() in (REPO_ROOT / "docs" / "evals.md").read_text()


def test_every_row_names_checks_that_exist() -> None:
    for row in evals.TABLE:
        assert set(row.checks) <= set(evals.CHECKS), row.changed


def test_the_conventions_point_to_the_table() -> None:
    assert "evals.md" in (REPO_ROOT / "docs" / "conventions.md").read_text()


@pytest.mark.parametrize(
    ("path", "needed", "not_needed"),
    [
        ("docs/README.md", BASE, ["docker", "ci-replays"]),
        ("src/agentic_ml/api.py", [*BASE, "docker"], ["ci-replays", "freeze-note"]),
        ("src/agentic_ml/platform/evals.py", ["docker"], ["ci-replays", "freeze-note"]),
        ("src/agentic_ml/agents/loop.py",
         ["new-version", "v1-replays", "v2-replays", "ci-replays", "freeze-note"], []),
        ("src/agentic_ml/core/run_record.py", ["ci-replays"], ["new-version"]),
        ("src/agentic_ml/sandbox/docker.py", ["ci-replays", "v2-replays", "freeze-note"],
         ["new-version"]),
        ("src/agentic_ml/team/roles/auditor.md",
         ["new-version", "dev-leak-suite", "injection-cases", "pair-rehearsal", "freeze-note"],
         ["v1-replays"]),
        ("src/agentic_ml/agents/roles/v1.md", ["new-version", "dev-leak-suite", "v1-replays"],
         ["injection-cases"]),
        ("src/agentic_ml/agents/systems.py", ["model-check"], []),
        ("src/agentic_ml/evaluation/criteria.py", ["freeze-note"], ["ci-replays"]),
        ("uv.lock", ["image", "ci-replays", "freeze-note"], ["docker"]),
        ("data/runs/v2-31-s0-a1/record.json", ["verify-audit"], ["docker"]),
    ],
)  # fmt: skip
def test_a_change_needs_the_checks_of_every_row_it_matches(
    path: str, needed: list[str], not_needed: list[str]
) -> None:
    found = evals.required([path])
    assert set(needed) <= set(found) and not set(not_needed) & set(found), found
    assert found[: len(BASE)] == BASE  # in the order to run them


def test_every_file_of_v1s_code_needs_a_new_version_and_both_systems_replays() -> None:
    for name in versions.v1_code():
        found = evals.required([f"src/agentic_ml/{name}"])
        assert {"new-version", "v1-replays", "v2-replays"} <= set(found), name


def test_the_script_reads_the_paths_a_commit_changed(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                       cwd=tmp_path, check=True, capture_output=True)  # fmt: skip

    git("init", "-q")
    (tmp_path / "README.md").write_text("a\n")
    git("add", "-A")
    git("commit", "-q", "-m", "one")
    (tmp_path / "src" / "agentic_ml" / "agents").mkdir(parents=True)
    (tmp_path / "src" / "agentic_ml" / "agents" / "loop.py").write_text("b\n")
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"} | {"UV_NO_SYNC": "1"}
    script = str(REPO_ROOT / "scripts" / "which-evals.sh")
    working = subprocess.run(["zsh", script], cwd=tmp_path, env=env, capture_output=True,
                             text=True, check=True)  # fmt: skip
    assert "v1-replays:" in working.stdout
    git("add", "-A")
    git("commit", "-q", "-m", "two")
    committed = subprocess.run(["zsh", script, "HEAD~1"], cwd=tmp_path, env=env,
                               capture_output=True, text=True, check=True)  # fmt: skip
    assert "v1-replays:" in committed.stdout
    assert subprocess.run(["zsh", script, "no-such-ref"], cwd=tmp_path, env=env,
                          capture_output=True).returncode == 1  # fmt: skip


def test_the_auditors_injection_cases_name_both_sets() -> None:
    """Both sets are the auditor's regression suite, each counted apart."""
    text = evals.CHECKS["injection-cases"]
    assert "both sets" in text and "FOLDER 1" in text and "FOLDER 2" in text
    auditor = next(r for r in evals.TABLE if "injection-cases" in r.checks)
    assert "pair-rehearsal" in auditor.checks
