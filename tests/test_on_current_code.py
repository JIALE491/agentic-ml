"""A replay on another v1 version's code: v1's code is this
version's, and the lockfile is the image's only when the sandbox's requirements at the run's
commit are the image's, byte for byte with their hashes."""

import hashlib
import json
import subprocess
from pathlib import Path

from agentic_ml.core.run_record import RunRecord
from agentic_ml.harness import criteria_run, replay, steps
from agentic_ml.paths import REPO_ROOT

RECIPE: dict[str, str | None] = {"v1_code": "old", "lockfile": "run-lock", "base": "b"}
IMAGE = {"v1_code": "new", "lockfile": "image-lock", "base": "b", "commit": "c"}


def record() -> RunRecord:
    return RunRecord.load(next((REPO_ROOT / "data" / "runs").glob("v2-*/record.json")))


def test_the_lockfile_is_the_images_only_with_the_same_sandbox_requirements() -> None:
    same = replay.on_current_code(record(), RECIPE, "new", IMAGE, lambda c: "pkgs", "pkgs")
    assert same == ({"v1_code": "new", "lockfile": "image-lock", "base": "b"},
                    same[1])  # fmt: skip
    assert same[1] is not None and "requirements" in same[1]
    other = replay.on_current_code(record(), RECIPE, "new", IMAGE, lambda c: "other", "pkgs")
    assert other == ({"v1_code": "new", "lockfile": "run-lock", "base": "b"}, None)
    unknown = replay.on_current_code(record(), RECIPE, "new", IMAGE, lambda c: None, "pkgs")
    assert unknown[0]["lockfile"] == "run-lock"
    # and the image must still pass the usual checks: the base is the run's
    assert replay.accepts(same[0], {**IMAGE, "base": "another"}, "new")


def test_every_recorded_runs_commit_has_the_sandbox_requirements_of_this_checkout() -> None:
    now = steps.sandbox_requirements()
    assert now and "--hash=sha256:" in now and not now.startswith("#")
    commits = set()
    for path in sorted((REPO_ROOT / "data" / "runs").glob("*/record.json")):
        r = RunRecord.load(path)
        if r.system in ("v1.v11", "v1.v13", "v2") and r.git_commit:
            commits.add(r.git_commit.removesuffix("-dirty"))
    assert commits
    for commit in sorted(commits):
        assert steps.sandbox_requirements_at(commit) == steps.sandbox_requirements_digest(), commit


def test_every_commit_a_run_record_names_is_in_the_table() -> None:
    named = set()
    for path in (REPO_ROOT / "data").rglob("record.json"):
        commit = json.loads(path.read_text()).get("git_commit")
        if commit:
            named.add(commit.removesuffix("-dirty"))
    assert named
    for commit in sorted(named):
        assert steps.lockfile_at(commit) is not None, commit
        assert steps.sandbox_requirements_at(commit) is not None, commit
        assert criteria_run.sandbox_limits_at(commit) is not None, commit


def test_a_commit_the_table_doesnt_list_has_no_digest() -> None:
    assert steps.lockfile_at("0" * 40) is None
    assert steps.sandbox_requirements_at("0" * 40) is None


def test_the_header_is_left_out(tmp_path: Path) -> None:
    text = "# written by uv\n#    uv export ...\nflaml==2.8.0 \\\n    --hash=sha256:ab\n"
    assert steps._packages(text) == "flaml==2.8.0 \\\n    --hash=sha256:ab\n"


def test_a_commit_in_this_repository_is_read_from_git() -> None:
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=REPO_ROOT).stdout.strip()  # fmt: skip
    assert (
        steps.lockfile_at(head) == hashlib.sha256((REPO_ROOT / "uv.lock").read_bytes()).hexdigest()
    )
    assert steps.sandbox_requirements_at(head) == steps.sandbox_requirements_digest()
    assert criteria_run.sandbox_limits_at(head) is not None
