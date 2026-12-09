"""The freeze's clone check reads the last clone test's rebuild, including the
rebuild of the runs a version took, on its code."""

import json
from pathlib import Path

import pytest

from agentic_ml.harness import checks, freeze


def kept(root: Path, name: str, passed: bool) -> None:
    folder = root / "rebuilds" / name
    folder.mkdir(parents=True)
    n = 24 if passed else 23
    (folder / "summary.json").write_text(
        json.dumps(
            {"runs": 24, "passed": n, "exact": n, "table_same": True, "image": {"commit": "abc"}}
        )
    )
    (folder / "digests.json").write_text(json.dumps({"v1": "d"}))


def test_a_version_that_took_runs_is_checked_on_their_rebuild_on_its_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(freeze, "CHECKS", tmp_path / "freeze-checks.json")
    kept(tmp_path, "v1.v13-20261120-131602", passed=False)  # older, by its stamp
    kept(tmp_path, "on-v1.v13-v1.v11-20261126-210000", passed=True)
    kept(tmp_path, "on-v1.v12-v1.v11-20261127-000000", passed=False)  # another version's
    assert checks.clone_check(tmp_path, "v1.v13", rehearsal=False) == 0
    entry = json.loads((tmp_path / "freeze-checks.json").read_text())["measurements"][-1]
    assert (entry["id"], entry["passed"]) == ("on-v1.v13-v1.v11-20261126-210000", True)


def test_no_kept_rebuild_is_no_clone_check(tmp_path: Path) -> None:
    assert checks.clone_check(tmp_path, "v1.v13", rehearsal=False) == 1
