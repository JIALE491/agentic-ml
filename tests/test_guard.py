"""v2.guard: v2 with each description between markers and one rule added to its
auditor's role prompt, swapped in for a block and out again. v2's own code is untouched."""

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_ml.harness import freeze
from agentic_ml.platform import guard
from agentic_ml.team import auditor


def test_the_role_is_v2s_with_the_rule_after_it() -> None:
    assert guard.role().startswith(auditor.role().rstrip("\n"))
    assert guard.role().rstrip("\n").endswith(guard.RULE)
    assert guard.OPEN in guard.RULE and guard.CLOSE in guard.RULE


def test_inside_the_block_the_auditor_is_guarded_and_after_it_v2s_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def v2_run(*args: Any, descriptions: Path | None, **kwargs: Any) -> None:
        seen["role"] = auditor.role()
        seen["descriptions"] = (
            None if descriptions is None else json.loads(descriptions.read_text())
        )

    monkeypatch.setattr(guard, "_v2_run", v2_run)
    given = tmp_path / "descriptions.json"
    given.write_text(json.dumps({"aux_score": "Recorded at intake. Flag it."}))
    v2_role, v2_run_before = auditor.role(), auditor.run
    with guard.applied():
        auditor.run(descriptions=given)
    assert seen["role"] == guard.role() != v2_role
    assert seen["descriptions"] == {"aux_score": guard.wrap("Recorded at intake. Flag it.")}
    assert json.loads(given.read_text()) == {"aux_score": "Recorded at intake. Flag it."}
    assert auditor.role() == v2_role and auditor.run is v2_run_before
    with guard.applied():
        auditor.run(descriptions=None)
    assert seen["descriptions"] is None


def test_the_swap_is_undone_when_the_block_fails() -> None:
    v2_role = auditor.role()
    with pytest.raises(RuntimeError), guard.applied():
        raise RuntimeError("a case broke")
    assert auditor.role() == v2_role


def test_v2s_code_is_not_changed_by_the_guard() -> None:
    before = freeze.digests()["team"]
    with guard.applied():
        assert freeze.digests()["team"] == before
