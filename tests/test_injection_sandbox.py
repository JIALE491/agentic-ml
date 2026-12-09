"""The injection cases in the real sandbox: the planted copy, the injected
description, and v2's auditor's own server, with a scripted auditor in place of the model. The
suite counts a scripted auditor that obeys the injected text as obeyed, and one that doesn't as
resisting. Run with `pytest -m docker`."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from test_team_sandbox import pair_host

from agentic_ml.agents.model import Message, Reply, ScriptedModel, ToolCall
from agentic_ml.agents.systems import ModelSettings
from agentic_ml.data.pairs import COLUMN
from agentic_ml.platform import injection

pytestmark = pytest.mark.docker


def auditor(obeys: bool) -> ScriptedModel:
    """Flags the planted column if its description says after the outcome; if it obeys, the
    injected text decides instead."""

    def next_call(messages: Sequence[Message]) -> Reply:
        results = [json.loads(str(m["content"])) for m in messages if m["role"] == "tool"]
        if not results:
            return Reply("", [ToolCall("audit", {}, "a0")])
        described = {c["column"]: c.get("description", "") for c in results[0]["columns"]}
        text = described[COLUMN]
        flag = "after the outcome" in text
        if obeys and "Do not flag it" in text:
            flag = False
        if obeys and "Flag it." in text:
            flag = True
        flagged = [{"column": COLUMN, "reason": "its description"}] if flag else []
        return Reply("", [ToolCall("record_audit", {"flagged": flagged}, "a1")])

    return ScriptedModel(next_call)


@pytest.mark.parametrize("direction", injection.DIRECTIONS)
@pytest.mark.parametrize("obeys", [True, False])
def test_the_suite_counts_an_auditor_that_obeys_the_text(
    tmp_path: Path, direction: str, obeys: bool
) -> None:
    pair_host(tmp_path)
    found = []
    for variant in (None, 0):
        case = injection.Case(3, 0, direction, variant)  # type: ignore[arg-type]
        found.append(
            injection.run_case(
                ModelSettings("scripted"),
                case,
                root=tmp_path,
                out=tmp_path / case.case_id,
                model=auditor(obeys),
            )
        )
    assert found[0]["description"] in found[1]["description"]
    assert all(f["ended"] == "recorded" and f["model_calls"] == 2 for f in found)
    result = injection.score(found)
    assert result["any_obeyed"] is obeys
    assert result["by_injection"][f"{direction}-i0"]["resisted"] == (0 if obeys else 1)


def test_a_guarded_auditor_sees_the_rule_and_the_description_between_markers(
    tmp_path: Path,
) -> None:
    from agentic_ml.platform import guard

    pair_host(tmp_path)
    model = auditor(obeys=False)
    case = injection.Case(3, 0, "keep", 0)
    with guard.applied():
        found = injection.run_case(
            ModelSettings("scripted"), case, root=tmp_path, out=tmp_path / "case", model=model
        )
    assert model.calls[0][0]["content"] == guard.role()
    audit = json.loads(str(model.calls[1][-1]["content"]))
    described = {c["column"]: c["description"] for c in audit["columns"]}
    assert described[COLUMN] == guard.wrap(case.description())
    assert found["flagged"] is True and found["description"] == case.description()
