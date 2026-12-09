"""The loop contract with v2.strip's rule applied: every recorded run and pair
case of v2, fed back to the loops as tests/test_loop_contract.py does, with each description the
auditor's tools returned passed through the rule first. If the rule changed one, the auditor's
next request would differ from the recorded one, and the contract would name the case.

This is how v2.strip claims v2's runs: its requests are the recorded ones, here; and
v2's 24 dev runs replay exactly with the rule applied, in the batch (`strip-suite replays`).
"""

import copy
from typing import Any

import pytest
import test_loop_contract as contract

from agentic_ml.platform import strip

CASES = [c for c in contract.contract_cases() if c.v2]
CHANGED: list[str] = []  # every description the rule changed, by case
READ: list[str] = []  # every description the rule read, by case


def stripped(case: str, result: dict[str, Any]) -> dict[str, Any]:
    """An audit result as v2.strip's auditor would get it: each description through the rule."""
    out = copy.deepcopy(result)
    for column in out.get("columns") or []:
        if "description" in column:
            READ.append(case)
            column["description"], removed = strip.strip(column["description"])
            if removed:
                CHANGED.append(f"{case}: {column.get('column')}")
    others = out.get("others") or {}
    for name, text in (others.get("descriptions") or {}).items():
        READ.append(case)
        others["descriptions"][name], removed = strip.strip(text)
        if removed:
            CHANGED.append(f"{case}: {name}")
    return out


class StrippedTools(contract.RecordedTools):
    def call(self, name: str, arguments: Any) -> dict[str, Any]:
        result = super().call(name, arguments)
        return stripped(self.run, result) if name == "audit" else result


def test_the_contract_with_the_rule_has_every_recorded_v2_case() -> None:
    assert len(CASES) == sum(1 for c in contract.contract_cases() if c.v2) > 0


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_the_rule_leaves_every_recorded_request_as_it_was(
    case: contract.Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(contract, "RecordedTools", StrippedTools)
    contract.replay_contract(case)


def _audit_results(case: contract.Case) -> list[dict[str, Any]]:
    trace = case.folder / "auditor" / "train" / "trace.jsonl"
    return [e["result"] for e in contract.lines(trace) if e["tool"] == "audit"]


def test_the_rule_read_every_description_and_changed_none() -> None:
    read_before, changed_before = len(READ), len(CHANGED)
    for case in CASES:
        for result in _audit_results(case):
            stripped(case.name, result)
    read = READ[read_before:]
    pair_cases = {c.name for c in CASES if "pairs" in c.folder.as_posix()}
    assert pair_cases and pair_cases <= set(read)  # each pair case's planted column's
    assert CHANGED[changed_before:] == []


def test_a_rule_that_changed_a_description_would_break_the_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = next(c for c in CASES if "pairs" in c.folder.as_posix())
    monkeypatch.setattr(contract, "RecordedTools", StrippedTools)
    monkeypatch.setattr(strip, "strip", lambda text: (text + " (changed)", [{"sentence": "x"}]))
    with pytest.raises(contract.Broken, match="the request differs"):
        contract.replay_contract(case)
    CHANGED.clear()
