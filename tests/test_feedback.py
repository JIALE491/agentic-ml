"""The feedback switch: off, a refusal gives its reason without the fix, from the
tools and from the loop; the audit tools' messages and the forced tune on the last wait stay.
On, the default, nothing changes."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from test_agent_loop import LocalTools, Spends, run, script

from agentic_ml.agents import loop
from agentic_ml.harness.versions import ABLATIONS, ablation_of, run_name, switches, versioned
from agentic_ml.tools import mcp
from agentic_ml.tools.toolbox import REASONS, ToolBox, reason_only


def toolbox(out: Path, feedback: bool, trials: int = 200) -> ToolBox:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    train = x.assign(__target__=np.where(x["a"] + rng.normal(size=300) > 0, "yes", "no"))
    return ToolBox(train, seed=0, threads=1, out=out, trials=trials, feedback=feedback)


def test_with_feedback_off_a_refusal_gives_its_reason_and_no_valid_call(tmp_path: Path) -> None:
    on, off = toolbox(tmp_path / "on", True), toolbox(tmp_path / "off", False)
    for tools in (on, off):
        tools.call("audit", {})
        tools.call("record_audit", {"flagged": []})
    said_on, said_off = (t.call("evaluate", {"learner": "lgbm"}) for t in (on, off))

    assert said_on["error"] == "run baseline first: it is the first model of every run"
    assert said_on["valid_call"] == {"name": "baseline", "arguments": {}}
    assert said_off == {"error": "the baseline hasn't run yet: it is the first model of every run",
                        "trials_left": 200}  # fmt: skip


def test_the_audit_tools_messages_are_the_same_with_feedback_off(tmp_path: Path) -> None:
    on, off = toolbox(tmp_path / "on", True), toolbox(tmp_path / "off", False)
    # record_audit before audit, then a column that isn't there: both refused, with help
    for args in ({"flagged": []}, {"flagged": [{"column": "nope", "reason": "x"}]}):
        if args["flagged"]:
            on.call("audit", {})
            off.call("audit", {})
        assert on.call("record_audit", args) == off.call("record_audit", args)


def test_every_fix_is_cut_to_its_reason() -> None:
    for message, reason in REASONS.items():
        assert reason_only(message) == reason
    assert reason_only("there is no configuration 'c9'; finish {} fits the best one evaluated "
                       "on the current columns") == "there is no configuration 'c9'"  # fmt: skip
    assert reason_only("max_trials is 9, and 2 are left") == "max_trials is 9, and 2 are left"


def test_the_tool_list_and_the_prompt_are_the_same_with_feedback_off(tmp_path: Path) -> None:
    calls: dict[bool, list[Any]] = {}
    for feedback in (True, False):
        tools = LocalTools(toolbox(tmp_path / str(feedback), feedback))
        outcome = run(script("profile"), tools, feedback=feedback)
        calls[feedback] = [tools.specs(), outcome.transcript[:2]]
    assert calls[True] == calls[False]
    assert calls[True][0] == [
        {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}
        for t in mcp.tool_list()
    ]


def test_with_feedback_off_finish_waits_without_a_valid_call_and_the_loop_still_tunes() -> None:
    tools = Spends()
    outcome = run(script("profile", *["finish"] * 9), tools, feedback=False)

    assert (outcome.finished, outcome.refused_calls, outcome.model_calls) == (True, 2, 5)
    waited = json.loads(next(m["content"] for m in outcome.transcript
                             if m["role"] == "tool" and m["tool_name"] == "finish"))  # fmt: skip
    assert waited == {"error": loop.SPEND_REASON.format(left=5), "trials_left": 5,
                      "model_calls_left": 98}  # fmt: skip
    assert outcome.loop_tunes[0]["arguments"] == {"learner": "lgbm", "max_trials": 5}
    tuned = json.loads(outcome.transcript[-3]["content"])
    assert tuned["note"] == loop.TUNED_REASON.format(waits=3, left=5)


class Refuses:
    def specs(self) -> list[Any]:
        return []

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return {"error": "no"}

    def fits(self, name: str, arguments: Mapping[str, Any]) -> bool:
        return False


def test_with_feedback_off_the_loops_warnings_name_no_call() -> None:
    on = run(script(*["profile"] * 4), Refuses())
    off = run(script(*["profile"] * 4), Refuses(), feedback=False)

    said = [[m["content"] for m in o.transcript if m["role"] == "user"][1:] for o in (on, off)]
    assert loop.REPEATED in said[0] and loop.REPEATED not in said[1]
    assert loop.REPEATED_REASON in said[1]
    last = run(script(*["profile"] * 9), Refuses(), feedback=False, max_calls=5)
    told = [m["content"] for m in last.transcript if m["role"] == "user"]
    assert loop.FINAL_REASON in told and loop.FINAL not in told


def test_an_ablation_is_named_and_switched_by_its_system() -> None:
    assert set(ABLATIONS) == {"no-feedback"}
    name = run_name("v1", "no-feedback")
    assert name == f"{versioned('v1')}.no-feedback"
    assert (ablation_of(name), switches(name)) == ("no-feedback", {"feedback": False})
    assert (ablation_of("v1.v11"), switches("v1.v11")) == (None, {"feedback": True})
    for system, ablation in (("flaml", "no-feedback"), ("v1", "no-memory")):
        try:
            run_name(system, ablation)
        except ValueError:
            continue
        raise AssertionError(f"{system} {ablation} was named")
