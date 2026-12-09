"""Every refused call says what was wrong and gives a call the tools accept now, built only from
the caller's own choices."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentic_ml.tools.toolbox import ToolBox


def toolbox(out: Path, trials: int = 200) -> ToolBox:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300),
                      "colour": pd.Categorical(rng.choice(["red", "blue"], size=300))})  # fmt: skip
    train = x.assign(__target__=np.where(x["a"] + rng.normal(size=300) > 0, "yes", "no"))
    return ToolBox(train, seed=0, threads=1, out=out, trials=trials)


def ready(tools: ToolBox) -> None:
    for name, arguments in (
        ("audit", {}),
        (
            "record_audit",
            {"flagged": [], "kept": [{"column": "a", "reason": "lead_alone: real"}]},
        ),
        ("baseline", {}),
    ):
        assert "error" not in tools.call(name, arguments)


def refused(tools: ToolBox, name: str, arguments: dict[str, Any], says: str) -> dict[str, Any]:
    result = tools.call(name, arguments)
    assert says in result["error"], result["error"]
    return result


def accepted(tools: ToolBox, valid: dict[str, Any]) -> dict[str, Any]:
    result = tools.call(valid["name"], valid["arguments"])
    assert "error" not in result, result
    return result


def columns_in(value: Any) -> set[str]:
    text = json.dumps(value)
    return {c for c in ("a", "b", "colour") if f'"{c}"' in text}


def test_an_unknown_tool_points_to_the_next_step(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    result = refused(tools, "train_model", {}, "there is no tool 'train_model'")
    assert result["valid_call"] == {"name": "audit", "arguments": {}}
    accepted(tools, result["valid_call"])


def test_before_the_decisions_the_valid_call_shows_the_audit_again_not_a_decision(
    tmp_path: Path,
) -> None:
    tools = toolbox(tmp_path)
    tools.call("audit")
    result = refused(tools, "baseline", {}, "record the audit decisions first")
    assert result["valid_call"] == {"name": "audit", "arguments": {}}

    typo = refused(tools, "record_audit", {"flagged": [{"column": "A", "reason": "x"}]},
                   "there is no column 'A'; the closest is a")  # fmt: skip
    assert typo["valid_call"] == {"name": "audit", "arguments": {}}  # never flags 'a' for it


def test_a_mended_audit_keeps_only_the_callers_valid_flags(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    tools.descriptions = {"b": "Recorded after the outcome."}  # its evidence
    tools.call("audit")
    flagged = [{"column": "b", "reason": "after the outcome"}, {"column": "z", "reason": "?"}]
    keep = [{"column": "a", "reason": "lead_alone: real"}]
    result = refused(
        tools, "record_audit", {"flagged": flagged, "kept": keep}, "there is no column 'z'"
    )
    assert result["valid_call"]["arguments"] == {"flagged": [flagged[0]]}
    assert accepted(tools, result["valid_call"])["flagged"] == ["a", "b"]  # `a` by the tools


def test_a_mended_feature_set_adds_nothing_the_caller_did_not_choose(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    ready(tools)
    asked = {"drop": ["colour", "nope"], "add": [{"kind": "difference", "columns": ["a"]}]}
    result = refused(tools, "set_features", asked, "there is no column 'nope' to drop")
    valid = result["valid_call"]
    assert valid == {"name": "set_features", "arguments": {"drop": ["colour"], "add": []}}
    assert columns_in(valid) <= columns_in(asked)
    accepted(tools, valid)

    form = refused(tools, "set_features", {"drop": [], "add": asked["add"]}, "takes 2 columns")
    assert '"columns": ["a", "<another numeric column>"]' in form["error"]


def test_parameters_out_of_bounds_move_to_the_nearest_allowed_value(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    ready(tools)
    asked = {"learner": "lgbm", "params": {"num_leaves": 5000, "n_jobs": 8}}
    result = refused(tools, "evaluate", asked, "no parameter 'n_jobs'")
    valid = result["valid_call"]
    assert valid == {"name": "evaluate", "arguments": {"learner": "lgbm",
                                                     "params": {"num_leaves": 1024}}}  # fmt: skip
    accepted(tools, valid)


def test_finish_points_to_commit_and_then_to_an_evaluated_configuration(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    ready(tools)
    early = refused(tools, "finish", {"learner": "lgbm"}, "commit the feature set first")
    assert early["valid_call"] == {"name": "commit_features", "arguments": {}}
    accepted(tools, early["valid_call"])

    result = refused(tools, "finish", {"config_id": "c9"}, "there is no configuration")
    assert result["valid_call"] == {"name": "finish", "arguments": {}}
    assert accepted(tools, result["valid_call"])["estimate"] > 0.5
    assert "valid_call" not in tools.call("profile")  # after finish there is nothing left to call


def test_no_valid_call_is_offered_when_nothing_can_reach_finish(tmp_path: Path) -> None:
    tools = toolbox(tmp_path, trials=0)  # no configuration can be scored, not even the baseline
    for name, arguments in (
        ("audit", {}),
        (
            "record_audit",
            {"flagged": [], "kept": [{"column": "a", "reason": "lead_alone: real"}]},
        ),
    ):
        assert "error" not in tools.call(name, arguments)
    result = refused(tools, "baseline", {}, "no configurations are left")
    assert "valid_call" not in result
