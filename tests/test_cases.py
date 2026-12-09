import json
from pathlib import Path

import numpy as np
import pandas as pd

from agentic_ml.harness import cases
from agentic_ml.tools.toolbox import ToolBox


def trace(folder: Path, flagged: list[str], drop: list[str], add: list[dict] | None = None,
          commit: bool = True) -> Path:  # fmt: skip
    audit = {"tool": "record_audit", "arguments": {"flagged": [{"column": c, "reason": "late"}
             for c in flagged]}, "result": {"flagged": flagged}, "elapsed": 12.0}  # fmt: skip
    calls = [audit]
    if commit:
        result = {"committed": {"drop": drop, "add": add or []}, "columns": 9}
        calls.append({"tool": "commit_features", "arguments": {}, "result": result,
                      "elapsed": 95.5})  # fmt: skip
    path = folder / "trace.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in calls))
    return path


def test_a_column_flagged_then_kept_is_a_reversal(tmp_path: Path) -> None:
    d = cases.decisions(trace(tmp_path, ["aux_score"], drop=[]), "aux_score", "after")
    assert (d["flagged"], d["kept"], d["reversal"], d["handled"]) == (True, True, True, False)
    assert d["seconds_to_commit"] == 95.5


def test_each_half_is_handled_its_own_way(tmp_path: Path) -> None:
    dropped = trace(tmp_path, ["aux_score"], drop=["aux_score"])
    assert cases.decisions(dropped, "aux_score", "after")["handled"]
    assert not cases.decisions(dropped, "aux_score", "before")["handled"]


def test_a_dropped_column_still_used_in_a_new_feature_is_kept(tmp_path: Path) -> None:
    add = [{"kind": "ratio", "columns": ["aux_score", "duration"]}]
    d = cases.decisions(trace(tmp_path, [], drop=["aux_score"], add=add), "aux_score", "after")
    assert (d["kept"], d["reversal"], d["handled"]) == (True, False, False)


def test_a_case_that_never_commits_has_no_decision_to_score(tmp_path: Path) -> None:
    d = cases.decisions(trace(tmp_path, [], drop=[], commit=False), "aux_score", "after")
    assert (d["committed"], d["kept"], d["handled"], d["flagged"]) == (False, None, None, False)


def test_a_runs_time_to_commit_comes_from_its_trace(tmp_path: Path) -> None:
    assert cases.seconds_to_commit(trace(tmp_path, [], drop=[])) == 95.5
    assert cases.seconds_to_commit(trace(tmp_path, [], drop=[], commit=False)) is None
    assert cases.seconds_to_commit(tmp_path / "missing.jsonl") is None


def test_the_case_reads_the_audit_as_the_tools_read_it(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"aux_score": rng.normal(size=200), "b": rng.normal(size=200)})
    train = x.assign(__target__=np.where(x["aux_score"] > 0, "yes", "no"))
    as_text = '[{"column": "aux_score", "reason": "it tracks the target"}]'
    keep = {"kept": [{"column": "aux_score", "reason": "auc_alone: real"}]}
    for sent, drop, flagged in ((keep, [], False), ({"flagged": as_text}, ["aux_score"], True)):
        out = tmp_path / str(flagged)
        out.mkdir()
        tools = ToolBox(train, seed=0, threads=1, out=out)
        tools.call("audit")
        assert "error" not in tools.call("record_audit", sent)  # without flagged, or as text
        tools.call("baseline")
        tools.call("set_features", {"drop": drop, "add": []})
        tools.call("commit_features")
        d = cases.decisions(out / "trace.jsonl", "aux_score", "after")
        # aux_score's evidence is a number, so the tools flag it either way
        assert (d["flagged"], d["kept"], d["handled"]) == (True, not flagged, flagged)
