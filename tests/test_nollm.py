import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from agentic_ml.baselines import nollm
from agentic_ml.tools.toolbox import ToolBox


def training_split(rows: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=rows), "b": rng.normal(size=rows)})
    return x.assign(__target__=np.where(x["a"] + rng.normal(size=rows) > 0, "yes", "no"))


def trace(out: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]


def test_the_no_llm_baseline_runs_the_protocol_in_order_and_spends_its_budget(
    tmp_path: Path,
) -> None:
    tools = ToolBox(training_split(), seed=0, threads=1, out=tmp_path, trials=20)

    result = nollm.run(tools)

    calls = [c["tool"] for c in trace(tmp_path)]
    assert calls[:7] == [
        "describe_task", "profile", "audit", "record_audit", "baseline", "set_features",
        "commit_features",
    ]  # fmt: skip
    assert calls[7:12] == ["evaluate"] * len(nollm.LEARNERS)
    assert calls[-2:] == ["tune", "finish"]
    assert json.loads((tmp_path / "estimate.json").read_text())["estimate"] == result["estimate"]
    assert result["trials_left"] == 0  # every configuration of the budget was used


def test_a_learner_at_the_trial_cap_hands_over_to_the_next_by_default_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(nollm, "MAX_TRIALS", 2)
    tools = ToolBox(training_split(200), seed=0, threads=1, out=tmp_path, trials=11)

    nollm.run(tools)

    calls = trace(tmp_path)
    defaults = {c["arguments"]["learner"]: c["result"]["cv_mean"] for c in calls[7:12]}
    tuned = [c for c in calls if c["tool"] == "tune"]
    order = sorted(defaults, key=lambda k: -defaults[k])
    assert [c["arguments"]["learner"] for c in tuned] == order[: len(tuned)]
    # nollm.v4 drops `a`, which the evidence supports: 11 = 1 + 5 + 5
    assert [c["arguments"]["max_trials"] for c in tuned] == [2, 2, 1]
    assert tuned[-1]["result"]["trials_left"] == 0
    assert calls[-1]["tool"] == "finish"
