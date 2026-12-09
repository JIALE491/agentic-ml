import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from agentic_ml.core import cv
from agentic_ml.core.cv import cross_validate
from agentic_ml.core.features import FeatureSpec
from agentic_ml.core.learners import LEARNERS, Context
from agentic_ml.harness.replay import LIVE
from agentic_ml.tools import toolbox as tools_module
from agentic_ml.tools.toolbox import ToolBox


def train_frame(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "colour": pd.Categorical(rng.choice(["red", "blue"], size=n)),
        }
    )
    return x.assign(__target__=np.where(x["a"] + rng.normal(size=n) > 0, "yes", "no"))


def toolbox(out: Path, trials: int = 200, seed: int = 0) -> ToolBox:
    out.mkdir(parents=True, exist_ok=True)
    return ToolBox(train_frame(), seed=seed, threads=1, out=out, trials=trials)


def keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in keys(v)}
    return set()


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


def test_models_wait_for_the_audit_decisions_and_then_the_baseline(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    assert (
        "audit first"
        in tools.call(
            "record_audit",
            {"flagged": [], "kept": [{"column": "a", "reason": "lead_alone: real"}]},
        )["error"]
    )
    assert "record_audit" in tools.call("baseline")["error"]
    tools.call("audit")
    tools.call(
        "record_audit",
        {
            "flagged": [{"column": "b", "reason": "looks odd"}],
            "kept": [{"column": "a", "reason": "lead_alone: real"}],
        },
    )
    assert "baseline first" in tools.call("evaluate", {"learner": "logreg"})["error"]
    assert "baseline first" in tools.call("set_features", {"drop": [], "add": []})["error"]
    tools.call("baseline")
    assert (
        "can't change now"
        in tools.call(
            "record_audit",
            {"flagged": [], "kept": [{"column": "a", "reason": "lead_alone: real"}]},
        )["error"]
    )


def test_the_feature_set_is_fixed_once_committed(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    ready(tools)
    assert "commit the feature set" in tools.call("finish", {"learner": "logreg"})["error"]
    tools.call("set_features", {"drop": ["b"], "add": []})
    tools.call("commit_features")
    assert "committed" in tools.call("set_features", {"drop": [], "add": []})["error"]


def finished(out: Path) -> dict[str, Any]:
    report: dict[str, Any] = json.loads((out / "estimate.json").read_text())
    return report


def test_finish_takes_the_best_on_the_current_columns_and_ignores_parameters(
    tmp_path: Path,
) -> None:
    tools = toolbox(tmp_path)
    ready(tools)
    tools.call("commit_features")
    scored = [tools.call("evaluate", {"learner": "logreg", "params": {"C": c}}) for c in (0.01, 1)]
    best = max([tools.call("baseline"), *scored], key=lambda r: r["cv_mean"])

    done = tools.call("finish", {"learner": "xgboost", "params": {"max_depth": 2}})
    report = finished(tmp_path)
    assert done["config_id"] == report["config_id"] == best["config_id"]
    assert report["finish"] == {"by": "default", "ignored": ["learner", "params"],
                                "committed_features": True}  # fmt: skip
    assert "finished" in tools.call("evaluate", {"learner": "logreg"})["error"]


def test_finish_fits_the_configuration_its_id_names(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    ready(tools)
    tools.call("commit_features")
    weak = tools.call("evaluate", {"learner": "logreg", "params": {"C": 0.0001}})
    tools.call("evaluate", {"learner": "logreg", "params": {"C": 1}})

    unknown = tools.call("finish", {"config_id": "c99"})
    assert "there is no configuration 'c99'" in unknown["error"]
    assert unknown["valid_call"] == {"name": "finish", "arguments": {}}
    tools.call("finish", {"config_id": weak["config_id"]})
    report = finished(tmp_path)
    assert (report["config_id"], report["params"]["C"]) == (weak["config_id"], 0.0001)
    assert report["finish"] == {"by": "config_id", "ignored": [], "committed_features": True}


def test_tune_results_carry_ids_that_finish_takes(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    ready(tools)
    tuned = tools.call("tune", {"learner": "lgbm", "max_trials": 3})
    ids = [t["config_id"] for t in tuned["best"]]
    assert len(set(ids)) == len(ids) and "c1" not in ids  # c1 is the baseline
    tools.call("commit_features")
    tools.call("finish", {"config_id": 3})  # a number stands for its ID
    assert finished(tmp_path)["config_id"] == "c3"


def test_finish_on_new_columns_with_nothing_evaluated_names_the_best_by_its_id(
    tmp_path: Path,
) -> None:
    tools = toolbox(tmp_path)
    ready(tools)  # the baseline, c1, on every column
    tools.call("set_features", {"drop": ["b"], "add": []})
    tools.call("commit_features")

    refused = tools.call("finish", {})
    assert "no configuration was evaluated on the current columns" in refused["error"]
    assert refused["valid_call"] == {"name": "finish", "arguments": {"config_id": "c1"}}
    tools.call("finish", refused["valid_call"]["arguments"])
    report = finished(tmp_path)
    assert (report["config_id"], report["features"]["drop"]) == ("c1", [])
    assert report["finish"]["committed_features"] is False  # v1 named it: its own reversal


def test_the_locked_estimate_comes_from_the_fresh_folds(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    ready(tools)
    tools.call("commit_features")
    searched = tools.call("evaluate", {"learner": "logreg", "params": {"C": 0.5}})
    done = tools.call("finish", {"config_id": searched["config_id"]})

    ctx = Context(len(tools.x), 2, 3, seed=0, threads=1)
    fresh = cross_validate(
        lambda: LEARNERS["logreg"].pipeline({"C": 0.5}, FeatureSpec(), ctx),
        tools.x,
        tools.y,
        tools.final_folds,
        tools.scorer,
    )
    assert done["estimate"] == round(fresh.mean, 6)
    assert done["search_cv"] == searched["cv_mean"] != done["estimate"]
    assert json.loads((tmp_path / "estimate.json").read_text())["estimate"] == done["estimate"]
    model = joblib.load(tmp_path / "model.joblib")
    assert list(model.classes_) == ["no", "yes"]
    assert model.predict_proba(tools.x).shape == (len(tools.x), 2)


def test_every_call_is_traced_with_its_result(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    tools.call("profile")
    tools.call("nonsense")
    tools.call("evaluate", {"learner": "logreg", "extra": 1})
    lines = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert [line["tool"] for line in lines] == ["profile", "nonsense", "evaluate"]
    assert "no tool 'nonsense'" in lines[1]["result"]["error"]
    assert "no field 'extra'" in lines[2]["result"]["error"]
    assert all(line["result"]["trials_left"] == 200 for line in lines)
    assert all("seconds" in line and "elapsed" in line for line in lines)  # for the record


def test_no_result_shows_a_time(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    shown = [tools.call("describe_task"), tools.call("audit")]
    shown += [
        tools.call(
            "record_audit",
            {"flagged": [], "kept": [{"column": "a", "reason": "lead_alone: real"}]},
        ),
        tools.call("baseline"),
    ]
    shown += [tools.call("evaluate", {"learner": "logreg"})]
    shown += [tools.call("tune", {"learner": "logreg", "max_trials": 2})]
    shown += [tools.call("commit_features")]
    shown += [tools.call("finish", {"learner": "logreg"})]
    assert all("error" not in s for s in shown), shown
    assert not {k for s in shown for k in keys(s) if LIVE.search(k)}


def test_bad_parameters_are_refused_before_anything_is_fitted(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    ready(tools)
    fitted = len(tools.evaluations)
    assert "must be one of" in tools.call("evaluate", {"learner": "svm"})["error"]
    lgbm = {"learner": "lgbm", "params": {"n_jobs": 8}}
    assert "no parameter 'n_jobs'" in tools.call("evaluate", lgbm)["error"]
    lgbm["params"] = {"num_leaves": 5000}
    assert "from 2 to 1024" in tools.call("evaluate", lgbm)["error"]
    assert len(tools.evaluations) == fitted


def test_tuning_follows_the_seed(tmp_path: Path) -> None:
    def tune(out: Path) -> list[tuple[dict[str, object], float]]:
        tools = toolbox(out, seed=1)
        ready(tools)
        found = tools.call("tune", {"learner": "logreg", "max_trials": 6})
        assert (found["trials"], found["ended"]) == (6, "max_trials")
        return [(t["params"], t["cv_mean"]) for t in found["best"]]

    assert tune(tmp_path / "a") == tune(tmp_path / "b")


def test_each_new_configuration_uses_one_of_the_budget(tmp_path: Path) -> None:
    tools = toolbox(tmp_path, trials=10)
    ready(tools)
    assert tools.trials_left() == 9  # the baseline
    assert tools.call("evaluate", {"learner": "logreg"})["trials_left"] == 8
    assert tools.call("evaluate", {"learner": "logreg"})["trials_left"] == 8  # already scored
    assert tools.call("tune", {"learner": "logreg", "max_trials": 3})["trials_left"] == 5


def test_when_the_budget_is_spent_only_finish_is_left(tmp_path: Path) -> None:
    tools = toolbox(tmp_path, trials=2)
    ready(tools)
    tools.call("commit_features")
    assert tools.call("evaluate", {"learner": "logreg"})["trials_left"] == 0
    refused = tools.call("evaluate", {"learner": "xgboost"})
    assert "no configurations are left" in refused["error"]
    assert refused["valid_call"]["name"] == "finish"
    assert (
        "no configurations are left"
        in tools.call("tune", {"learner": "lgbm", "max_trials": 1})["error"]
    )
    assert "error" not in tools.call("finish", {"learner": "logreg"})


def test_a_search_asks_for_no_more_trials_than_are_left(tmp_path: Path) -> None:
    tools = toolbox(tmp_path, trials=5)
    ready(tools)
    refused = tools.call("tune", {"learner": "logreg", "max_trials": 10})
    assert "max_trials is 10, and 4 are left" in refused["error"]
    assert refused["valid_call"] == {
        "name": "tune",
        "arguments": {"learner": "logreg", "max_trials": 4},
    }


def test_fits_tells_which_calls_would_fit_a_model_and_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitted: list[str] = []
    for module, name in ((cv, "cross_validate"), (tools_module, "audit_columns")):
        real = getattr(module, name)

        def counted(*args: Any, real: Any = real, name: str = name, **kwargs: Any) -> Any:
            fitted.append(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)
    tools = toolbox(tmp_path, trials=4)
    calls: list[tuple[str, dict[str, Any]]] = [
        ("baseline", {}),  # refused: no audit decisions yet
        ("audit", {}),
        ("audit", {}),  # shows the first audit
        (
            "record_audit",
            {"flagged": [], "kept": [{"column": "a", "reason": "lead_alone: real"}]},
        ),
        ("evaluate", {"learner": "lgbm"}),  # refused: no baseline yet
        ("baseline", {}),
        ("baseline", {}),  # shows the baseline it has
        ("evaluate", {"learner": "lgbm"}),  # the baseline's configuration, already scored
        ("evaluate", {"learner": "logreg"}),
        ("evaluate", {"learner": "lgbm", "params": {"bogus": 1}}),  # refused: no such parameter
        ("tune", {"learner": "lgbm", "max_trials": 3}),  # refused: 2 are left
        ("tune", {"learner": "lgbm", "max_trials": 2}),
        ("evaluate", {"learner": "extra_trees"}),  # refused: none are left
        ("finish", {"learner": "logreg"}),  # refused: not committed
        ("commit_features", {}),
        ("finish", {"learner": "logreg"}),
    ]
    predicted = []
    for name, arguments in calls:
        state = (tools.calls, tools.used, tools.tune_calls, dict(tools.evaluations))
        before = len(fitted)
        predicted.append(tools.fits(name, arguments))
        assert len(fitted) == before  # nothing was fitted
        assert state == (tools.calls, tools.used, tools.tune_calls, dict(tools.evaluations))
        tools.call(name, arguments)
        assert predicted[-1] == (len(fitted) > before), (name, arguments)
    assert predicted.count(True) == 5  # audit, baseline, logreg, the tuning and finish
    assert tools.finished and not tools.fits("audit")


def test_the_tools_read_reasonable_calls_and_still_refuse_the_rest(tmp_path: Path) -> None:
    tools = toolbox(tmp_path)
    tools.call("audit")
    keep = [{"column": "a", "reason": "lead_alone: real"}]  # `a` has evidence
    assert tools.call("record_audit", {"kept": keep}) == {
        "flagged": ["a"],
        "kept": 2,
        "flagged_by_the_tools": ["a"],
        "trials_left": 200,
    }
    tools.call("baseline")
    one = '{"kind": "log", "columns": ["a"]}'  # one transform, sent as JSON text
    assert "error" not in tools.call("set_features", {"drop": [], "add": one})
    assert "error" not in tools.call("set_features", {"drop": [], "add": json.loads(one)})
    assert "error" not in tools.call("evaluate", {"learner": "lgbm", "params": '{"num_leaves": 7}'})
    for refused in ({"drop": [], "add": ["a"]}, {"drop": '{"a": 1}', "add": []}):
        assert "error" in tools.call("set_features", refused)
    assert "error" in tools.call("evaluate", {"learner": "lgbm", "params": '{"num_leaves":: 7}'})
    trace = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    sent = next(t for t in trace if t["tool"] == "record_audit")
    assert (sent["arguments"], sent["read_as"]) == ({"kept": keep}, {"flagged": []})
    assert "read_as" not in trace[0]  # a call in the schema's form reads as it is
