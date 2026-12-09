"""v1's score against the work it spent: the numbers behind the dev report's chart."""

import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation import nollm_change, run_files, work_chart


def scored(system: str, did: int, seed: int, score: float) -> RunRecord:
    r = RunRecord(run_id=f"{system}-{did}-s{seed}-a1", system=system, dataset_id=did,
                  role="dev", seed=seed, budget_seconds=7200,
                  started="2026-11-17T00:00:00+00:00")  # fmt: skip
    r.lock_estimate(score)
    r.record_score(score)
    return r


def trace(path: Path, left: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"tool": "tune", "result": {"trials_left": n}}) + "\n"
                            for n in left))  # fmt: skip


def test_a_runs_work_is_the_configurations_its_trace_says_it_scored(tmp_path: Path) -> None:
    trace(tmp_path / "trace.jsonl", [200, 199, 148, 148])
    assert work_chart.configurations_scored(tmp_path / "trace.jsonl") == 52


def test_a_run_without_a_trace_is_an_error_not_a_dot_left_out(tmp_path: Path) -> None:
    with pytest.raises(run_files.RunFileError, match="can't be read"):
        work_chart.configurations_scored(tmp_path / "none" / "trace.jsonl")
    trace(tmp_path / "trace.jsonl", [])
    with pytest.raises(run_files.RunFileError, match="never says"):
        work_chart.configurations_scored(tmp_path / "trace.jsonl")


def test_each_run_is_scored_against_the_no_llm_baselines_mean_on_its_dataset(
    tmp_path: Path,
) -> None:
    records = [scored(work_chart.NOLLM, 31, seed, 0.80 + 0.01 * seed) for seed in range(3)]
    records += [scored("v1.v3", 31, 0, 0.83), scored("lgbm", 31, 0, 0.78),
                scored("flaml.v3", 31, 0, 0.82), scored("logreg", 31, 0, 0.7),
                scored("v1.v3", 23, 0, 0.7)]  # fmt: skip
    trace(tmp_path / "v1.v3-31-s0-a1" / "train" / "trace.jsonl", [200, 148])
    found = work_chart.points(records, "v1.v3", tmp_path)
    # logistic regression isn't drawn, and cmc has no no-LLM runs to score against
    assert {(p.system, p.configurations, round(p.against, 4)) for p in found} == {
        ("v1.v3", 52, 0.02), ("lgbm", 1, -0.03), ("flaml.v3", 200, 0.01),
    }  # fmt: skip
    chart = work_chart.svg(found, "v1.v3", {31: "credit-g"}, failed=2)
    root = ElementTree.fromstring(chart)  # a well-formed file
    titles = [t.text for t in root.iter("{http://www.w3.org/2000/svg}title")]
    assert ("v1.v3 on credit-g, seed 0: 52 configurations, test ROC AUC 0.8300, +0.0200 "
            "against the no-LLM baseline") in titles  # fmt: skip
    assert "2 failed runs are not drawn." in chart


@pytest.mark.parametrize(("low", "high"), [(-0.004, 0.0), (-0.03, 0.04), (0.001, 0.2)])
def test_the_scores_axis_has_round_ticks_with_zero_among_them(low: float, high: float) -> None:
    ticks, bottom, top = work_chart._ticks(low, high)
    assert 0.0 in ticks and bottom <= low and top >= high
    assert 3 <= len(ticks) <= 8


def committed(runs: Path, run_id: str, drop: list[str], refused_first: bool = False) -> None:
    """A run's trace: the feature set it committed, then finish."""
    path = runs / run_id / "train" / "trace.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    calls = [{"tool": "commit_features", "result": {"error": "commit after the baseline"}}]
    calls = calls if refused_first else []
    calls += [{"tool": "commit_features", "result": {"committed": {"drop": drop, "add": []}}},
              {"tool": "finish", "result": {"estimate": 0.9, "trials_left": 0}}]  # fmt: skip
    path.write_text("".join(json.dumps(c) + "\n" for c in calls))


def test_the_report_finds_the_columns_a_new_no_llm_version_drops_and_whether_v1_kept_them(
    tmp_path: Path,
) -> None:
    records = [scored("nollm.v3", 151, 0, 0.98), scored("nollm.v5", 151, 0, 0.94),
               scored("nollm.v3", 31, 0, 0.80), scored("nollm.v5", 31, 0, 0.80),
               scored("v1.v11", 151, 0, 0.99), scored("v1.v11", 31, 0, 0.82)]  # fmt: skip
    for run_id, drop in [("nollm.v3-151-s0-a1", []), ("nollm.v5-151-s0-a1", ["nswprice"]),
                         ("v1.v11-151-s0-a1", []), ("nollm.v3-31-s0-a1", []),
                         ("nollm.v5-31-s0-a1", []), ("v1.v11-31-s0-a1", [])]:  # fmt: skip
        committed(tmp_path, run_id, drop, refused_first=True)
    found = nollm_change.change(records, "v1.v11", tmp_path, "nollm.v3", "nollm.v5")

    assert (found["runs"], found["gap"], found["gap_by_dataset"]) == (2, 0.02, {"151": 0.02})
    assert found["columns"] == [{"dataset": 151, "seed": 0, "dropped": ["nswprice"],
                                 "v1_kept": ["nswprice"]}]  # fmt: skip
    # v1 leads by 0.035 on average: 0.025 of it from electricity's run
    assert (found["v1_lead"], found["v1_lead_from_those_datasets"]) == (0.035, 0.025)
    assert nollm_change.change(records, "v1.v11", tmp_path, "nollm.v3", "nollm.v9") == {}


def test_the_drops_come_from_the_trace_and_a_missing_one_is_an_error(tmp_path: Path) -> None:
    """The clone holds the traces but not train/estimate.json: its first rebuild
    read a missing estimate as "nothing dropped" and printed 0.0000."""
    record = scored("nollm.v5", 151, 0, 0.94)
    with pytest.raises(run_files.RunFileError, match="can't be read"):
        run_files.model_drops(record, tmp_path)
    committed(tmp_path, record.run_id, ["nswprice"])
    assert run_files.model_drops(record, tmp_path) == ["nswprice"]  # no estimate: the trace
    train = tmp_path / record.run_id / "train"
    (train / "estimate.json").write_text(json.dumps({"features": {"drop": ["nswprice"]}}))
    assert run_files.model_drops(record, tmp_path) == ["nswprice"]
    (train / "estimate.json").write_text(json.dumps({"features": {"drop": []}}))
    with pytest.raises(run_files.RunFileError, match="its estimate drops"):
        run_files.model_drops(record, tmp_path)


def test_a_finish_on_an_earlier_feature_set_is_refused(tmp_path: Path) -> None:
    record = scored("v1.v11", 151, 0, 0.99)
    record.finish = {"by": "config_id", "committed_features": False}
    committed(tmp_path, record.run_id, ["nswprice"])
    with pytest.raises(run_files.RunFileError, match="earlier feature set"):
        run_files.model_drops(record, tmp_path)


def test_a_trace_without_an_accepted_commit_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "trace.jsonl").write_text(
        json.dumps({"tool": "commit_features", "result": {"error": "no"}}) + "\n"
    )
    with pytest.raises(run_files.RunFileError, match="no accepted commit_features"):
        run_files.committed_drops(tmp_path)
