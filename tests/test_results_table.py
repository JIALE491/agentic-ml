"""The results table, from run records alone."""

import json
from pathlib import Path

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation import results
from agentic_ml.harness.checks import fixes_shown
from agentic_ml.paths import RESULTS


def run(system: str, did: int, seed: int, score: float | None, role: str = "benchmark",
        started: str = "2026-12-12T00:00:00+00:00") -> RunRecord:  # fmt: skip
    r = RunRecord(run_id=f"{system}-{did}-s{seed}-a1", system=system, dataset_id=did, role=role,
                  seed=seed, budget_seconds=43200, started=started)  # fmt: skip
    if score is None:
        r.fail("crashed", "it broke")
    else:
        r.lock_estimate(score + 0.01)
        r.record_score(score)
    return r


def test_the_table_has_each_final_run_and_each_systems_means() -> None:
    records = [run("v1", 3, s, 0.9) for s in range(3)] + [run("v1", 6, 0, None)]
    records += [run("lgbm", 3, 0, 0.8), run("v1", 3, 0, 0.99, role="dev")]
    found = results.table(records, "benchmark", [3, 6])

    v1 = found["systems"]["v1"]
    assert (v1["runs"], v1["failed"], v1["complete_datasets"]) == (4, 1, 1)
    assert v1["by_dataset"] == {"3": 0.9, "6": 0.5}  # a failed run scores 0.5
    assert v1["mean_score"] == 0.7
    assert [r["run_id"] for r in found["runs"]][:1] == ["lgbm-3-s0-a1"]
    assert all(r["dataset"] in (3, 6) for r in found["runs"])
    assert "measured" not in found  # no time: a clone writes the same bytes


def test_only_the_first_final_attempt_counts() -> None:
    first = run("v1", 3, 0, 0.9, started="2026-12-12T00:00:00+00:00")
    again = run("v1", 3, 0, 0.7, started="2026-12-13T00:00:00+00:00")
    again.run_id = "v1-3-s0-a2"
    found = results.table([again, first], "benchmark", [3])
    assert [r["run_id"] for r in found["runs"]] == ["v1-3-s0-a1"]


def test_both_roles_have_a_table_file() -> None:
    assert {p.name for p in RESULTS.values()} == {"results-dev.json", "results-benchmark.json"}


def test_a_run_with_feedback_off_that_saw_a_fix_is_found(tmp_path: Path) -> None:
    (tmp_path / "train").mkdir()
    (tmp_path / "agent").mkdir()
    trace = [{"call": 1, "tool": "record_audit", "result": {"error": "x", "valid_call": {}}},
             {"call": 2, "tool": "evaluate", "result": {"error": "y"}}]  # fmt: skip
    (tmp_path / "train" / "trace.jsonl").write_text("".join(json.dumps(t) + "\n" for t in trace))
    (tmp_path / "agent" / "transcript.json").write_text("[]")
    assert fixes_shown(tmp_path) == []  # the audit tools keep theirs

    trace.append({"call": 3, "tool": "tune", "result": {"error": "z", "valid_call": {}}})
    (tmp_path / "train" / "trace.jsonl").write_text("".join(json.dumps(t) + "\n" for t in trace))
    assert fixes_shown(tmp_path) == ["tool call 3: tune gave a valid_call"]
