import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation import outcomes
from agentic_ml.harness import replay
from agentic_ml.tools.toolbox import ToolBox

# column `a` carries real signal, so it has the audit's evidence and is kept
AUDIT_DECISIONS = {"flagged": [], "kept": [{"column": "a", "reason": "lead_alone: real"}]}
PROTOCOL_CALLS: list[tuple[str, dict[str, Any]]] = [
    ("describe_task", {}), ("profile", {}), ("audit", {}), ("record_audit", AUDIT_DECISIONS),
    ("baseline", {}), ("commit_features", {}), ("finish", {"learner": "lgbm"}),
]  # fmt: skip


def drive(out: Path) -> list[dict[str, Any]]:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    train = x.assign(__target__=np.where(x["a"] + rng.normal(size=300) > 0, "yes", "no"))
    tools = ToolBox(train, seed=0, threads=1, out=out)
    for name, arguments in PROTOCOL_CALLS:
        tools.call(name, arguments)
    return [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]


def test_the_tools_give_the_same_results_again_with_no_recorded_clock(tmp_path: Path) -> None:
    run, again = tmp_path / "run", tmp_path / "again"
    run.mkdir()
    again.mkdir()
    recorded = drive(run)

    assert [replay.timeless(c) for c in drive(again)] == [replay.timeless(c) for c in recorded]
    assert [c["result"] for c in recorded] == [replay.timeless(c["result"]) for c in recorded]
    assert replay._estimate(again / "estimate.json") == replay._estimate(run / "estimate.json")
    assert replay._digest(again / "model.joblib") == replay._digest(run / "model.joblib")


def record(run_id: str, started: str, ended: str = "finished") -> RunRecord:
    r = RunRecord(run_id=run_id, system="v1", dataset_id=31, role="dev", seed=0,
                  budget_seconds=7200, started=started)  # fmt: skip
    r.agent_ended = ended
    return r


def write_run(folder: Path, results: list[dict[str, Any]], peak: float, model: bytes) -> None:
    (folder / "train").mkdir(parents=True)
    lines = [json.dumps({"call": i, "tool": "t", "result": r, "seconds": 0.1 * i})
             for i, r in enumerate(results, 1)]  # fmt: skip
    (folder / "train" / "trace.jsonl").write_text("\n".join(lines) + "\n")
    estimate = {"estimate": 0.9, "peak_memory_mb": peak, "finish_seconds": peak / 100}
    (folder / "train" / "estimate.json").write_text(json.dumps(estimate))
    (folder / "train" / "model.joblib").write_bytes(model)


def test_a_replay_passes_only_if_every_result_and_the_estimate_come_out_the_same(
    tmp_path: Path,
) -> None:
    run, same = tmp_path / "run", tmp_path / "same"
    write_run(run, [{"a": 1}, {"b": 2}], peak=700.0, model=b"m")
    write_run(same, [{"a": 1}, {"b": 2}], peak=731.0, model=b"m")  # times and memory: live
    different = tmp_path / "different"
    write_run(different, [{"a": 1}, {"b": 3}], peak=700.0, model=b"m")
    other_model = tmp_path / "other-model"
    write_run(other_model, [{"a": 1}, {"b": 2}], peak=700.0, model=b"n")
    r = record("v1-31-s0-a1", "2026-12-01T00:00:00+00:00")

    report = replay.compare(r, run, same, "finished", 7, 7)
    assert (report["matches"], report["exact"], report["model_file_same"]) == (True, True, True)
    report = replay.compare(r, run, different, "finished", 7, 7)
    assert (report["matches"], report["first_different_tool_call"]) == (False, 2)
    # a model file's bytes move with a last bit: reported, and not part of the rule
    report = replay.compare(r, run, other_model, "finished", 7, 7)
    assert (report["matches"], report["model_file_same"]) == (True, False)
    assert not replay.compare(r, run, same, "model server: ReplayMiss('call 5')", 7, 4)["matches"]


def test_numbers_with_a_fractional_part_may_differ_by_the_tolerance_and_nothing_else_may(
    tmp_path: Path,
) -> None:
    run, close, far = tmp_path / "run", tmp_path / "close", tmp_path / "far"
    write_run(run, [{"cv": 0.9798, "n": 3, "ok": True}], peak=1.0, model=b"m")
    write_run(close, [{"cv": 0.9798022, "n": 3, "ok": True}], peak=1.0, model=b"m")
    write_run(far, [{"cv": 0.9799, "n": 3, "ok": True}], peak=1.0, model=b"m")
    r = record("v1-14-s0-a1", "2026-12-01T00:00:00+00:00")

    report = replay.compare(r, run, close, "finished", 1, 1)
    assert (report["matches"], report["exact"]) == (True, False)
    assert round(report["largest_difference"], 9) == 0.0000022
    assert not replay.compare(r, run, far, "finished", 1, 1)["matches"]
    assert replay.close({"n": 3}, {"n": 3}) and not replay.close({"n": 3}, {"n": 4})
    assert not replay.close(1.0, "1.0") and not replay.close({"a": 1}, {"b": 1})


def test_an_image_may_replay_a_run_only_if_it_is_built_from_the_runs_recipe() -> None:
    run = {"v1_code": "v", "lockfile": "l", "base": "python@sha256:b"}
    image = {"commit": "abc", "v1_code": "v", "lockfile": "l", "base": "python@sha256:b"}

    assert replay.accepts(run, image, here="v") == []
    assert replay.accepts(run, {**image, "commit": "abc-dirty"}, here="v")
    assert replay.accepts(run, {**image, "v1_code": "w"}, here="v")
    assert replay.accepts(run, image, here="w")  # the loop runs here, so its code counts too
    assert replay.accepts(run, {**image, "lockfile": "m"}, here="v")
    assert replay.accepts(run, {**image, "base": "python@sha256:c"}, here="v")
    assert replay.accepts(run, None, here="v")
    # a run recorded before images carried a recipe has no base: any pinned base may try
    assert replay.accepts({**run, "base": None}, {**image, "base": "x"}, here="v") == []


def test_a_run_before_the_recipe_takes_its_commits_v1_code_and_lockfile() -> None:
    r = record("v1.v11-14-s0-a1", "2026-11-20T00:00:00+00:00")
    r.git_commit, r.code_digest = "eec49a2-dirty", "v"
    assert replay.run_recipe(r, {"eec49a2": "l"}.get) == {"v1_code": "v", "lockfile": "l",
                                                         "base": None}  # fmt: skip
    r.image_recipe = {"commit": "c", "v1_code": "v", "lockfile": "m", "base": "b"}
    assert replay.run_recipe(r, {}.get) == {"v1_code": "v", "lockfile": "m", "base": "b"}


def test_the_replay_answers_in_the_recorded_order_and_counts_requests_that_differ(
    tmp_path: Path,
) -> None:
    from agentic_ml.agents.calls import ReplayMiss, request_key
    from agentic_ml.agents.model import Reply

    messages: list[dict[str, Any]] = [{"role": "user", "content": "go"}]
    key = request_key("m", {}, messages, [], 0)
    log = tmp_path / "calls.jsonl"
    entries = [{"key": key, "reply": Reply("one", []).to_json()},
               {"key": "other", "reply": Reply("two", []).to_json()}]  # fmt: skip
    log.write_text("".join(json.dumps(e) + "\n" for e in entries))
    model = replay.InOrder(log, "m", {})

    assert model.reply(messages, [], 0, 1.0).text == "one"
    assert model.reply(messages, [], 0, 1.0).text == "two"
    assert (model.answered, model.by_order) == (2, 1)
    try:
        model.reply(messages, [], 0, 1.0)
    except ReplayMiss:
        pass
    else:
        raise AssertionError("a request past the log must stop the replay")


def test_the_pilot_replays_the_first_v1_run_that_finished() -> None:
    runs = [record("v1-151-s0-a1", "2026-12-01T01:00:00+00:00", ended="model calls"),
            record("v1-31-s0-a1", "2026-12-01T03:00:00+00:00"),
            record("v1-40-s0-a1", "2026-12-01T02:00:00+00:00")]  # fmt: skip
    first = outcomes.first_finished(runs)
    assert first is not None and first.run_id == "v1-40-s0-a1"
