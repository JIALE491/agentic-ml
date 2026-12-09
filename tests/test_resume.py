"""Resuming from a call log, without Docker: which requests the log answers, a
cut last line, the swap of the model, and which attempts can be resumed. The resumed run in
Docker is tests/test_resume_sandbox.py."""

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_ml.agents.calls import request_key
from agentic_ml.agents.model import Message, Reply, ScriptedModel, ToolCall
from agentic_ml.agents.systems import ModelSettings
from agentic_ml.core.run_record import RunRecord
from agentic_ml.harness.runner import Harness, RunSpec
from agentic_ml.platform import resume

TOOLS: list[Any] = []


def _asked(n: int) -> list[Message]:
    return [{"role": "user", "content": f"request {n}"}]


def _reply(text: str) -> Reply:
    return Reply(text, [ToolCall("profile", {}, "c")])


def _entry(n: int, text: str) -> dict[str, Any]:
    return {"key": request_key("scripted", {}, _asked(n), TOOLS, 0), "wall_seconds": 1.0,
            "reply": _reply(text).to_json()}  # fmt: skip


def _live() -> ScriptedModel:
    return ScriptedModel(lambda messages: _reply("live"))


def test_the_log_answers_in_order_then_the_live_model_once_it_ends() -> None:
    live = _live()
    model = resume.Resumed(live, [_entry(1, "logged 1"), _entry(2, "logged 2")])
    texts = [model.reply(_asked(n), TOOLS, 0, 60).text for n in (1, 2, 3, 4)]
    assert texts == ["logged 1", "logged 2", "live", "live"]
    assert len(live.calls) == 2
    assert model.summary() == {"logged": 2, "from_log": 2, "left_log_at": 3,
                               "why": "the log ended"}  # fmt: skip


def test_a_request_the_log_didnt_hold_leaves_the_log_for_good() -> None:
    model = resume.Resumed(_live(), [_entry(1, "a"), _entry(2, "b"), _entry(3, "c")])
    assert model.reply(_asked(1), TOOLS, 0, 60).text == "a"
    assert model.reply(_asked(9), TOOLS, 0, 60).text == "live"  # the run went another way
    assert model.reply(_asked(3), TOOLS, 0, 60).text == "live"  # never back to the log
    assert model.summary()["why"] == "a request the log didn't hold"
    assert model.summary()["from_log"] == 1 and model.summary()["left_log_at"] == 2


def test_another_seed_or_model_is_another_request() -> None:
    model = resume.Resumed(_live(), [_entry(1, "a")])
    assert model.reply(_asked(1), TOOLS, 1, 60).text == "live"


def test_a_logged_reply_comes_back_unchanged() -> None:
    entry = _entry(1, "logged")
    entry["reply"]["input_tokens"], entry["reply"]["seconds"] = 1234, 5.5
    found = resume.Resumed(_live(), [entry]).reply(_asked(1), TOOLS, 0, 60)
    assert found.to_json() == entry["reply"]


def test_a_last_line_the_stop_cut_is_left_out(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    assert resume.logged(log) == []
    log.write_text(json.dumps(_entry(1, "a")) + "\n" + '{"key": "ab')
    assert [e["reply"]["text"] for e in resume.logged(log)] == ["a"]


def test_the_model_is_swapped_only_inside_the_block(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    log.write_text(json.dumps(_entry(1, "a")) + "\n")
    before = ModelSettings.model
    settings = ModelSettings("m", context=4096, think=False, temperature=0.0)
    with resume.resumed(log) as made:
        model = settings.model(60)
        assert isinstance(model, resume.Resumed) and made == [model]
        assert model.entries == resume.logged(log) and model.name == "m"
    assert ModelSettings.model is before


def _attempt(harness: Harness, n: int, status: str, calls: int = 2) -> None:
    folder = harness.runs / f"v1.v14-31-s2-a{n}"
    (folder / "agent").mkdir(parents=True)
    record = RunRecord(run_id=folder.name, system="v1.v14", dataset_id=31, role="dev", seed=2,
                       budget_seconds=60, started="2026-12-05T00:00:00+00:00")  # fmt: skip
    record.status = status
    record.save(folder / "record.json")
    lines = [json.dumps(_entry(k, "x")) + "\n" for k in range(calls)]
    (folder / "agent" / "calls.jsonl").write_text("".join(lines))


SPEC = RunSpec("v1", 31, 2)


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    from agentic_ml.data import split

    monkeypatch.setattr(split, "load_manifest", lambda: {})
    return Harness(tmp_path)


def test_only_the_latest_attempt_stopped_by_the_harness_with_a_log_resumes(
    harness: Harness,
) -> None:
    with pytest.raises(resume.NothingToResume, match="no attempt"):
        resume.stopped_attempt(harness, SPEC)
    _attempt(harness, 1, "harness_failed")
    assert resume.stopped_attempt(harness, SPEC).run_id == "v1.v14-31-s2-a1"
    _attempt(harness, 2, "harness_failed", calls=0)
    with pytest.raises(resume.NothingToResume, match="no model call"):
        resume.stopped_attempt(harness, SPEC)
    _attempt(harness, 3, "started")
    with pytest.raises(resume.NothingToResume, match="started"):
        resume.stopped_attempt(harness, SPEC)


@pytest.mark.parametrize("status", ["scored", "failed"])
def test_a_run_with_a_final_result_is_never_resumed(harness: Harness, status: str) -> None:
    _attempt(harness, 1, "harness_failed")
    _attempt(harness, 2, status)
    with pytest.raises(resume.NothingToResume, match="final result"):
        resume.stopped_attempt(harness, SPEC)
