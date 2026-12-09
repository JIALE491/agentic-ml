"""A run's progress as events, and its cancel: the events read from a run's own
files, the stream that serves them, and `DELETE /runs/{run_id}`. No Docker and no model; the
cancel through a real run is in tests/test_api_sandbox.py."""

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentic_ml import api
from agentic_ml.harness import runner, steps
from agentic_ml.paths import REPO_ROOT
from agentic_ml.platform.events import RunEvents
from agentic_ml.sandbox import docker

LOCAL = "http://127.0.0.1"
V2_RUN = "v2-14-s0-a1"  # a real run with the auditor's and the agent's files


def _record(folder: Path, **fields: Any) -> None:
    found = {"run_id": folder.name, "system": "v1", "dataset_id": 31, "role": "dev", "seed": 0,
             "budget_seconds": 60, "started": "2026-12-05T00:00:00+00:00", "steps": []}  # fmt: skip
    found.update(fields)
    (folder / "record.json").write_text(json.dumps(found))


def _line(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def _call(seconds: float, tools: list[str]) -> dict[str, Any]:
    calls = [{"name": n, "arguments": {}, "id": "c"} for n in tools]
    reply = {"text": "the model's words", "tool_calls": calls, "input_tokens": 100,
             "output_tokens": 9}  # fmt: skip
    return {"key": "k", "wall_seconds": seconds, "reply": reply}


def test_a_finished_run_gives_every_step_and_call_then_its_end(tmp_path: Path) -> None:
    folder = tmp_path / V2_RUN
    shutil.copytree(REPO_ROOT / "data" / "runs" / V2_RUN, folder)
    record = json.loads((folder / "record.json").read_text())
    found = RunEvents(folder).poll()
    kinds = [e.kind for e in found]
    assert kinds.count("step") == len(record["steps"])
    # the record's count holds the auditor's calls too
    assert kinds.count("model_call") + kinds.count("auditor_model_call") == record["model_calls"]
    assert kinds.count("auditor_model_call") == record["auditor"]["model_calls"]
    assert kinds.count("tool_call") == len((folder / "train/trace.jsonl").read_text().splitlines())
    assert kinds.count("auditor_model_call") >= 1 and kinds.count("auditor_tool_call") >= 1
    assert kinds[-1] == "end" and found[-1].data["status"] == "scored"
    assert found[-1].data["score"] == record["score"]


def test_each_line_is_given_once_and_a_half_written_line_waits(tmp_path: Path) -> None:
    _record(tmp_path, status="started", steps=["2026-12-05T00:00:00+00:00 training launched"])
    follow = RunEvents(tmp_path)
    assert [e.kind for e in follow.poll()] == ["step"]
    assert follow.poll() == []
    calls = tmp_path / "agent" / "calls.jsonl"
    _line(calls, _call(1.5, ["describe_task"]))
    with calls.open("a") as handle:
        handle.write('{"key": "k", "wall_sec')  # the loop is still writing this one
    first = follow.poll()
    assert [(e.kind, e.data["n"], e.data["tool_calls"]) for e in first] == [
        ("model_call", 1, ["describe_task"])
    ]
    with calls.open("a") as handle:
        handle.write('onds": 2.0, "reply": {"tool_calls": []}}\n')
    assert [(e.kind, e.data["n"], e.data["seconds"]) for e in follow.poll()] == [
        ("model_call", 2, 2.0)
    ]


def test_events_hold_numbers_and_names_never_the_models_words(tmp_path: Path) -> None:
    _record(tmp_path, status="started")
    _line(tmp_path / "agent" / "calls.jsonl", _call(1.0, ["profile"]))
    _line(
        tmp_path / "train" / "trace.jsonl",
        {"tool": "profile", "seconds": 0.2, "result": {"error": "refused, with words"}},
    )
    text = "".join(e.sse() for e in RunEvents(tmp_path).poll())
    assert "the model's words" not in text and "with words" not in text
    assert '"refused": true' in text and '"input_tokens": 100' in text


def test_the_end_comes_once_and_only_when_the_status_is_final(tmp_path: Path) -> None:
    follow = RunEvents(tmp_path)
    assert follow.poll() == []  # no record yet
    for status in ("started", "estimate_locked"):
        _record(tmp_path, status=status)
        assert all(e.kind != "end" for e in follow.poll())
    _record(tmp_path, status="harness_failed", error=runner.CANCELLED)
    assert [e.kind for e in follow.poll()] == ["end"]
    assert follow.ended and follow.poll() == []


def test_a_record_being_replaced_is_read_at_the_next_poll(tmp_path: Path) -> None:
    (tmp_path / "record.json").write_text('{"run_id": ')
    follow = RunEvents(tmp_path)
    assert follow.poll() == []
    _record(tmp_path, status="scored", score=0.9)
    assert [e.kind for e in follow.poll()] == ["end"]


def _open_files() -> int:
    return len(os.listdir("/dev/fd"))


def test_following_a_run_leaves_no_file_open(tmp_path: Path) -> None:
    _record(tmp_path, status="started")
    follow = RunEvents(tmp_path)
    follow.poll()
    before = _open_files()
    for n in range(50):
        _line(tmp_path / "agent" / "calls.jsonl", _call(n, []))
        _line(tmp_path / "train" / "trace.jsonl", {"tool": "t", "seconds": 0.1, "result": {}})
        follow.poll()
    assert _open_files() == before


def test_an_sse_event_is_its_kind_and_one_json_line() -> None:
    from agentic_ml.platform.events import Event

    assert Event("step", {"b": 1, "a": "x"}).sse() == 'event: step\ndata: {"a": "x", "b": 1}\n\n'


# The API


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(api, "EVENTS_POLL_SECONDS", 0.05)
    monkeypatch.setattr(docker, "check_image", lambda: None)
    monkeypatch.setattr(steps, "roles", lambda: {31: "dev"})
    (tmp_path / "runs").mkdir()
    return tmp_path


def _client(root: Path) -> TestClient:
    return TestClient(api.create_app(root, prepare=lambda spec: None), base_url=LOCAL)


def _events(text: str) -> list[tuple[str, dict[str, Any]]]:
    found = []
    for block in text.strip().split("\n\n"):
        kind, data = block.split("\n")
        found.append((kind.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return found


def test_the_stream_follows_a_run_until_its_end(root: Path) -> None:
    folder = root / "runs" / "v1-31-s0-a1"
    folder.mkdir()
    _record(folder, status="started", steps=["2026-12-05T00:00:00+00:00 training launched"])

    def run() -> None:
        for n in range(3):
            time.sleep(0.1)
            _line(folder / "agent" / "calls.jsonl", _call(n, ["profile"]))
        time.sleep(0.1)
        _record(
            folder,
            status="scored",
            score=0.8,
            steps=["2026-12-05T00:00:00+00:00 a", "2026-12-05T00:01:00+00:00 scored"],
        )

    writer = threading.Thread(target=run)
    writer.start()
    with _client(root).stream("GET", "/runs/v1-31-s0-a1/events") as answer:
        assert answer.status_code == 200
        assert answer.headers["content-type"].startswith("text/event-stream")
        text = "".join(answer.iter_text())
    writer.join()
    found = _events(text)
    assert [k for k, _ in found] == ["step", "model_call", "model_call", "model_call", "step",
                                     "end"]  # fmt: skip
    assert [d["n"] for k, d in found if k == "model_call"] == [1, 2, 3]
    assert found[-1][1] == {"status": "scored", "score": 0.8, "failure": None}


def test_the_stream_of_an_unknown_run_or_a_path_is_a_404(root: Path) -> None:
    client = _client(root)
    assert client.get("/runs/v9-1-s0-a1/events").status_code == 404
    assert client.get("/runs/..%2F..%2Fetc/events").status_code == 404


def test_a_cancel_writes_the_runs_cancel_file_while_it_trains(root: Path) -> None:
    folder = root / "runs" / "v1-31-s0-a1"
    folder.mkdir()
    _record(folder, status="started")
    answer = _client(root).delete("/runs/v1-31-s0-a1")
    assert answer.status_code == 202, answer.text
    assert answer.json() == {"run_id": "v1-31-s0-a1", "cancelling": True}
    assert (folder / runner.CANCEL_FILE).is_file()


@pytest.mark.parametrize("status", ["estimate_locked", "scored", "failed", "harness_failed"])
def test_a_cancel_after_training_or_of_a_final_run_is_refused(root: Path, status: str) -> None:
    folder = root / "runs" / "v1-31-s0-a1"
    folder.mkdir()
    _record(folder, status=status)
    answer = _client(root).delete("/runs/v1-31-s0-a1")
    assert answer.status_code == 409 and set(answer.json()) == {"detail"}
    assert not (folder / runner.CANCEL_FILE).exists()


def test_a_cancel_of_an_unknown_run_is_a_404(root: Path) -> None:
    assert _client(root).delete("/runs/v9-1-s0-a1").status_code == 404
