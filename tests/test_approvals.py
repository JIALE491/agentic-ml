"""Approval before a run: the requests' store, its SQLite file and its fake
alike; the API's endpoints and its approval mode; and the owner's commands. No Docker."""

import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentic_ml import api, cli
from agentic_ml.harness import steps
from agentic_ml.harness.runner import Harness, RunSpec
from agentic_ml.platform import approvals
from agentic_ml.sandbox import docker

LOCAL = "http://127.0.0.1"


@pytest.fixture(params=["sqlite", "memory"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> approvals.Requests:
    if request.param == "memory":
        return approvals.MemoryRequests()
    return approvals.SqliteRequests(tmp_path / "platform.sqlite")


def test_a_request_waits_then_is_approved_and_started_once(store: approvals.Requests) -> None:
    asked = store.add("v1", 31, 2)
    assert (asked.id, asked.status, asked.decided_at) == (1, "pending", None)
    approved = store.move(1, "pending", "approved")
    assert approved.status == "approved" and approved.decided_at is not None
    started = store.move(1, "approved", "started")
    assert started.status == "started" and started.started_at is not None
    with pytest.raises(approvals.AlreadyDecided, match="started, not approved"):
        store.move(1, "approved", "started")
    assert store.get(1) == started and store.all() == [started]


def test_a_decision_is_made_once(store: approvals.Requests) -> None:
    store.add("v1", 31, 2)
    rejected = store.move(1, "pending", "rejected", "not tonight")
    assert (rejected.status, rejected.reason) == ("rejected", "not tonight")
    with pytest.raises(approvals.AlreadyDecided):
        store.move(1, "pending", "approved")
    with pytest.raises(approvals.AlreadyDecided):
        store.move(1, "approved", "started")


def test_a_request_given_back_keeps_its_approval(store: approvals.Requests) -> None:
    store.add("v1", 31, 2)
    approved = store.move(1, "pending", "approved")
    store.move(1, "approved", "started")
    back = store.move(1, "started", "approved")
    assert back.status == "approved" and back.started_at is None
    assert back.decided_at == approved.decided_at


def test_an_unknown_request_is_none(store: approvals.Requests) -> None:
    with pytest.raises(approvals.NoRequest):
        store.get(7)
    with pytest.raises(approvals.NoRequest):
        store.move(7, "pending", "approved")


def test_the_sqlite_file_keeps_the_requests_across_connections(tmp_path: Path) -> None:
    path = tmp_path / "platform" / "platform.sqlite"
    approvals.SqliteRequests(path).add("v1", 31, 2)
    again = approvals.SqliteRequests(path)
    assert [(r.id, r.system, r.dataset, r.seed) for r in again.all()] == [(1, "v1", 31, 2)]
    assert again.add("v2", 14, 0).id == 2


def test_two_takers_of_one_request_never_both_win(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stamped = approvals._stamped

    def slow(*args: Any) -> approvals.Request:  # widens the gap between the read and the write
        time.sleep(0.05)
        return stamped(*args)

    monkeypatch.setattr(approvals, "_stamped", slow)
    path = tmp_path / "platform.sqlite"
    store = approvals.SqliteRequests(path)
    store.add("v1", 31, 2)
    store.move(1, "pending", "approved")
    won: list[str] = []
    gate = threading.Barrier(8)

    def take() -> None:
        gate.wait()
        try:
            approvals.SqliteRequests(path).move(1, "approved", "started")
            won.append("won")
        except approvals.AlreadyDecided:
            won.append("lost")

    threads = [threading.Thread(target=take) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(won) == ["lost"] * 7 + ["won"]


def test_the_store_leaves_no_file_open(tmp_path: Path) -> None:
    store = approvals.SqliteRequests(tmp_path / "platform.sqlite")
    before = len(os.listdir("/dev/fd"))
    for _ in range(30):
        store.add("v1", 31, 2)
        store.all()
    assert len(os.listdir("/dev/fd")) == before


# The API


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(docker, "check_image", lambda: None)
    monkeypatch.setattr(docker, "remove_leftovers", lambda: None)
    monkeypatch.setattr(steps, "roles", lambda: {31: "dev"})
    (tmp_path / "runs").mkdir()
    return tmp_path


def _client(root: Path, approval: bool = True) -> TestClient:
    app = api.create_app(root, prepare=lambda spec: None, approval=approval)
    return TestClient(app, base_url=LOCAL)


def _started(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int, int]]:
    started: list[tuple[str, int, int]] = []

    def run(self: Harness, spec: RunSpec, role: str) -> Any:
        assert self._lock is not None
        started.append((spec.system, spec.did, spec.seed))

    monkeypatch.setattr(Harness, "run", run)
    return started


def _wait(found: list[Any]) -> None:
    for _ in range(100):
        if found:
            return
        time.sleep(0.05)


def test_in_approval_mode_a_run_starts_only_from_an_approved_request(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = _started(monkeypatch)
    client = _client(root)
    direct = client.post("/runs", json={"system": "logreg", "dataset": 31, "seed": 0})
    assert direct.status_code == 403 and "approve" in direct.json()["detail"]
    asked = client.post("/requests", json={"system": "logreg", "dataset": 31, "seed": 0})
    assert asked.status_code == 201 and asked.json()["status"] == "pending"
    waiting = client.post("/requests/1/run")
    assert waiting.status_code == 409 and "pending" in waiting.json()["detail"]

    approvals.SqliteRequests(root / approvals.STORE).move(1, "pending", "approved")
    answer = client.post("/requests/1/run")
    assert answer.status_code == 202, answer.text
    assert answer.json() == {"system": "logreg", "dataset": 31, "seed": 0, "request": 1}
    _wait(started)
    assert started == [("logreg", 31, 0)]
    assert client.get("/requests/1").json()["status"] == "started"
    assert client.post("/requests/1/run").status_code == 409  # never twice
    assert started == [("logreg", 31, 0)]


def test_a_rejected_request_never_runs(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started = _started(monkeypatch)
    client = _client(root)
    client.post("/requests", json={"system": "logreg", "dataset": 31, "seed": 0})
    approvals.SqliteRequests(root / approvals.STORE).move(1, "pending", "rejected", "no")
    assert client.post("/requests/1/run").status_code == 409
    assert client.get("/requests").json()[0]["reason"] == "no"
    assert started == []


def test_an_approved_request_whose_run_cant_start_keeps_its_approval(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Harness, "run", lambda self, spec, role: pytest.fail("ran"))
    client = _client(root)
    client.post("/requests", json={"system": "logreg", "dataset": 31, "seed": 0})
    approvals.SqliteRequests(root / approvals.STORE).move(1, "pending", "approved")
    with Harness(root).locked():  # a batch holds the lock
        busy = client.post("/requests/1/run")
    assert busy.status_code == 409 and busy.json()["request"] == 1
    assert client.get("/requests/1").json()["status"] == "approved"


def test_requests_are_checked_as_runs_are(root: Path) -> None:
    client = _client(root)
    assert client.post("/requests", json={"system": "v1", "dataset": 5}).status_code == 404
    malformed = client.post("/requests", json={"system": "v1", "dataset": "31"})
    assert malformed.status_code == 422
    assert client.post("/requests", json={"system": "v1", "dataset": 31, "x": 1}).status_code == 422
    assert client.get("/requests/9").status_code == 404
    assert client.get("/requests/abc").status_code == 422
    assert client.get("/requests").json() == []


def test_without_approval_mode_runs_start_as_before(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = _started(monkeypatch)
    answer = _client(root, approval=False).post(
        "/runs", json={"system": "logreg", "dataset": 31, "seed": 1}
    )
    assert answer.status_code == 202
    _wait(started)
    assert started == [("logreg", 31, 1)]


# The owner's commands


def test_the_owner_approves_or_rejects_at_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AGENTIC_ML_DATA", str(tmp_path))
    store = approvals.SqliteRequests(tmp_path / approvals.STORE)
    store.add("v1", 31, 2)
    store.add("v1", 31, 0)
    assert cli.main(["requests"]) == 0
    assert capsys.readouterr().out.count("pending") == 2
    assert cli.main(["approve", "1"]) == 0
    assert cli.main(["reject", "2", "--reason", "seed 0 ran already"]) == 0
    assert cli.main(["approve", "2"]) == 1  # decided once
    assert [(r.status, r.reason) for r in store.all()] == [
        ("approved", None),
        ("rejected", "seed 0 ran already"),
    ]
    capsys.readouterr()
    assert cli.main(["requests"]) == 0
    assert capsys.readouterr().out.strip() == "no request waits for approval"
