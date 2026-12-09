"""The local API (docs/api.md): a test per endpoint, with no Docker and no model.
The end-to-end test, with Docker and the fake model, is tests/test_api_sandbox.py."""

import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agentic_ml import api, cli
from agentic_ml.harness import freeze, runner, steps, vault
from agentic_ml.harness.runner import Harness, RunSpec
from agentic_ml.paths import REPO_ROOT
from agentic_ml.sandbox import docker

LOCAL = "http://127.0.0.1"  # the API answers only requests addressed to this machine
V1_RUN, V2_RUN = "v1.v13-1067-s0-a1", "v2-38-s1-a1"  # v2's auditor dropped T3 on this one


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A data folder holding two real run records and their traces, and nothing else."""
    for run in (V1_RUN, V2_RUN):
        source, target = REPO_ROOT / "data" / "runs" / run, tmp_path / "runs" / run
        (target / "train").mkdir(parents=True)
        shutil.copy(source / "record.json", target / "record.json")
        shutil.copy(source / "train" / "trace.jsonl", target / "train" / "trace.jsonl")
    return tmp_path


@pytest.fixture
def client(root: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(docker, "check_image", lambda: None)
    monkeypatch.setattr(docker, "remove_leftovers", lambda: None)
    monkeypatch.setattr(steps, "roles", lambda: {1067: "benchmark", 31: "dev"})
    return TestClient(api.create_app(root, prepare=lambda spec: None), base_url=LOCAL)


def test_health_says_the_service_is_up(client: TestClient) -> None:
    found = client.get("/health").json()
    assert found == {"status": "ok", "run_in_progress": False, "last_error": None}


def test_results_serves_the_results_table(client: TestClient) -> None:
    found = client.get("/results").json()
    assert found == json.loads((REPO_ROOT / "registry" / "results-benchmark.json").read_text())
    assert {"systems", "runs", "datasets"} <= set(found)


def test_runs_lists_the_records_and_narrows_them(client: TestClient) -> None:
    assert [r["run_id"] for r in client.get("/runs").json()] == [V1_RUN, V2_RUN]
    assert [r["run_id"] for r in client.get("/runs?system=v2").json()] == [V2_RUN]
    assert client.get("/runs?role=dev").json() == []


def test_one_run_is_its_record_and_nothing_else_is_a_run(client: TestClient, root: Path) -> None:
    assert client.get(f"/runs/{V2_RUN}").json() == json.loads(
        (root / "runs" / V2_RUN / "record.json").read_text())  # fmt: skip
    for wrong in ("nope", "..", "..%2F..%2Fregistry", "%2Fetc%2Fpasswd", ".hidden"):
        assert client.get(f"/runs/{wrong}").status_code == 404, wrong


def test_a_report_is_the_records_numbers_and_the_finish_result(
    client: TestClient, root: Path
) -> None:
    found = client.get(f"/runs/{V2_RUN}/report").json()
    record = json.loads((root / "runs" / V2_RUN / "record.json").read_text())
    assert (found["estimate"], found["score"]) == (record["estimate"], record["score"])
    assert found["gap"] == round(record["estimate"] - record["score"], 6)
    assert found["auditor"]["dropped"] == ["T3"]
    trace = root / "runs" / V2_RUN / "train" / "trace.jsonl"
    finish = [json.loads(line) for line in trace.read_text().splitlines()]
    accepted = [e["result"] for e in finish if e["tool"] == "finish" and "error" not in e["result"]]
    assert found["finish"] == accepted[-1]
    assert client.get("/runs/nope/report").status_code == 404


def test_a_run_starts_through_the_harness_and_answers_once_it_holds_the_lock(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    started: list[tuple[str, int, int, str]] = []

    def run(self: Harness, spec: RunSpec, role: str) -> Any:
        assert self._lock is not None  # under the run lock, as the CLI's run is
        started.append((spec.system, spec.did, spec.seed, role))

    monkeypatch.setattr(Harness, "run", run)
    answer = client.post("/runs", json={"system": "logreg", "dataset": 31, "seed": 2})
    assert answer.status_code == 202
    assert answer.json() == {"system": "logreg", "dataset": 31, "seed": 2}
    for _ in range(100):  # the run goes on in the service's own thread
        if started:
            break
        time.sleep(0.05)
    assert started == [("logreg", 31, 2, "dev")]


def test_a_refused_run_leaves_the_run_in_progress_as_it_is(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    monkeypatch.setattr(Harness, "run", lambda self, spec, role: release.wait(10))
    first = client.post("/runs", json={"system": "logreg", "dataset": 31, "seed": 0})
    second = client.post("/runs", json={"system": "logreg", "dataset": 31, "seed": 1})
    assert (first.status_code, second.status_code) == (202, 409)
    assert client.get("/health").json()["run_in_progress"]  # still the first run's
    release.set()


def test_a_run_is_refused_while_anything_holds_the_lock(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    monkeypatch.setattr(Harness, "run", lambda self, spec, role: pytest.fail("ran"))
    with Harness(root).locked():
        answer = client.post("/runs", json={"system": "logreg", "dataset": 31, "seed": 0})
    assert answer.status_code == 409
    assert "running" in answer.json()["detail"]
    assert not client.get("/health").json()["run_in_progress"]  # a refused run is none


def test_a_run_with_a_final_result_or_an_unknown_dataset_is_refused(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Harness, "is_done", lambda self, spec: True)
    monkeypatch.setattr(Harness, "run", lambda self, spec, role: pytest.fail("ran"))
    done = client.post("/runs", json={"system": "logreg", "dataset": 31, "seed": 0})
    assert done.status_code == 409 and "never repeated" in done.json()["detail"]
    assert client.post("/runs", json={"system": "logreg", "dataset": 5}).status_code == 404


def test_a_run_the_clis_checks_refuse_is_refused(root: Path) -> None:
    def refuse(spec: RunSpec) -> None:
        raise RuntimeError("Ollama isn't the version v1's record names")

    client = TestClient(api.create_app(root, prepare=refuse), base_url=LOCAL)
    answer = client.post("/runs", json={"system": "v1", "dataset": 31, "seed": 0})
    assert answer.status_code == 409 and "Ollama" in answer.json()["detail"]


def test_predict_runs_the_scoring_job_on_the_rows_and_never_loads_the_model_here(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    (root / "runs" / V2_RUN / "train" / "model.joblib").write_bytes(b"not loaded here")
    seen: dict[str, Any] = {}

    def run(command: list[str], mounts: list[docker.Mount], timeout_seconds: float) -> Any:
        seen["command"] = command
        seen["mounts"] = {m.target: m for m in mounts}
        features = pd.read_parquet(seen["mounts"]["/data/test_features.parquet"].source)
        seen["columns"] = list(features.columns)
        out = seen["mounts"]["/out"].source
        pd.DataFrame({"negative": [0.9], "sick": [0.1]}).to_parquet(out / "predictions.parquet")
        return docker.Result(0, False, 1.0, "")

    monkeypatch.setattr(docker, "run", run)
    monkeypatch.setattr("joblib.load", lambda *a, **k: pytest.fail("the API loaded a model"))
    for name in ("validate", "submit"):
        monkeypatch.setattr(vault.Vault, name, lambda *a, **k: pytest.fail("the vault"))
    rows = [{"T3": 1.2, "TSH": 0.5, "age": 40}]
    answer = client.post("/predict", json={"run_id": V2_RUN, "rows": rows})
    assert answer.status_code == 200, answer.text
    assert answer.json()["predictions"] == [{"negative": 0.9, "sick": 0.1}]
    assert seen["command"] == ["python", "-m", "agentic_ml.sandbox.jobs.predict"]
    assert seen["columns"] == ["TSH", "age"]  # T3 dropped as scoring drops it
    model = seen["mounts"]["/model/model.joblib"]
    assert model.source == root / "runs" / V2_RUN / "train" / "model.joblib" and not model.writable
    assert not any("vault" in str(m.source) or "splits" in str(m.source)
                   for m in seen["mounts"].values())  # fmt: skip


def test_predict_answers_404_without_a_model_and_409_while_a_container_runs(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    rows = [{"a": 1}]
    assert client.post("/predict", json={"run_id": V1_RUN, "rows": rows}).status_code == 404
    assert client.post("/predict", json={"run_id": "nope", "rows": rows}).status_code == 404
    (root / "runs" / V1_RUN / "train" / "model.joblib").write_bytes(b"x")

    def busy(*a: Any, **k: Any) -> Any:
        raise docker.ContainerBusy("another container is running")

    monkeypatch.setattr(docker, "run", busy)
    assert client.post("/predict", json={"run_id": V1_RUN, "rows": rows}).status_code == 409


def test_the_service_listens_only_on_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    assert api.HOST == "127.0.0.1"
    assert runner.Harness  # the CLI's harness, not a copy
    served: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **options: served.update(options))
    monkeypatch.setenv("UVICORN_HOST", "0.0.0.0")
    assert cli.main(["serve", "--port", "8123"]) == 0
    assert served == {"host": "127.0.0.1", "port": 8123}
    with pytest.raises(SystemExit):  # no option opens it to other machines
        cli.main(["serve", "--host", "0.0.0.0"])


def test_a_run_the_freezes_guard_refuses_is_refused_before_it_starts(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(role: str, now: Any, system: str = "v1") -> None:
        raise freeze.NotFrozen(f"{system}'s digests are not the frozen ones")

    monkeypatch.setattr(freeze, "require", refuse)
    monkeypatch.setattr(Harness, "run", lambda self, spec, role: pytest.fail("ran"))
    answer = client.post("/runs", json={"system": "logreg", "dataset": 1067, "seed": 0})
    assert answer.status_code == 409 and "frozen" in answer.json()["detail"]
    assert not client.get("/health").json()["run_in_progress"]


def _fake_predict(monkeypatch: pytest.MonkeyPatch, calls: list[int]) -> None:
    """A scoring container that answers one probability row per row it is given."""

    def run(command: list[str], mounts: list[docker.Mount], timeout_seconds: float) -> Any:
        found = {m.target: m.source for m in mounts}
        n = len(pd.read_parquet(found["/data/test_features.parquet"]))
        calls.append(n)
        pd.DataFrame({"negative": [0.5] * n, "sick": [0.5] * n}).to_parquet(
            found["/out"] / "predictions.parquet"
        )
        return docker.Result(0, False, 1.0, "")

    monkeypatch.setattr(docker, "run", run)


def test_predict_takes_rows_up_to_the_cap_and_refuses_one_more(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    (root / "runs" / V2_RUN / "train" / "model.joblib").write_bytes(b"x")
    calls: list[int] = []
    _fake_predict(monkeypatch, calls)
    row = {"T3": 1.2, "TSH": 0.5, "age": 40}
    at_cap = client.post("/predict", json={"run_id": V2_RUN, "rows": [row] * api.MAX_PREDICT_ROWS})
    assert at_cap.status_code == 200, at_cap.text
    assert len(at_cap.json()["predictions"]) == api.MAX_PREDICT_ROWS
    over = [row] * (api.MAX_PREDICT_ROWS + 1)
    answer = client.post("/predict", json={"run_id": V2_RUN, "rows": over})
    assert answer.status_code == 413 and "10000 at most" in answer.json()["detail"]
    assert calls == [api.MAX_PREDICT_ROWS]  # no container for the refused request


def _body(size: int) -> bytes:
    """A valid request of exactly `size` bytes: one row, padded by a text column."""
    empty = json.dumps({"run_id": V2_RUN, "rows": [{"TSH": 0.5, "pad": ""}]})
    pad = size - len(empty.encode())
    return empty.replace('"pad": ""', '"pad": "' + "x" * pad + '"').encode()


def test_predict_takes_a_body_up_to_the_byte_cap_and_refuses_one_byte_more(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    (root / "runs" / V2_RUN / "train" / "model.joblib").write_bytes(b"x")
    calls: list[int] = []
    _fake_predict(monkeypatch, calls)
    json_type = {"content-type": "application/json"}
    at_cap = _body(api.MAX_PREDICT_BYTES)
    assert len(at_cap) == api.MAX_PREDICT_BYTES
    answer = client.post("/predict", content=at_cap, headers=json_type)
    assert answer.status_code == 200, answer.text[:300]
    over = _body(api.MAX_PREDICT_BYTES + 1)
    answer = client.post("/predict", content=over, headers=json_type)
    assert answer.status_code == 413 and "bytes at most" in answer.json()["detail"]

    def chunks() -> Any:  # no declared length: the bytes sent are counted
        for start in range(0, len(over), 1 << 20):
            yield over[start : start + (1 << 20)]

    answer = client.post("/predict", content=chunks(), headers=json_type)
    assert answer.status_code == 413
    assert calls == [1]


def test_one_prediction_at_a_time_and_the_rest_of_the_api_is_not_held(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(docker, "run", lambda *a, **k: pytest.fail("a container ran"))
    busy = client.app.state.predicting  # type: ignore[attr-defined]
    with busy:
        answer = client.post("/predict", json={"run_id": V2_RUN, "rows": [{"a": 1}]})
        assert answer.status_code == 409 and "running" in answer.json()["detail"]
        assert client.get("/health").status_code == 200
    assert not busy.locked()


def _every_record(runs: Path, system: str | None, role: str | None) -> list[Any]:
    """GET /runs as it was: every record file read on each request."""
    found = []
    for path in sorted(runs.glob("*/record.json")):
        record = json.loads(path.read_text())
        if (system is None or record.get("system") == system) and (
            role is None or record.get("role") == role
        ):
            found.append(record)
    return found


def test_runs_answers_as_before_on_every_recorded_run_and_reads_each_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = REPO_ROOT / "data"
    client = TestClient(api.create_app(root, prepare=lambda spec: None), base_url=LOCAL)
    queries = [(None, None), ("v2", None), ("v1.v13", "benchmark"), (None, "dev"),
               ("flaml.v3", "dev"), ("nope", None)]  # fmt: skip
    total = len(list((root / "runs").glob("*/record.json")))
    assert total > 700  # 753 in data/runs on 4 Dec 2026
    for system, role in queries:
        params = {k: v for k, v in (("system", system), ("role", role)) if v is not None}
        assert client.get("/runs", params=params).json() == _every_record(
            root / "runs", system, role
        ), (system, role)
    index = client.app.state.index  # type: ignore[attr-defined]
    assert index.reads == total  # each record read once, over all six requests


def test_the_runs_list_follows_a_changed_a_new_and_a_removed_record(
    client: TestClient, root: Path
) -> None:
    index = client.app.state.index  # type: ignore[attr-defined]
    assert [r["run_id"] for r in client.get("/runs").json()] == [V1_RUN, V2_RUN]
    assert index.reads == 2
    client.get("/runs")
    assert index.reads == 2  # nothing changed, nothing read

    path = root / "runs" / V2_RUN / "record.json"
    record = json.loads(path.read_text())
    record["status"] = "changed"
    tmp = path.with_suffix(".tmp")  # as RunRecord.save writes
    tmp.write_text(json.dumps(record))
    tmp.replace(path)
    assert [r["status"] for r in client.get("/runs?system=v2").json()] == ["changed"]
    assert index.reads == 3

    new = root / "runs" / "logreg-31-s0-a1"
    new.mkdir()
    (new / "record.json").write_text(json.dumps({"run_id": new.name, "system": "logreg"}))
    assert [r["run_id"] for r in client.get("/runs").json()] == [new.name, V1_RUN, V2_RUN]
    shutil.rmtree(root / "runs" / V1_RUN)
    assert [r["run_id"] for r in client.get("/runs").json()] == [new.name, V2_RUN]
    assert client.get("/runs").json() == _every_record(root / "runs", None, None)


def test_only_requests_addressed_to_this_machine_are_answered(root: Path) -> None:
    app = api.create_app(root, prepare=lambda spec: None)
    for name in ("http://127.0.0.1", "http://localhost"):
        assert TestClient(app, base_url=name).get("/health").status_code == 200
    rebound = TestClient(app, base_url="http://attacker.example")  # DNS rebinding's Host
    assert rebound.get("/health").status_code == 400
    assert rebound.get("/runs").status_code == 400


def test_a_run_request_must_be_json_and_small(client: TestClient) -> None:
    plain = client.post("/runs", content=b'{"system": "logreg", "dataset": 31}',
                        headers={"content-type": "text/plain"})  # fmt: skip
    assert plain.status_code == 422  # a cross-site form can't start a run
    big = client.post("/runs", content=b"x" * (api.MAX_BODY_BYTES + 1),
                      headers={"content-type": "application/json"})  # fmt: skip
    assert big.status_code == 413
    bad = client.post("/runs", content=b"{}", headers={"content-length": "lots"})
    assert bad.status_code == 400 and "number" in bad.json()["detail"]


def test_a_run_id_is_a_whole_folder_name(client: TestClient) -> None:
    assert client.get(f"/runs/{V2_RUN}%0A").status_code == 404  # a trailing newline
    assert not api.RUN_ID.fullmatch(V2_RUN + "\n")


def test_predict_waits_for_the_run_lock_as_a_run_does(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    (root / "runs" / V2_RUN / "train" / "model.joblib").write_bytes(b"x")
    monkeypatch.setattr(docker, "run", lambda *a, **k: pytest.fail("a container ran"))
    with Harness(root).locked():  # a batch, a CLI run or this service's own run
        answer = client.post("/predict", json={"run_id": V2_RUN, "rows": [{"TSH": 1}]})
    assert answer.status_code == 409 and "predict after it" in answer.json()["detail"]


def test_predict_drops_a_dropped_column_found_in_any_row_and_hides_a_failure(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    (root / "runs" / V2_RUN / "train" / "model.joblib").write_bytes(b"x")
    seen: dict[str, Any] = {}

    def failed(command: list[str], mounts: list[docker.Mount], timeout_seconds: float) -> Any:
        found = {m.target: m.source for m in mounts}
        seen["columns"] = list(pd.read_parquet(found["/data/test_features.parquet"]).columns)
        return docker.Result(1, False, 1.0, "Traceback ... /Users/someone/secret/path")

    monkeypatch.setattr(docker, "run", failed)
    rows = [{"TSH": 1.0}, {"TSH": 2.0, "T3": 9.9}]  # T3, v2's drop, only in the second row
    answer = client.post("/predict", json={"run_id": V2_RUN, "rows": rows})
    assert seen["columns"] == ["TSH"]
    assert answer.status_code == 500 and "/Users" not in answer.text
    assert answer.json()["detail"].endswith("the service's log has its output")


def test_a_runs_error_after_its_answer_is_logged_and_shown_on_health(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(self: Harness, spec: RunSpec, role: str) -> Any:
        raise RuntimeError("the harness broke")

    monkeypatch.setattr(Harness, "run", broken)
    assert client.post("/runs", json={"system": "logreg", "dataset": 31}).status_code == 202
    for _ in range(100):
        if not client.get("/health").json()["run_in_progress"]:
            break
        time.sleep(0.05)
    assert "the harness broke" in client.get("/health").json()["last_error"]
    assert "the harness broke" in caplog.text


def test_an_unreadable_record_answers_json_without_its_path(client: TestClient, root: Path) -> None:
    (root / "runs" / V2_RUN / "record.json").write_text("{ not json")
    answer = client.get(f"/runs/{V2_RUN}")
    assert answer.status_code == 500 and str(root) not in answer.text
    assert "can't be read" in answer.json()["detail"]


def test_a_run_off_the_plans_seeds_is_refused_by_the_checks_before_a_run() -> None:
    from agentic_ml.cli.runs import prepare_run

    with pytest.raises(ValueError, match="seed 7"):
        prepare_run(RunSpec("logreg", 31, 7))


def test_a_harness_that_cant_start_answers_instead_of_hanging(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(self: Harness, root: Path) -> None:
        raise OSError("Docker isn't answering")

    monkeypatch.setattr(Harness, "__init__", unreachable)
    answer = client.post("/runs", json={"system": "logreg", "dataset": 31})
    assert answer.status_code == 500 and "couldn't start" in answer.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"system": "logreg", "dataset": 31, "seed": -1},
        {"system": "logreg", "dataset": 0},
        {"system": "logreg", "dataset": 31, "seed": "1"},  # JSON numbers only
        {"system": "logreg", "dataset": 31, "seed": True},
        {"system": "../logreg", "dataset": 31},
        {"system": "logreg", "dataset": 31, "attempt": 2},  # no field it doesn't know
    ],
)
def test_a_malformed_run_request_is_refused_before_the_clis_checks(
    body: dict[str, Any], root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[RunSpec] = []
    monkeypatch.setattr(steps, "roles", lambda: {31: "dev"})
    app = TestClient(api.create_app(root, prepare=checked.append), base_url=LOCAL)
    answer = app.post("/runs", json=body)
    assert answer.status_code == 422 and checked == []
    assert list(answer.json()) == ["detail"]


@pytest.mark.parametrize(
    "body", [{"run_id": "../" + V1_RUN, "rows": [{}]}, {"run_id": V1_RUN, "rows": [{}], "x": 1}]
)
def test_a_malformed_predict_request_is_refused_before_it_is_read(
    body: dict[str, Any], client: TestClient
) -> None:
    assert client.post("/predict", json=body).status_code == 422
