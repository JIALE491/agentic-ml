"""The API end to end, with Docker and the fake model (docs/api.md): `POST
/runs` starts v1 through the CLI's own path and harness, on a sealed split of its own, with a
scripted model in Ollama's place; the run is read back through the read endpoints; and `POST
/predict` runs the scoring job on new rows in the sandbox, with the vault untouched."""

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from conftest import PROTOCOL_CALLS
from fastapi.testclient import TestClient

from agentic_ml import api
from agentic_ml.agents import ollama
from agentic_ml.agents.model import Message, Reply, ScriptedModel, ToolCall
from agentic_ml.agents.systems import ModelSettings
from agentic_ml.cli import runs
from agentic_ml.data import split
from agentic_ml.harness import agents, host, runner, steps
from agentic_ml.sandbox import docker

pytestmark = pytest.mark.docker
LOCAL = "http://127.0.0.1"  # the API answers only requests addressed to this machine
DID = 990001  # a dataset of the test's own, sealed here, in no registry
TRAIN = agents.train


def test_a_run_started_through_the_api_is_scored_read_back_and_predicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol_agent: ScriptedModel
) -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=800), "b": rng.normal(size=800)})
    y = pd.Series(np.where(x["a"] + rng.normal(size=800) > 0, "yes", "no"))
    entry = split.seal(DID, x, y, root=tmp_path)
    monkeypatch.setattr(split, "load_manifest", lambda: {DID: entry})
    monkeypatch.setattr(steps, "roles", lambda: {DID: "dev"})
    monkeypatch.setattr(steps, "served_as_recorded", lambda: None)  # no Ollama: the fake model
    monkeypatch.setattr(ModelSettings, "model", lambda self, keep_alive: protocol_agent)
    monkeypatch.setattr(ollama, "unload_all", lambda: [])  # as the v2 sandbox tests do
    monkeypatch.setattr(host, "open_apps", lambda: None)
    monkeypatch.setattr(host, "swapouts", lambda: None)
    # one trial, so the scripted agent's finish is accepted
    monkeypatch.setattr(runner.agents, "train", lambda *a, **k: TRAIN(*a, **{**k, "trials": 1}))
    client = TestClient(api.create_app(tmp_path, prepare=runs.prepare_run), base_url=LOCAL)

    answer = client.post("/runs", json={"system": "v1", "dataset": DID, "seed": 0})
    assert answer.status_code == 202, answer.text
    busy = client.post("/runs", json={"system": "v1", "dataset": DID, "seed": 1})
    assert busy.status_code == 409  # the lock is the run's while it goes on
    for _ in range(1200):
        if not client.get("/health").json()["run_in_progress"]:
            break
        time.sleep(1)
    listed = client.get("/runs?system=v1.v14").json()
    assert [r["status"] for r in listed] == ["scored"], listed
    run_id = listed[0]["run_id"]
    report = client.get(f"/runs/{run_id}/report").json()
    assert report["score"] > 0.5 and report["finish"] is not None
    assert report["agent_ended"] == "finished"
    events = [json.loads(line)["event"] for line in
              (tmp_path / "audit.jsonl").read_text().splitlines()]  # fmt: skip
    assert events == ["test_features_mounted", "labels_read", "submission_scored"]

    rows: list[dict[str, Any]] = x.head(5).to_dict(orient="records")
    predicted = client.post("/predict", json={"run_id": run_id, "rows": rows})
    assert predicted.status_code == 200, predicted.text
    found = pd.DataFrame(predicted.json()["predictions"])
    assert list(found.columns) == ["no", "yes"] and len(found) == 5
    assert np.allclose(found.sum(axis=1), 1.0)
    after = (tmp_path / "audit.jsonl").read_text().splitlines()
    assert len(after) == len(events)  # predict read nothing from the vault


def test_a_run_cancelled_through_the_api_is_the_harnesss_stop_and_runs_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DELETE mid-training stops the container at the watcher's next poll; the record
    is the harness's stop, not a result; the same run then starts again and is scored."""
    rng = np.random.default_rng(1)
    x = pd.DataFrame({"a": rng.normal(size=800), "b": rng.normal(size=800)})
    y = pd.Series(np.where(x["a"] + rng.normal(size=800) > 0, "yes", "no"))
    entry = split.seal(DID, x, y, root=tmp_path)
    cancel_file = tmp_path / "runs" / "v1.v14-990001-s0-a1" / runner.CANCEL_FILE

    waited: list[bool] = []

    def next_call(messages: Sequence[Message]) -> Reply:
        done = sum(m["role"] == "tool" for m in messages)
        if done == 2 and not waited:  # the first attempt waits, as a slow model would
            waited.append(True)
            for _ in range(600):
                if cancel_file.exists():
                    time.sleep(3)  # the watcher's poll stops the container meanwhile
                    break
                time.sleep(0.1)
        name, arguments = PROTOCOL_CALLS[done]
        return Reply("", [ToolCall(name, arguments, f"c{done}")])

    model = ScriptedModel(next_call)
    monkeypatch.setattr(split, "load_manifest", lambda: {DID: entry})
    monkeypatch.setattr(steps, "roles", lambda: {DID: "dev"})
    monkeypatch.setattr(steps, "served_as_recorded", lambda: None)
    monkeypatch.setattr(ModelSettings, "model", lambda self, keep_alive: model)
    monkeypatch.setattr(ollama, "unload_all", lambda: [])
    monkeypatch.setattr(host, "open_apps", lambda: None)
    monkeypatch.setattr(host, "swapouts", lambda: None)
    monkeypatch.setattr(runner, "stop_model_runner", lambda: None)  # never this Mac's Ollama
    monkeypatch.setattr(docker, "WATCH_POLL_SECONDS", 0.5)
    monkeypatch.setattr(api, "EVENTS_POLL_SECONDS", 0.2)
    monkeypatch.setattr(runner.agents, "train", lambda *a, **k: TRAIN(*a, **{**k, "trials": 1}))
    client = TestClient(api.create_app(tmp_path, prepare=runs.prepare_run), base_url=LOCAL)

    def wait_done() -> None:
        for _ in range(1200):
            if not client.get("/health").json()["run_in_progress"]:
                return
            time.sleep(1)

    assert client.post("/runs", json={"system": "v1", "dataset": DID, "seed": 0}).status_code == 202
    for _ in range(600):
        if (cancel_file.parent / "agent" / "calls.jsonl").is_file():
            break
        time.sleep(0.1)
    answer = client.delete("/runs/v1.v14-990001-s0-a1")
    assert answer.status_code == 202, answer.text
    with client.stream("GET", "/runs/v1.v14-990001-s0-a1/events") as stream:
        text = "".join(stream.iter_text())
    wait_done()
    end = json.loads(text.strip().split("\n\n")[-1].split("data: ", 1)[1])
    assert end["status"] == "harness_failed"
    record = client.get("/runs/v1.v14-990001-s0-a1").json()
    assert record["status"] == "harness_failed" and record["error"] == runner.CANCELLED
    assert record["score"] is None
    assert client.delete("/runs/v1.v14-990001-s0-a1").status_code == 409
    assert (
        not (tmp_path / "audit.jsonl").exists()
        or "submission_scored" not in (tmp_path / "audit.jsonl").read_text()
    )  # the vault never scored it

    assert client.post("/runs", json={"system": "v1", "dataset": DID, "seed": 0}).status_code == 202
    wait_done()
    again = client.get("/runs/v1.v14-990001-s0-a2").json()
    assert again["status"] == "scored", again
