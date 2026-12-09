"""A trial with another model, in Docker with the scripted model: its run goes
through v1's own path in the sandbox, is scored by its own vault, and is named as the trial's."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from conftest import PROTOCOL_CALLS

from agentic_ml.agents import ollama
from agentic_ml.agents.model import Message, Reply, ScriptedModel, ToolCall
from agentic_ml.agents.systems import ModelSettings
from agentic_ml.data import registry, split
from agentic_ml.harness import agents, host, runner, steps
from agentic_ml.platform import trial

pytestmark = pytest.mark.docker
DID = 990003  # a dataset of the test's own, sealed here, in no registry
TRAIN = agents.train


def test_a_trials_run_is_its_own_scored_and_set_beside_the_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    rng = np.random.default_rng(3)
    x = pd.DataFrame({"a": rng.normal(size=800), "b": rng.normal(size=800)})
    y = pd.Series(np.where(x["a"] + rng.normal(size=800) > 0, "yes", "no"))
    entry = split.seal(DID, x, y, root=data)
    monkeypatch.setenv("AGENTIC_ML_DATA", str(data))
    monkeypatch.setattr(trial, "TRIALS", tmp_path / "trials")
    monkeypatch.setattr(split, "load_manifest", lambda: {DID: entry})
    monkeypatch.setattr(registry, "load_datasets", lambda role=None: [{"did": DID}])
    monkeypatch.setattr(steps, "served_as_recorded", lambda: None)  # no Ollama: the fake model
    asked: list[str] = []

    def model(self: ModelSettings, keep_alive: int) -> ScriptedModel:
        asked.append(self.name)

        def next_call(messages: Sequence[Message]) -> Reply:
            done = sum(m["role"] == "tool" for m in messages)
            name, arguments = PROTOCOL_CALLS[done]
            return Reply("", [ToolCall(name, arguments, f"c{done}")])

        return ScriptedModel(next_call)

    monkeypatch.setattr(ModelSettings, "model", model)
    monkeypatch.setattr(ollama, "unload_all", lambda: [])
    monkeypatch.setattr(host, "open_apps", lambda: None)
    monkeypatch.setattr(host, "swapouts", lambda: None)
    monkeypatch.setattr(runner.agents, "train", lambda *a, **k: TRAIN(*a, **{**k, "trials": 1}))

    def fetch(url: str, timeout: float) -> dict[str, Any]:
        if url.endswith("/api/version"):
            return {"version": "0.99.1"}
        return {"models": [{"name": "bigger:8b", "digest": "d" * 64}]}

    # no output limit: the limit swaps in its own client, and this test's is scripted
    trial.init("bigger", "bigger:8b", fetch=fetch, max_output=None)
    assert trial.run("bigger", "v1", "dev", seeds=[0]) == 0
    assert asked == ["bigger:8b"]  # the trial's model, not v1's

    folder = tmp_path / "trials" / "bigger" / "root" / "runs" / "v1.trial-bigger-990003-s0-a1"
    record = json.loads((folder / "record.json").read_text())
    assert record["system"] == "v1.trial-bigger" and record["status"] == "scored"
    assert record["model"] == "bigger:8b" and record["score"] > 0.5
    audit = (tmp_path / "trials" / "bigger" / "root" / "audit.jsonl").read_text()
    assert "submission_scored" in audit  # its own vault's log, not the published one
    assert not (data / "runs").exists() and not (data / "audit.jsonl").exists()
    assert trial.run("bigger", "v1", "dev", seeds=[0]) == 0  # a final run is never repeated
    assert len(list(folder.parent.iterdir())) == 1

    found = trial.report("bigger", published_runs=tmp_path / "none")
    assert found["summary"]["v1 dev"]["runs"] == 1
    assert found["runs"][0]["trial"] == record["score"] and found["runs"][0]["published"] is None
