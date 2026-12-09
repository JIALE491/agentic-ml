"""Resuming a stopped run from its call log, in Docker with the scripted model:
a run stopped after its third call and resumed ends exactly as the same run left alone."""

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
from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import split
from agentic_ml.harness import agents, host, replay, runner, steps
from agentic_ml.harness.runner import Harness, RunSpec
from agentic_ml.platform import resume

pytestmark = pytest.mark.docker
DID = 990002  # a dataset of the test's own, sealed here, in no registry
TRAIN = agents.train
SPEC = RunSpec("v1", DID, 0)


class Stopped(BaseException):
    """The process ending mid-run: nothing in the run catches it, as nothing catches a kill."""


def _model(stop_at: int | None) -> ScriptedModel:
    def next_call(messages: Sequence[Message]) -> Reply:
        done = sum(m["role"] == "tool" for m in messages)
        if done == stop_at:
            raise Stopped
        name, arguments = PROTOCOL_CALLS[done]
        return Reply("", [ToolCall(name, arguments, f"c{done}")])

    return ScriptedModel(next_call)


def _data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(2)
    x = pd.DataFrame({"a": rng.normal(size=800), "b": rng.normal(size=800)})
    return x, pd.Series(np.where(x["a"] + rng.normal(size=800) > 0, "yes", "no"))


def _setup(roots: list[Path], monkeypatch: pytest.MonkeyPatch, models: list[ScriptedModel]) -> None:
    entries = [split.seal(DID, *_data(), root=root) for root in roots]
    assert all(e == entries[0] for e in entries)  # the same sealed files in each root
    monkeypatch.setattr(split, "load_manifest", lambda: {DID: entries[0]})
    monkeypatch.setattr(steps, "roles", lambda: {DID: "dev"})
    monkeypatch.setattr(ModelSettings, "model", lambda self, keep_alive: models.pop(0))
    monkeypatch.setattr(ollama, "unload_all", lambda: [])
    monkeypatch.setattr(host, "open_apps", lambda: None)
    monkeypatch.setattr(host, "swapouts", lambda: None)
    monkeypatch.setattr(runner.agents, "train", lambda *a, **k: TRAIN(*a, **{**k, "trials": 1}))


TIMES = {"started", "estimate_locked_at", "scored_at", "steps", "train_seconds", "run_id",
         "model_seconds", "reload_seconds", "error", "git_commit", "image_id",
         "estimate_sha256",  # the hash covers the run id and the time it was locked
         "peak_memory_mb"}  # measured by Docker: it moves between any two runs  # fmt: skip


def _what(root: Path, run_id: str) -> tuple[dict[str, Any], list[Any], Any]:
    """A run's record, trace and estimate, all but times, ids and measurements."""
    folder = root / "runs" / run_id
    record = RunRecord.load(folder / "record.json").model_dump()
    trace = [
        json.loads(line) for line in (folder / "train" / "trace.jsonl").read_text().splitlines()
    ]
    kept = [{k: e[k] for k in ("call", "tool", "arguments", "result")} for e in trace]
    estimate = replay.timeless(json.loads((folder / "train" / "estimate.json").read_text()))
    return {k: v for k, v in record.items() if k not in TIMES}, kept, estimate


def test_a_run_stopped_and_resumed_ends_as_the_same_run_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alone, stopped = tmp_path / "alone", tmp_path / "stopped"
    models = [_model(None), _model(3), _model(None)]
    _setup([alone, stopped], monkeypatch, models)
    with Harness(alone).locked() as harness:
        assert harness.run(SPEC, "dev").status == "scored"

    harness = Harness(stopped)
    with pytest.raises(Stopped), harness.locked():
        harness.run(SPEC, "dev")
    first = stopped / "runs" / "v1.v14-990002-s0-a1"
    assert RunRecord.load(first / "record.json").status == "started"  # as a killed process left it
    with harness.locked():  # the next harness closes it as its own failure
        record = resume.resume(harness, SPEC, "dev")
    assert record.run_id == "v1.v14-990002-s0-a2" and record.status == "scored"
    found = json.loads((stopped / "runs" / record.run_id / resume.SUMMARY).read_text())
    assert found == {"resumed": "v1.v14-990002-s0-a1", "run_id": record.run_id,
                     "status": "scored", "logged": 3, "from_log": 3, "left_log_at": 4,
                     "why": "the log ended"}  # fmt: skip
    logged = resume.logged(first / "agent" / "calls.jsonl")
    again = resume.logged(stopped / "runs" / record.run_id / "agent" / "calls.jsonl")
    assert [(e["key"], e["reply"]) for e in logged] == [(e["key"], e["reply"]) for e in again[:3]]
    assert _what(stopped, record.run_id) == _what(alone, "v1.v14-990002-s0-a1")
    assert models == []
