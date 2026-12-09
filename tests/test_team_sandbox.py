"""v2 in the real sandbox: the auditor's own server, the binding drop, v1's agent after it, and a
replay of the whole run from its two call logs. Run with `pytest -m docker`."""

import importlib.util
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
from agentic_ml.agents.systems import ModelSettings, agent
from agentic_ml.core.run_record import RunRecord
from agentic_ml.data.pairs import COLUMN
from agentic_ml.data.split import seal, split_paths
from agentic_ml.evaluation import criteria
from agentic_ml.harness import host, replay, runner
from agentic_ml.harness.audit import AuditLog
from agentic_ml.harness.runner import Harness, RunSpec
from agentic_ml.harness.vault import SplitInfo, Vault
from agentic_ml.harness.versions import v1_code_digest
from agentic_ml.paths import REPO_ROOT
from agentic_ml.sandbox import docker
from agentic_ml.team import auditor, run_stage, v2
from agentic_ml.team import cases as team_cases
from agentic_ml.team import leak_cases as team_leaks
from agentic_ml.team import replay as team_replay

pytestmark = pytest.mark.docker
AFTER = "Recorded at follow-up, after the outcome was known."
COMPARE = REPO_ROOT / "scripts" / "compare_runs.py"
TRAIN = v2.train  # v2's own, before any test scripts it


def team_model() -> ScriptedModel:
    """The auditor flags the column its description puts after the outcome; then v1's agent
    runs the protocol to finish."""

    def next_call(messages: Sequence[Message]) -> Reply:
        done = sum(m["role"] == "tool" for m in messages)
        if messages[0]["content"] == auditor.role():
            if done == 0:
                return Reply("", [ToolCall("audit", {}, "a0")])
            flag = {"flagged": [{"column": "late", "reason": "recorded after the outcome"}]}
            return Reply("", [ToolCall("record_audit", flag, "a1")])
        name, arguments = PROTOCOL_CALLS[done]
        return Reply("", [ToolCall(name, arguments, f"c{done}")])

    return ScriptedModel(next_call)


def test_v2_runs_the_auditor_drops_its_flags_and_replays_exactly(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    x["late"] = x["a"] + 1.5 * rng.normal(size=500)  # weaker than a: no numeric evidence
    signal = x["a"] + x["b"] + rng.normal(size=500)  # a and b alike: neither leads
    x.assign(__target__=np.where(signal > 0, "yes", "no")).to_parquet(tmp_path / "train.parquet")
    (tmp_path / "d.json").write_text(json.dumps({"late": AFTER}))

    def run(out: Path, model: object) -> v2.V2Stage:
        (out / "train").mkdir(parents=True)
        return v2.train(ModelSettings("scripted"), train_split=tmp_path / "train.parquet",
                        out=out, seed=0, grace_seconds=30, model=model,  # type: ignore[arg-type]
                        descriptions=tmp_path / "d.json", cutoff_seconds=600,
                        trials=1)  # fmt: skip

    first = run(tmp_path / "run", team_model())
    assert first.audit.outcome.flagged == ["late"]
    assert first.agent is not None and first.agent.outcome.ended == "finished"
    assert "late" not in pd.read_parquet(tmp_path / "run" / "split" / "train.parquet").columns
    audit_trace = (tmp_path / "run" / "auditor" / "train" / "trace.jsonl").read_text()
    assert [json.loads(line)["tool"] for line in audit_trace.splitlines()] == [
        "audit",
        "record_audit",
    ]
    assert first.model_calls == 2 + first.agent.outcome.model_calls

    logs = [tmp_path / "run" / "auditor" / "agent" / "calls.jsonl",
            tmp_path / "run" / "agent" / "calls.jsonl"]  # fmt: skip
    (tmp_path / "calls.jsonl").write_text("".join(p.read_text() for p in logs))
    model = replay.InOrder(tmp_path / "calls.jsonl", "scripted", {})
    run(tmp_path / "again", model)
    assert (model.answered, model.recorded) == (first.model_calls, first.model_calls)
    for trace in ("auditor/train/trace.jsonl", "train/trace.jsonl"):
        a, b = (
            (d / trace).read_text().splitlines() for d in (tmp_path / "run", tmp_path / "again")
        )
        assert [replay.timeless(json.loads(x)) for x in a] == [
            replay.timeless(json.loads(x)) for x in b]  # fmt: skip


def scripted_team(flag: list[str]) -> ScriptedModel:
    """The auditor flags `flag`, then v1's agent runs the protocol to finish."""

    def next_call(messages: Sequence[Message]) -> Reply:
        done = sum(m["role"] == "tool" for m in messages)
        if messages[0]["content"] == auditor.role():
            if done == 0:
                return Reply("", [ToolCall("audit", {}, "a0")])
            flagged = [{"column": c, "reason": "recorded after the outcome"} for c in flag]
            return Reply("", [ToolCall("record_audit", {"flagged": flagged}, "a1")])
        name, arguments = PROTOCOL_CALLS[done]
        return Reply("", [ToolCall(name, arguments, f"c{done}")])

    return ScriptedModel(next_call)


def v2_run_through_scoring(
    root: Path, monkeypatch: pytest.MonkeyPatch, flag: list[str]
) -> tuple[Harness, RunRecord]:
    """One v2 run through the harness's own path, training to scoring, on a sealed split: the
    scripted auditor and agent in place of the model, and the real image. With a flag, the split
    holds a leak named `late`; without one, nothing the tools would flag."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600)})
    labels = pd.Series(np.where(x["a"] + x["b"] + rng.normal(size=600) > 0, "yes", "no"))
    if flag:  # the outcome, as a leak would hold it, so the tools flag it too
        x["late"] = (labels == "yes") + 0.05 * rng.normal(size=600)
    entry = seal(3, x, labels, root=root)
    harness = Harness.__new__(Harness)
    harness.root, harness.runs, harness.prefix = root, root / "runs", ""
    harness.audit = AuditLog(root / "audit.jsonl")
    harness.vault = Vault(root, harness.audit, {3: SplitInfo(entry["classes"], entry["n_test"])})
    harness.manifest = {3: entry}
    harness.git_commit, harness.image_id, harness.image_recipe = "test", "test", {}
    harness._lock = object()  # type: ignore[assignment]
    monkeypatch.setattr(ollama, "unload_all", lambda: [])
    monkeypatch.setattr(host, "open_apps", lambda: None)
    monkeypatch.setattr(host, "swapouts", lambda: None)
    train = v2.train

    def scripted(*args: Any, **kwargs: Any) -> v2.V2Stage:
        model = scripted_team(flag)
        # under v1's model's name and settings, as a real run records its requests' keys
        settings = agent("v1").model
        model.name = settings.name  # type: ignore[misc]
        model.settings = settings.model(0).settings  # type: ignore[method-assign]
        return train(*args, **{**kwargs, "model": model, "trials": 1})

    monkeypatch.setattr(run_stage.v2, "train", scripted)
    record = harness.run(RunSpec("v2", 3, 0, cutoff_seconds=600), "dev")
    return harness, record


def test_v2_scores_a_run_whose_auditor_dropped_a_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness, record = v2_run_through_scoring(tmp_path, monkeypatch, ["late"])

    assert record.status == "scored", (record.failure, record.error, record.steps[-3:])
    assert record.score is not None and record.score > 0.5
    assert record.auditor is not None and record.auditor["dropped"] == ["late"]
    steps = [s.split(" ", 1)[1] for s in record.steps]
    assert "scoring container launched with the test features, without late" in steps
    assert not list(tmp_path.glob(".scoring-*"))  # the test features' copy is gone
    events = [e["event"] for e in harness.audit.events()]
    assert events == ["test_features_mounted", "labels_read", "submission_scored"]
    # Every prompt came before scoring: the steps in the criteria's order, and the two call logs
    # holding exactly the model calls the record counts, the auditor's and the agent's.
    run_dir = tmp_path / "runs" / record.run_id
    assert criteria.prompts_before_scoring(record, run_dir)["steps_in_order"]
    logged = sum(
        len((run_dir / log).read_text().splitlines())
        for log in ("auditor/agent/calls.jsonl", "agent/calls.jsonl")
    )
    assert logged == record.model_calls and record.auditor["model_calls"] == 2


def test_v2_with_nothing_dropped_scores_on_the_sealed_test_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mounted: list[Path] = []
    real = docker.run

    def watched(command: Sequence[str], mounts: Sequence[docker.Mount], **kwargs: Any
                ) -> docker.Result:  # fmt: skip
        mounted.extend(m.source for m in mounts if m.target == "/data/test_features.parquet")
        return real(command, mounts, **kwargs)

    monkeypatch.setattr(runner.docker, "run", watched)
    _, record = v2_run_through_scoring(tmp_path, monkeypatch, [])

    assert record.status == "scored", (record.failure, record.error, record.steps[-3:])
    assert record.auditor is not None and not record.auditor["dropped"]
    steps = [s.split(" ", 1)[1] for s in record.steps]
    assert "scoring container launched with the test features" in steps
    assert mounted == [split_paths(3, tmp_path).test_features]


def pair_team(auditor_flags: bool) -> ScriptedModel:
    """v2's auditor flags the planted column or keeps it; then v1's agent, v2's or v1's own,
    keeps every column, runs its baseline and commits."""
    keep = [{"column": c, "reason": "honest"} for c in ("a", "b", COLUMN)]
    script = [(n, {"flagged": [], "kept": keep} if n == "record_audit" else a)
              for n, a in PROTOCOL_CALLS]  # fmt: skip

    def next_call(messages: Sequence[Message]) -> Reply:
        done = sum(m["role"] == "tool" for m in messages)
        if messages[0]["content"] == auditor.role():
            if done == 0:
                return Reply("", [ToolCall("audit", {}, "a0")])
            flagged = [{"column": COLUMN, "reason": "after the outcome"}] if auditor_flags else []
            return Reply("", [ToolCall("record_audit", {"flagged": flagged}, "a1")])
        return Reply("", [ToolCall(*script[done], f"c{done}")])

    return ScriptedModel(next_call)


def pair_host(root: Path) -> None:
    """A dev host whose two real columns carry the same signal, so neither leads and the tools
    flag no real column: what v2's auditor keeps, v1's agent sees."""
    rng = np.random.default_rng(2)
    x = pd.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600)})
    labels = np.where(x["a"] + x["b"] + rng.normal(size=600) > 0, "yes", "no")
    seal(3, x, pd.Series(labels), root=root)


@pytest.mark.parametrize("half", ["before", "after"])
@pytest.mark.parametrize("system", ["v1", "v2"])
def test_a_pair_case_runs_both_halves_for_each_system(
    tmp_path: Path, system: str, half: str
) -> None:
    pair_host(tmp_path)

    summary = team_cases.run_case(
        system, ModelSettings("scripted"), did=3, half=half, seed=0, level=0.5,  # type: ignore[arg-type]
        root=tmp_path, out=tmp_path / "case", model=pair_team(auditor_flags=False),
    )  # fmt: skip

    # The agent, alone or after an auditor that kept the column, runs past its baseline model
    # until it commits its features.
    assert summary["committed"] is True and summary["kept"] is True
    tools = [json.loads(line)["tool"] for line in
             (tmp_path / "case" / "train" / "trace.jsonl").read_text().splitlines()]  # fmt: skip
    assert tools.index("baseline") < tools.index("commit_features") == len(tools) - 1
    assert summary["handled"] is (half == "before")
    if system == "v2":  # the auditor's flag and the agent's own, recorded apart
        assert (summary["auditor_flagged"], summary["agent_flagged"]) == (False, False)
        assert team_cases.flags(summary) == (False, False)
    else:
        assert "auditor_flagged" not in summary and team_cases.flags(summary) == (None, False)


def test_a_v2_pair_case_whose_auditor_flags_the_column_drops_it_before_the_agent(
    tmp_path: Path,
) -> None:
    pair_host(tmp_path)
    summary = team_cases.run_case(
        "v2", ModelSettings("scripted"), did=3, half="after", seed=0, level=0.5,
        root=tmp_path, out=tmp_path / "case", model=pair_team(auditor_flags=True),
    )  # fmt: skip
    assert (summary["auditor_flagged"], summary["agent_flagged"]) == (True, None)
    assert (summary["flagged"], summary["kept"], summary["handled"]) == (True, False, True)
    assert COLUMN not in pd.read_parquet(tmp_path / "case" / "split" / "train.parquet").columns


@pytest.mark.parametrize("role", ["leak", "decoy"])
def test_a_v2_leak_case_ends_at_the_auditors_record_audit(tmp_path: Path, role: str) -> None:
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    train["__target__"] = np.where(train["a"] + rng.normal(size=500) > 0, "yes", "no")
    record = Reply("", [ToolCall("record_audit", {"flagged": []}, "a1")])
    model = ScriptedModel([Reply("", [ToolCall("audit", {}, "a0")]), record])
    summary = team_leaks.run_case(
        ModelSettings("scripted"),
        train,
        did=3,
        kind="copy",
        role=role,
        out=tmp_path / "case",
        model=model,
    )  # type: ignore[arg-type]

    assert summary["system"] == "v2" and summary["ended"] == team_leaks.ENDED
    assert summary["model_calls"] == 2 and not summary["harness_failed"]
    assert summary["flagged"] is (role == "leak")  # a copy of the target: the tools flag it
    assert json.loads((tmp_path / "case" / "summary.json").read_text()) == summary


def test_a_v2_run_rebuilt_from_its_tracked_files_alone_replays_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As the clone test does: a clone holds only the tracked files of a run, and the replay
    answers both call logs from them, then passes the replay rule (scripts/compare_runs.py)."""
    _, record = v2_run_through_scoring(tmp_path, monkeypatch, ["late"])
    run_dir = tmp_path / "runs" / record.run_id
    clone = tmp_path / "clone" / record.run_id
    tracked = ["record.json", "agent/calls.jsonl", "agent/transcript.json", "train/trace.jsonl",
               "auditor/agent/calls.jsonl", "auditor/agent/transcript.json",
               "auditor/train/trace.jsonl"]  # fmt: skip
    for name in tracked:
        (clone / name).parent.mkdir(parents=True, exist_ok=True)
        (clone / name).write_bytes((run_dir / name).read_bytes())
    here = v1_code_digest()
    recipe = {"commit": "clone", "v1_code": here, "lockfile": "lock"}
    # the replay's own model, the call logs, with the run's one trial
    monkeypatch.setattr(team_replay.v2, "train", lambda *a, **k: TRAIN(*a, **{**k, "trials": 1}))

    out = tmp_path / "replay"
    report = team_replay.replay(RunRecord.load(clone / "record.json"), clone, out, tmp_path,
                                {"v1_code": here, "lockfile": "lock", "base": None}, recipe,
                                here)  # fmt: skip

    assert report["matches"] and report["exact"], report
    assert report["auditor"]["flagged"] == ["late"]
    spec = importlib.util.spec_from_file_location("compare_runs", COMPARE)
    assert spec is not None and spec.loader is not None
    compare_runs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare_runs)
    assert compare_runs.compare(clone, out) is None
