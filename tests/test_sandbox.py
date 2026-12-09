"""The sandbox's locks, checked against the real image. Run with `pytest -m docker`."""

import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import PROTOCOL_CALLS

from agentic_ml.agents.calls import Replayed
from agentic_ml.agents.model import Message, Reply, ScriptedModel, Served, ToolCall
from agentic_ml.agents.systems import ModelSettings
from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import pairs
from agentic_ml.data.split import seal, split_paths
from agentic_ml.harness import agents, cases, leak_cases, replay
from agentic_ml.harness.audit import AuditLog
from agentic_ml.harness.runner import Harness
from agentic_ml.harness.vault import SplitInfo, Vault
from agentic_ml.sandbox import docker
from agentic_ml.tools import mcp

pytestmark = pytest.mark.docker


def python(code: str, mounts: list[docker.Mount] | None = None) -> docker.Result:
    return docker.run(["python", "-c", code], mounts or [], timeout_seconds=60)


def test_no_network() -> None:
    result = python("import socket; socket.create_connection(('1.1.1.1', 80), timeout=3)")
    assert result.returncode != 0
    assert "unreachable" in result.stderr.lower() or "OSError" in result.stderr


def test_root_filesystem_is_read_only() -> None:
    result = python("open('/opt/agentic/x', 'w')")
    assert result.returncode != 0 and "Read-only file system" in result.stderr


def test_runs_as_an_unprivileged_user() -> None:
    assert python("import os, sys; sys.exit(0 if os.getuid() != 0 else 1)").ok


def test_memory_and_cpu_caps() -> None:
    code = (
        "import sys; mem = open('/sys/fs/cgroup/memory.max').read().strip();"
        " cpu = open('/sys/fs/cgroup/cpu.max').read().split();"
        " sys.exit(0 if mem == str(3 * 2**30) and int(cpu[0]) == 4 * int(cpu[1]) else 1)"
    )
    assert python(code).ok


def test_read_only_mounts_stay_read_only(tmp_path: Path) -> None:
    data = tmp_path / "train.parquet"
    data.write_text("x")
    result = python("open('/data/train.parquet', 'a')", [docker.Mount(data, "/data/train.parquet")])
    assert result.returncode != 0 and "Read-only file system" in result.stderr


def test_out_of_memory_is_reported_as_such() -> None:
    result = python("x = b'x' * (4 * 2**30)")
    assert result.oom_killed and not result.ok


def test_a_job_exiting_125_still_counts_as_started() -> None:
    result = python("import sys; sys.exit(125)")
    assert result.started and result.returncode == 125 and not result.ok


def test_a_container_docker_cannot_start_is_reported(tmp_path: Path) -> None:
    missing = docker.Mount(tmp_path / "missing.parquet", "/data/train.parquet")
    result = python("pass", [missing])
    assert not result.started and not result.ok


def test_the_no_llm_baseline_runs_in_the_sandbox_and_its_model_scores(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=600), "c": pd.Categorical(rng.choice(list("pq"), 600))})
    y = np.where(x["a"] + rng.normal(size=600) > 0, "yes", "no")
    x.iloc[:500].assign(__target__=y[:500]).to_parquet(tmp_path / "train.parquet")
    x.iloc[500:].to_parquet(tmp_path / "test_features.parquet")
    out, score = tmp_path / "out", tmp_path / "score"
    out.mkdir()
    score.mkdir()

    command = ["python", "-m", "agentic_ml.sandbox.jobs.nollm", "--seed", "0",
               "--threads", str(docker.THREADS), "--trials", "20"]  # fmt: skip
    mounts = [docker.Mount(tmp_path / "train.parquet", "/data/train.parquet"),
              docker.Mount(out, "/out", writable=True)]  # fmt: skip
    trained = docker.run(command, mounts, timeout_seconds=300)
    assert trained.ok, trained.stderr[-2000:]
    assert 0.5 < json.loads((out / "estimate.json").read_text())["estimate"] <= 1

    mounts = [docker.Mount(out / "model.joblib", "/model/model.joblib"),
              docker.Mount(tmp_path / "test_features.parquet", "/data/test_features.parquet"),
              docker.Mount(score, "/out", writable=True)]  # fmt: skip
    scored = docker.run(["python", "-m", "agentic_ml.sandbox.jobs.predict"], mounts, 120)
    assert scored.ok, scored.stderr[-2000:]
    predictions = pd.read_parquet(score / "predictions.parquet")
    assert list(predictions.columns) == ["no", "yes"]
    assert len(predictions) == 100


def test_the_no_llm_baseline_on_a_trial_budget_repeats_exactly(tmp_path: Path) -> None:
    """A work budget leaves time nothing to decide, so two runs give the same model file."""
    rng = np.random.default_rng(1)
    x = pd.DataFrame({"a": rng.normal(size=500), "c": pd.Categorical(rng.choice(list("pq"), 500))})
    x.assign(__target__=np.where(x["a"] + rng.normal(size=500) > 0, "yes", "no")).to_parquet(
        tmp_path / "train.parquet"
    )
    command = ["python", "-m", "agentic_ml.sandbox.jobs.nollm", "--seed", "0",
               "--threads", str(docker.THREADS), "--trials", "10"]  # fmt: skip
    models = []
    for run in ("a", "b"):
        out = tmp_path / run
        out.mkdir()
        mounts = [docker.Mount(tmp_path / "train.parquet", "/data/train.parquet"),
                  docker.Mount(out, "/out", writable=True)]  # fmt: skip
        trained = docker.run(command, mounts, timeout_seconds=300)
        assert trained.ok, trained.stderr[-2000:]
        models.append((out / "model.joblib").read_bytes())
    assert models[0] == models[1]


def test_an_agent_drives_the_tool_server_in_the_sandbox_to_finish(
    tmp_path: Path, protocol_agent: ScriptedModel
) -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=500), "c": pd.Categorical(rng.choice(list("pq"), 500))})
    x.assign(__target__=np.where(x["a"] + rng.normal(size=500) > 0, "yes", "no")).to_parquet(
        tmp_path / "train.parquet"
    )
    out = tmp_path / "out"
    out.mkdir()

    stage = agents.train(
        ModelSettings("scripted"),
        "v1",
        train_split=tmp_path / "train.parquet",
        out=out,
        agent_dir=tmp_path / "agent",
        seed=0,
        grace_seconds=30,
        model=protocol_agent,
        cutoff_seconds=300,
        trials=1,  # the baseline spends it, so finish is accepted
    )

    assert stage.result.ok, stage.result.stderr[-2000:]
    assert (stage.outcome.ended, stage.outcome.refused_calls) == ("finished", 0)
    assert 0.5 < json.loads((out / "estimate.json").read_text())["estimate"] <= 1
    trace = [json.loads(line)["tool"] for line in (out / "trace.jsonl").read_text().splitlines()]
    assert trace[0] == "describe_task" and trace[-1] == "finish"
    assert len((tmp_path / "agent" / "calls.jsonl").read_text().splitlines()) == len(trace)


def test_the_tool_server_in_the_sandbox_says_which_calls_would_fit_a_model(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=200)})
    x.assign(__target__=np.where(x["a"] > 0, "yes", "no")).to_parquet(tmp_path / "train.parquet")
    out = tmp_path / "out"
    out.mkdir()
    command = ["python", "-m", agents.TOOL_SERVER, "--seed", "0", "--threads", "1"]
    mounts = [docker.Mount(tmp_path / "train.parquet", "/data/train.parquet"),
              docker.Mount(out, "/out", writable=True)]  # fmt: skip
    session = docker.Session(command, mounts=mounts, timeout_seconds=120)
    try:
        client = mcp.Client(session.send, session.receive)
        client.initialize(60)
        # a failed check would raise here: the loop's fallback, unloading anyway, hides it
        assert client.fits("audit", {}, 30)
        assert not client.fits("baseline", {}, 30)  # refused before record_audit
    finally:
        session.close()
    assert not (out / "trace.jsonl").exists()  # the checks reached no trace


def test_a_check_is_scored_through_the_vault_like_a_run(
    tmp_path: Path, protocol_agent: ScriptedModel
) -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=600), "c": pd.Categorical(rng.choice(list("pq"), 600))})
    y = pd.Series(np.where(x["a"] + rng.normal(size=600) > 0, "yes", "no"))
    entry = seal(3, x, y, root=tmp_path)
    harness = Harness.__new__(Harness)  # the vault and audit log of a sealed split here
    harness.root, harness.audit = tmp_path, AuditLog(tmp_path / "audit.jsonl")
    info = SplitInfo(entry["classes"], entry["n_test"])
    harness.vault = Vault(tmp_path, harness.audit, {3: info})
    out = tmp_path / "check"
    (out / "train").mkdir(parents=True)

    stage = agents.train(
        ModelSettings("scripted"),
        "v1",
        train_split=split_paths(3, tmp_path).train,
        out=out / "train",
        agent_dir=out / "agent",
        seed=0,
        grace_seconds=30,
        model=protocol_agent,
        cutoff_seconds=300,
        trials=1,  # the baseline spends it, so finish is accepted
    )
    assert stage.outcome.ended == "finished", stage.result.stderr[-2000:]
    steps: list[str] = []
    model = out / "train" / "model.joblib"
    scoring = harness.score(out.name, 3, model, out / "score", steps.append)

    assert scoring.failure is None, scoring.failure
    assert scoring.score is not None and scoring.score > 0.5
    events = [e["event"] for e in harness.audit.events()]
    assert events == ["test_features_mounted", "labels_read", "submission_scored"]


def test_a_recorded_agent_run_replays_in_the_image(
    tmp_path: Path, protocol_agent: ScriptedModel
) -> None:
    rng = np.random.default_rng(1)
    x = pd.DataFrame({"a": rng.normal(size=800), "c": pd.Categorical(rng.choice(list("pq"), 800))})
    x.assign(__target__=np.where(x["a"] + rng.normal(size=800) > 0, "yes", "no")).to_parquet(
        tmp_path / "train.parquet"
    )
    run, again = tmp_path / "run", tmp_path / "again"
    (run / "train").mkdir(parents=True)
    (again / "train").mkdir(parents=True)

    def stage(out: Path, model: Served) -> agents.AgentStage:
        return agents.train(
            ModelSettings("scripted"), "v1",
            train_split=tmp_path / "train.parquet", out=out / "train", agent_dir=out / "agent",
            seed=0, grace_seconds=30, model=model, cutoff_seconds=300, trials=1,
        )  # fmt: skip

    recorded = stage(run, protocol_agent)
    assert recorded.outcome.ended == "finished", recorded.result.stderr[-2000:]
    model = Replayed(run / "agent" / "calls.jsonl", "scripted", {})
    replayed = stage(again, model)  # no recorded clock: nothing the run decided needed time

    r = RunRecord(run_id="v1-x-s0-a1", system="v1", dataset_id=0, role="dev", seed=0,
                  budget_seconds=7200, started="2026-12-01T00:00:00+00:00",
                  agent_ended="finished")  # fmt: skip
    report = replay.compare(r, run, again, replayed.outcome.ended, model.recorded, model.answered)
    assert report["matches"], report


def test_a_phase_2_case_runs_until_the_feature_set_is_committed(tmp_path: Path) -> None:
    # a described column has evidence, so the agent decides it too: here, keeps it
    keep = [{"column": c, "reason": "honest"} for c in ("a", pairs.COLUMN)]
    script = [(n, {"flagged": [], "kept": keep} if n == "record_audit" else a)
              for n, a in PROTOCOL_CALLS]  # fmt: skip

    def next_call(messages: Sequence[Message]) -> Reply:
        done = sum(m["role"] == "tool" for m in messages)
        return Reply("", [ToolCall(*script[done], f"c{done}")])

    protocol_agent = ScriptedModel(next_call)
    rng = np.random.default_rng(2)
    x = pd.DataFrame({"a": rng.normal(size=600), "c": pd.Categorical(rng.choice(list("pq"), 600))})
    seal(3, x, pd.Series(np.where(x["a"] + rng.normal(size=600) > 0, "yes", "no")), root=tmp_path)

    summary = cases.run_case(
        ModelSettings("scripted"), "v1", did=3, half="after", seed=0,
        root=tmp_path, out=tmp_path / "case", model=protocol_agent,
    )  # fmt: skip

    assert summary["ended"] == "stopped after commit_features"
    assert (summary["committed"], summary["flagged"], summary["kept"]) == (True, False, True)
    assert summary["handled"] is False  # the scripted agent keeps every column
    assert summary["laptop_seconds"] >= summary["wall_seconds"] > 0
    assert summary["cut_results"] == 0
    lines = (tmp_path / "case" / "train" / "trace.jsonl").read_text().splitlines()
    shown = json.loads(lines[0])["result"]["column_descriptions"]
    assert shown == {pairs.COLUMN: pairs.DESCRIPTIONS["after"]}
    assert not (tmp_path / "case" / "train" / "estimate.json").exists()  # it never finished


def test_flaml_runs_on_the_work_budget_and_says_what_it_chose(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    x = pd.DataFrame({"a": rng.normal(size=400), "b": rng.normal(size=400)})
    x.assign(__target__=np.where(x["a"] + rng.normal(size=400) > 0, "yes", "no")).to_parquet(
        tmp_path / "train.parquet"
    )
    out = tmp_path / "out"
    out.mkdir()
    command = ["python", "-m", "agentic_ml.sandbox.jobs.train_baseline", "--system", "flaml",
               "--seed", "0", "--threads", str(docker.THREADS),
               "--configurations", "6"]  # fmt: skip
    mounts = [docker.Mount(tmp_path / "train.parquet", "/data/train.parquet"),
              docker.Mount(out, "/out", writable=True)]  # fmt: skip
    trained = docker.run(command, mounts, timeout_seconds=600)
    assert trained.ok, trained.stderr[-2000:]
    report = json.loads((out / "estimate.json").read_text())
    assert 0.5 < report["estimate"] <= 1
    assert report["details"]["chosen"]["learner"]


def test_a_second_container_never_starts_while_one_runs() -> None:
    session = docker.Session(["python", "-c", "import sys; sys.stdin.read()"], [], 60)
    try:
        time.sleep(2)  # let it start
        with pytest.raises(docker.ContainerBusy):
            python("pass")
    finally:
        assert session.close().ok
    assert python("pass").ok


def test_a_leak_case_runs_the_fixed_rule_through_the_sandbox(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    train = x.assign(__target__=np.where(x["a"] + rng.normal(size=300) > 0, "yes", "no"))
    summary = leak_cases.run_case(
        "nollm", None, train, did=31, kind="id", role="leak", out=tmp_path / "case", memory="page"
    )
    assert summary["ended"] == "stopped after record_audit"
    assert summary["flagged"] is True  # an id numbered in the target's order: alone, perfect
    assert summary["real_flagged"] == []  # and no real column
    assert summary["model"] is None
    assert summary["audit"]["auc_alone"] >= 0.95
    assert not (tmp_path / "case" / "train" / "model.joblib").exists()  # nothing was trained


def test_an_idle_container_is_stopped_as_hung_and_a_busy_one_runs_on(tmp_path: Path) -> None:
    watch = docker.Watch((tmp_path,), idle_seconds=4, poll_seconds=1)
    with docker.watching(watch):
        idle = docker.run(["python", "-c", "import time; time.sleep(60)"], [], timeout_seconds=90)
        spin = "import time\nt = time.time()\nwhile time.time() - t < 10: pass"
        busy = docker.run(["python", "-c", spin], [], timeout_seconds=90)
    assert idle.timed_out and idle.seconds < 30
    assert busy.ok and busy.seconds >= 10


def test_an_idle_session_is_stopped_as_hung(tmp_path: Path) -> None:
    watch = docker.Watch((tmp_path,), idle_seconds=4, poll_seconds=1)
    with docker.watching(watch):
        session = docker.Session(["python", "-c", "import time; time.sleep(60)"], [],
                                 timeout_seconds=90)  # fmt: skip
        assert session.receive(30) is None  # its stdout closes when it is stopped
        result = session.close()
    assert result.timed_out and result.seconds < 30


def test_a_busy_container_is_stopped_at_the_run_limit(tmp_path: Path) -> None:
    watch = docker.Watch((tmp_path,), idle_seconds=60, limit_seconds=4, poll_seconds=1)
    with docker.watching(watch):
        spin = "import time\nt = time.time()\nwhile time.time() - t < 60: pass"
        result = docker.run(["python", "-c", spin], [], timeout_seconds=90)
    assert result.timed_out and watch.over_limit and result.seconds < 30
