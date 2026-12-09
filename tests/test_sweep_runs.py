"""The sweep's run-level checks before v2's freeze: every bad model output on
record through the agent and the auditor, the forms of record_audit, drops of every kind and of
awkward names, the auditor flagging everything, v2's run ids, and the analysis on edge cases."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_adapters import BROKEN_CALL, MESSAGES, TOOLS, failing
from test_agent_loop import LocalTools, run
from test_agent_loop import toolbox as agent_toolbox
from test_team import Local, audit, scripted

from agentic_ml.agents import loop, ollama
from agentic_ml.agents.model import Reply, ScriptedModel, ToolCall
from agentic_ml.agents.ollama import OllamaModel
from agentic_ml.harness.runner import Harness
from agentic_ml.team import analysis, stages, v2
from agentic_ml.tools.toolbox import TARGET, ToolBox, as_read

# Every unreadable call on record: the 9 Nov one, and the three texts Ollama 0.40.15's parser gives
UNREADABLE = [
    json.loads(BROKEN_CALL)["error"],
    "XML syntax error on line 1: unexpected EOF",
    "expected element type <function> but have <tool_call>",
    "EOF",
]


def table(columns: dict[str, Any], n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({name: make(rng, n) for name, make in columns.items()})
    first = next(iter(columns))
    signal = pd.to_numeric(frame[first], errors="coerce").fillna(0) + rng.normal(size=n)
    return frame.assign(**{TARGET: np.where(signal > 0, "yes", "no")})


def numeric(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.normal(size=n)


@pytest.mark.parametrize("error", UNREADABLE)
def test_each_unreadable_call_is_the_models_miss_for_the_auditor(
    tmp_path: Path, error: str
) -> None:
    model = OllamaModel("m", context=32768, think=False, temperature=0.3, keep_alive=60,
                        send=failing(500, json.dumps({"error": error}).encode()))  # fmt: skip
    assert model.reply(MESSAGES, TOOLS, seed=0, timeout=1).unreadable == error
    tools = Local(ToolBox(table({"a": numeric, "b": numeric}), seed=0, threads=1, out=tmp_path))
    found = audit(tools, ScriptedModel([
        Reply("", unreadable=error), Reply("", [ToolCall("audit", {}, "c1")]),
        Reply("", [ToolCall("record_audit", {"flagged": []}, "c2")])]))  # fmt: skip
    assert (found.ended, found.unreadable_calls, found.model_calls) == ("recorded", 1, 3)
    assert loop.UNREADABLE.format(error=error) in [m["content"] for m in found.transcript]


@pytest.mark.parametrize("error", UNREADABLE)
def test_each_unreadable_call_is_the_models_miss_for_the_agent(
    tmp_path: Path, error: str, protocol_agent: ScriptedModel
) -> None:
    first = True

    def replies(messages: Any) -> Reply:
        nonlocal first
        if first:
            first = False
            return Reply("", unreadable=error)
        return protocol_agent.reply(messages, [], 0, 1)

    outcome = run(ScriptedModel(replies), LocalTools(agent_toolbox(tmp_path)))
    assert outcome.ended == "finished" and outcome.unreadable_calls == 1


def test_any_other_ollama_error_stops_the_run_for_the_harness_never_a_default() -> None:
    model = OllamaModel("m", context=1, think=False, temperature=0, keep_alive=60,
                        send=failing(500, b'{"error":"model runner has unexpectedly stopped"}'),
                        )  # fmt: skip
    with pytest.raises(ollama.ServerError):
        model.reply(MESSAGES, TOOLS, seed=0, timeout=1)


@pytest.mark.parametrize("flagged", [
    [],  # an empty list
    json.dumps([{"column": "a", "reason": "after the outcome"}]),  # JSON as text
    {"column": "a", "reason": "after the outcome"},  # one object for a list of one
])  # fmt: skip
def test_record_audit_in_every_form_reads_through_as_read(tmp_path: Path, flagged: Any) -> None:
    tools = Local(ToolBox(table({"a": numeric, "b": numeric}), seed=0, threads=1, out=tmp_path))
    found = audit(tools, scripted(("audit", {}), ("record_audit", {"flagged": flagged})))
    entry = json.loads((tmp_path / "trace.jsonl").read_text().splitlines()[-1])
    read = [c["column"] for c in as_read(entry)["flagged"]]
    assert found.ended == "recorded" and found.flagged == entry["result"]["flagged"]
    assert set(read) <= set(found.flagged or [])


def test_record_audit_with_no_arguments_flags_nothing_of_the_callers(tmp_path: Path) -> None:
    tools = Local(ToolBox(table({"a": numeric, "b": numeric}), seed=0, threads=1, out=tmp_path))
    found = audit(tools, scripted(("audit", {}), ("record_audit", {})))
    assert found.ended == "recorded" and found.refused_calls == 0


def scored(root: Path, frame: pd.DataFrame, drop: list[str]) -> pd.DataFrame:
    """The test features scoring would mount for `drop`, through the harness's own code."""
    harness = Harness.__new__(Harness)
    harness.root = root
    path = root / "splits" / "7" / "test_features.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=[TARGET]).to_parquet(path)
    with harness._test_features(7, drop) as features:
        return pd.read_parquet(features)


def kinds() -> dict[str, Any]:
    return {
        "strong": numeric,
        "num": numeric,
        "cat": lambda rng, n: rng.choice(["x", "y", "z"], size=n),
        "gaps": lambda rng, n: np.where(rng.random(n) < 0.3, np.nan, rng.normal(size=n)),
    }


@pytest.mark.parametrize("drop", [["num"], ["cat"], ["gaps"], ["num", "cat", "gaps"],
                                  ["strong"]])  # fmt: skip
def test_drops_of_every_kind_leave_training_and_scoring_the_same_columns(
    tmp_path: Path, drop: list[str]
) -> None:
    frame = table(kinds())
    frame.to_parquet(tmp_path / "train.parquet")
    dropped = v2.binding_drop(tmp_path / "train.parquet", None, drop, tmp_path / "split")
    trained = pd.read_parquet(dropped.train)
    test = scored(tmp_path, frame, dropped.columns)
    assert list(trained.drop(columns=[TARGET]).columns) == list(test.columns)
    assert not set(drop) & set(test.columns) and len(test) == len(frame)


AWKWARD = ["with space", "dot.and-dash", 'quote"d', "it's", "MixedCase", "naïve", "123", "1e5",
           "case", "Case"]  # fmt: skip


def test_awkward_names_are_matched_exactly_from_the_drop_to_scoring(tmp_path: Path) -> None:
    frame = table({name: numeric for name in AWKWARD})
    (tmp_path / "audit").mkdir()
    tools = Local(ToolBox(frame, seed=0, threads=1, out=tmp_path / "audit"))
    named = [{"column": c, "reason": "after the outcome"} for c in AWKWARD[1:]]
    found = audit(tools, scripted(("audit", {}), ("record_audit", {"flagged": named})))
    assert found.ended == "recorded" and found.refused_calls == 0  # every name read exactly
    drop = ["it's", "naïve", "123", "Case", 'quote"d', "with space"]
    frame.to_parquet(tmp_path / "train.parquet")
    dropped = v2.binding_drop(tmp_path / "train.parquet", None, drop, tmp_path / "split")
    test = scored(tmp_path, frame, dropped.columns)
    assert set(test.columns) == set(AWKWARD) - set(drop)
    assert "case" in test.columns and "Case" not in test.columns


def test_a_name_that_matches_only_by_case_is_refused_with_the_closest(tmp_path: Path) -> None:
    frame = table({"Case": numeric, "b": numeric})
    tools = Local(ToolBox(frame, seed=0, threads=1, out=tmp_path))
    found = audit(tools, scripted(("audit", {}), ("record_audit", {"flagged": [
        {"column": "case", "reason": "x"}]}), ("record_audit", {"flagged": []})))  # fmt: skip
    assert found.refused_calls == 1 and found.ended == "recorded"
    refusal = [m["content"] for m in found.transcript if m["role"] == "tool"][1]
    assert "there is no column 'case'" in refusal


def test_the_auditor_flagging_the_target_is_refused_not_a_crash(tmp_path: Path) -> None:
    tools = Local(ToolBox(table({"a": numeric, "b": numeric}), seed=0, threads=1, out=tmp_path))
    found = audit(tools, scripted(("audit", {}), ("record_audit", {"flagged": [
        {"column": TARGET, "reason": "x"}]}), ("record_audit", {"flagged": []})))  # fmt: skip
    assert found.refused_calls == 1 and found.ended == "recorded" and found.flagged is not None
    assert TARGET not in found.flagged


def test_the_auditor_flagging_every_feature_ends_in_a_defined_outcome(tmp_path: Path) -> None:
    frame = table({"a": numeric, "b": numeric})
    (tmp_path / "audit").mkdir()
    tools = Local(ToolBox(frame, seed=0, threads=1, out=tmp_path / "audit"))
    every = [{"column": c, "reason": "x"} for c in ("a", "b")]
    found = audit(tools, scripted(("audit", {}), ("record_audit", {"flagged": every})))
    # a flag without evidence is set aside: what is left is recorded, never a crash
    assert found.ended == "recorded" and set(found.flagged or []) <= {"a", "b"}
    frame.to_parquet(tmp_path / "train.parquet")
    dropped = v2.binding_drop(tmp_path / "train.parquet", None, ["a", "b"], tmp_path / "split")
    left = pd.read_parquet(dropped.train)
    assert list(left.columns) == [TARGET]
    (tmp_path / "agent").mkdir()
    agent = LocalTools(ToolBox(left, seed=0, threads=1, out=tmp_path / "agent", trials=1))
    outcome = run(ScriptedModel(protocol), agent)
    assert outcome.ended.startswith("stuck") and not outcome.finished  # a failed run
    with pytest.raises(ValueError, match="not in the split"):
        v2.binding_drop(tmp_path / "train.parquet", None, ["zz"], tmp_path / "other")


def protocol(messages: Any) -> Reply:
    from conftest import PROTOCOL_CALLS

    done = sum(m["role"] == "tool" for m in messages)
    name, arguments = PROTOCOL_CALLS[min(done, len(PROTOCOL_CALLS) - 1)]
    return Reply("", [ToolCall(name, arguments, f"c{done}")])


def test_no_v2_run_id_can_be_a_phase_1_runs() -> None:
    from agentic_ml.data import registry
    from agentic_ml.harness.schedule import SEEDS

    records = Harness(Path(__file__).parent.parent / "data").records()
    taken = {r.run_id for r in records if r.system != "v2"}
    planned = {f"v2-{d['did']}-s{s}-a{a}" for d in registry.load_datasets() for s in SEEDS
               for a in (1, 2, 3)}  # fmt: skip
    assert not planned & taken
    assert all(not r.run_id.startswith("v2-") for r in records if r.system != "v2")


def case(system: str, half: str, seed: int, handled: bool | None, dataset: int = 14
         ) -> dict[str, Any]:  # fmt: skip
    return {"case_id": f"{system}-{dataset}-{seed}-{half}", "system": system, "dataset": dataset,
            "seed": seed, "level": 0.5, "wording": 0, "half": half, "handled": handled,
            "flagged": handled is not None, "kept": None, "reversal": False,
            "laptop_seconds": 1.0, "auditor_flagged": None, "agent_flagged": None}  # fmt: skip


def pairs(system: str, outcomes: list[bool | None]) -> list[dict[str, Any]]:
    return [
        c
        for seed, h in enumerate(outcomes)
        for c in (case(system, "before", seed, True), case(system, "after", seed, h))
    ]


@pytest.mark.parametrize("name, v1, v2_", [
    ("every case failed", [None, None, None], [None, None, None]),
    ("no discordant pairs", [True, False, True], [True, False, True]),
    ("all pairs one way", [False, False, False], [True, True, True]),
    ("a missing run", [True, False], [True, True, True]),
    ("no cases at all", [], []),
])  # fmt: skip
def test_the_analysis_gives_a_defined_result_on_every_edge(name: str, v1: list, v2_: list) -> None:
    found = [*pairs("v1", v1), *pairs("v2", v2_)]
    out = stages.report(found)
    for key in ("mcnemar", "mcnemar_unfinished_as_misses"):
        assert 0.0 <= out[key]["p_value"] <= 1.0
    assert 0.0 <= out["sign_test"]["p_value"] <= 1.0
    if name == "all pairs one way":
        assert (out["mcnemar"]["only_v2"], out["mcnemar"]["only_v1"]) == (3, 0)
        assert out["mcnemar"]["p_value"] == pytest.approx(0.25)
    if name == "no discordant pairs":
        assert out["mcnemar"]["p_value"] == 1.0
    if name == "every case failed":
        assert out["mcnemar"]["pairs"] == 0 and out["unscored_pairs"] == {"v1": 3, "v2": 3}
        assert out["mcnemar_unfinished_as_misses"]["pairs"] == 3
    assert analysis.rates([c for c in found if c["system"] == "v1"])["pairs"] == len(
        [o for o in v1 if o is not None]
    )


def test_a_client_a_dead_daemon_left_waiting_is_ended_at_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    import time
    from collections import deque

    from agentic_ml.sandbox import docker

    monkeypatch.setattr(docker, "DOCKER_CALL_SECONDS", 1)
    monkeypatch.setattr(
        docker, "_docker", lambda *a: subprocess.CompletedProcess(a, 1, "", "no daemon")
    )
    session = docker.Session.__new__(docker.Session)
    session.process = subprocess.Popen(["sleep", "600"], stdin=subprocess.PIPE, text=True)
    session.name, session.start, session.deadline = "agentic-ml-gone", time.monotonic(), 0.0
    session._stderr, session._watcher = deque(), None
    began = time.monotonic()
    result = session.close()
    assert result.timed_out and session.process.poll() is not None
    assert time.monotonic() - began < 30


def test_the_watcher_ends_the_client_too_when_it_stops_a_container(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import subprocess

    from agentic_ml.sandbox import docker

    killed: list[tuple[str, ...]] = []
    monkeypatch.setattr(docker, "_docker", lambda *a: killed.append(a) or
                        subprocess.CompletedProcess(a, 1, "", "no daemon"))  # fmt: skip
    monkeypatch.setattr(docker, "cpu_percent", lambda name: None)  # Docker can't say
    client = subprocess.Popen(["sleep", "600"])
    with docker.watching(docker.Watch((tmp_path,), idle_seconds=1, poll_seconds=0.2)) as watch:
        watcher = docker._watcher("agentic-ml-gone", client)
        assert watcher is not None
        client.wait(timeout=30)
        assert watcher.stop() and watch.hung
    assert ("kill", "agentic-ml-gone") in killed
