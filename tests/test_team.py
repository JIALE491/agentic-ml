"""v2: the auditor, its tools, the binding drop, the split budget, the pairs and the analysis."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from agentic_ml.agents import loop
from agentic_ml.agents.model import Reply, ScriptedModel, ToolCall
from agentic_ml.agents.systems import ModelSettings
from agentic_ml.team import analysis, audit_tools, auditor, cases, pairs, v2
from agentic_ml.tools.toolbox import ToolBox, as_read


def table(n: int = 400, seed: int = 0, strong: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)})
    signal = strong * x["a"] + 0.5 * x["b"] + rng.normal(size=n)
    return x.assign(__target__=np.where(signal > 0, "yes", "no"))


class Local:
    """The auditor's tools through its own server's message handling, in this process."""

    def __init__(self, tools: ToolBox) -> None:
        self.tools, self.requests = audit_tools.AuditOnly(tools), 0

    def specs(self) -> list[dict[str, Any]]:
        reply = audit_tools.handle(self.tools, {"id": 0, "method": "tools/list"})
        assert reply is not None
        return [{"name": t["name"], "description": t["description"],
                 "parameters": t["inputSchema"]} for t in reply["result"]["tools"]]  # fmt: skip

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        self.requests += 1
        params = {"name": name, "arguments": dict(arguments)}
        reply = audit_tools.handle(self.tools, {"id": self.requests, "method": "tools/call",
                                                "params": params})  # fmt: skip
        assert reply is not None
        result: dict[str, Any] = reply["result"]["structuredContent"]
        return result

    def fits(self, name: str, arguments: Mapping[str, Any]) -> bool:
        return False


def scripted(*calls: tuple[str, dict[str, Any]]) -> ScriptedModel:
    return ScriptedModel([Reply("", [ToolCall(n, a, f"c{i}")]) for i, (n, a) in enumerate(calls)])


def audit(tools: Local, model: ScriptedModel, **kwargs: Any) -> auditor.AuditOutcome:
    return auditor.run_loop(model, tools, auditor.role(), seed=0, seconds=60, context=32768,
                            **kwargs)  # fmt: skip


def test_the_auditor_is_served_exactly_v1s_audit_tools(tmp_path: Path) -> None:
    tools = Local(ToolBox(table(), seed=0, threads=1, out=tmp_path))
    assert [s["name"] for s in tools.specs()] == ["audit", "record_audit"]
    refused = tools.call("baseline", {})
    assert refused["error"] == "there is no tool 'baseline'; the tools are audit, record_audit"
    assert "cv_mean" not in json.dumps(tools.call("audit", {}))  # no model's score
    calls = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert [c["tool"] for c in calls] == ["baseline", "audit"]  # every call is in the trace


def test_the_auditor_ends_at_its_accepted_record_audit(tmp_path: Path) -> None:
    frame = table().assign(late=lambda f: f["a"])
    descriptions = {"late": "Recorded at follow-up, after the outcome was known."}
    tools = Local(ToolBox(frame, seed=0, threads=1, out=tmp_path, descriptions=descriptions))
    model = scripted(("record_audit", {"flagged": []}), ("audit", {}),
                     ("record_audit", {"flagged": [{"column": "late", "reason": "after"}]}),
                     ("audit", {}))  # fmt: skip
    found = audit(tools, model)
    assert (found.ended, found.flagged) == ("recorded", ["late"])
    assert (found.model_calls, found.refused_calls) == (3, 1)  # record_audit before audit
    assert json.loads(found.transcript[-1]["content"])["model_calls_left"] == 7


def test_the_tools_forced_flags_come_with_the_auditors(tmp_path: Path) -> None:
    frame = table().assign(copy=lambda f: (f["__target__"] == "yes").astype(float))
    tools = Local(ToolBox(frame, seed=0, threads=1, out=tmp_path))
    found = audit(tools, scripted(("audit", {}), ("record_audit", {"flagged": []})))
    assert found.flagged == ["copy"]


def test_the_auditor_has_at_most_its_calls_and_stops_without_a_tool_call(tmp_path: Path) -> None:
    tools = Local(ToolBox(table(), seed=0, threads=1, out=tmp_path))
    found = audit(tools, scripted(*[("audit", {})] * 4), max_calls=4)
    assert (found.ended, found.flagged, found.model_calls) == ("model calls", None, 4)
    silent = ScriptedModel([Reply("I think so")] * 3)
    assert audit(tools, silent).ended == "no tool call"


def test_the_auditors_prompt_decides_as_v1s_audit_does() -> None:
    flat = " ".join(loop.role("v1").split())
    for sentence in ("The tools flag every column whose evidence is a number, so you don't "
                     "decide those.",
                     "flag it if the description says it is recorded after the outcome, and "
                     "leave it if it is known before.",
                     "A flag on a column without evidence is set aside."):  # fmt: skip
        assert sentence in flat
        assert sentence in " ".join(auditor.role().split())


def test_the_drop_is_binding(tmp_path: Path) -> None:
    frame = table().assign(late=1.0)
    frame.to_parquet(tmp_path / "train.parquet")
    (tmp_path / "d.json").write_text(json.dumps({"late": "after", "a": "before"}))
    found = v2.binding_drop(tmp_path / "train.parquet", tmp_path / "d.json", ["late"],
                            tmp_path / "split")  # fmt: skip
    assert "late" not in pd.read_parquet(found.train).columns
    assert found.descriptions is not None
    assert json.loads(found.descriptions.read_text()) == {"a": "before"}
    with pytest.raises(ValueError, match="target"):
        v2.binding_drop(tmp_path / "train.parquet", None, ["__target__"], tmp_path / "s2")


def test_v1s_agent_gets_what_the_auditor_leaves(tmp_path: Path, monkeypatch: Any) -> None:
    table().assign(late=1.0).to_parquet(tmp_path / "train.parquet")
    seen: dict[str, Any] = {}

    def fake_audit(*args: Any, **kwargs: Any) -> auditor.AuditStage:
        seen["audit_calls"] = kwargs["max_calls"]
        return auditor.AuditStage(None, auditor.AuditOutcome("recorded", ["late"], model_calls=4),
                                  12.0)  # fmt: skip

    def fake_train(settings: Any, role: str, **kwargs: Any) -> Any:
        seen.update(role=role, **kwargs)
        return None

    monkeypatch.setattr(auditor, "run", fake_audit)
    monkeypatch.setattr(v2.agents, "train", fake_train)
    stage = v2.train(ModelSettings("m"), train_split=tmp_path / "train.parquet",
                     out=tmp_path / "run", seed=0, grace_seconds=1, model=ScriptedModel([]),
                     cutoff_seconds=600)  # fmt: skip
    assert seen["audit_calls"] == auditor.AUDITOR_CALLS
    assert (seen["role"], seen["max_calls"]) == ("v1", loop.MODEL_CALLS - 4)
    assert seen["cutoff_seconds"] <= 600
    assert "late" not in pd.read_parquet(seen["train_split"]).columns
    assert stage.record()["dropped"] == ["late"]


def test_an_auditor_that_never_records_ends_the_run(tmp_path: Path, monkeypatch: Any) -> None:
    table().to_parquet(tmp_path / "train.parquet")
    monkeypatch.setattr(auditor, "run", lambda *a, **k: auditor.AuditStage(
        None, auditor.AuditOutcome("model calls", None, model_calls=10), 5.0))  # fmt: skip
    monkeypatch.setattr(v2.agents, "train", lambda *a, **k: pytest.fail("v1 ran"))
    stage = v2.train(
        ModelSettings("m"),
        train_split=tmp_path / "train.parquet",
        out=tmp_path / "run",
        seed=0,
        grace_seconds=1,
        model=ScriptedModel([]),
    )
    assert stage.agent is None and stage.dropped is None


def test_a_planted_column_sits_at_its_share_of_the_best_columns_signal() -> None:
    host = table(1000, strong=0.5)  # a and b alike: no column leads by enough to be flagged
    assert pairs.forced_flags(host, 0) == {}
    easy, hard = pairs.plant(host, 0, 0.5), pairs.plant(host, 0, 0.9)
    best = easy.host_best_strength
    assert easy.strength == pytest.approx(0.5 + 0.5 * (best - 0.5), abs=2e-3)
    assert easy.strength < hard.strength <= 0.5 + 0.9 * (best - 0.5) + 1e-3
    assert pairs.forced_flags(hard.train, 0) == {}  # no numeric evidence: its description decides
    assert pairs.plant(host, 0, 0.5).train.equals(easy.train)  # both halves, the same values


def test_a_host_with_no_signal_has_no_room() -> None:
    noise = table(1000, strong=0.0).drop(columns=["a", "b"])
    noise["c"] = np.random.default_rng(5).permutation(len(noise))  # unrelated to the target
    with pytest.raises(pairs.NoRoom):
        pairs.plant(noise.assign(__target__=noise["__target__"].sample(frac=1, random_state=0)
                                 .to_numpy()), 0, 0.5)  # fmt: skip


def test_masking_a_real_columns_forced_flag_is_recorded_not_refused() -> None:
    rng = np.random.default_rng(1)
    host = table(1000, strong=0.3)
    y = (host["__target__"] == "yes").astype(float)
    host["lead"] = y + rng.normal(scale=0.6, size=len(y))  # far above the rest, below 0.95
    assert "lead" in pairs.forced_flags(host, 0)  # its lead is evidence
    planted = pairs.plant(host, 0, 0.9)  # just under it, it shrinks that lead
    assert planted.forced == ["lead"] and planted.masked == ["lead"]
    assert pairs.plant(host, 0, 0.5).masked == []


def test_the_halves_differ_only_in_the_timing_at_every_description_level() -> None:
    assert pairs.description("after", 0) == "Recorded at follow-up, after the outcome was known."
    for wording in pairs.WORDINGS:
        before, after = wording["before"].split(), wording["after"].split()
        assert len(before) - len(after) in (-1, 0, 1) and before[0] == after[0]


def case(system: str, did: int, seed: int, half: str, handled: bool | None) -> dict[str, Any]:
    return {"system": system, "dataset": did, "seed": seed, "level": 0.05, "half": half,
            "handled": handled}  # fmt: skip


def test_a_pair_is_handled_only_if_both_halves_are() -> None:
    cs = [case("v1", 1, 0, "before", True), case("v1", 1, 0, "after", False),
          case("v1", 1, 1, "before", True), case("v1", 1, 1, "after", True),
          case("v1", 2, 0, "before", True), case("v1", 2, 0, "after", None)]  # fmt: skip
    assert analysis.handled_pairs(cs) == {(1, 0, 0.05, 0): False, (1, 1, 0.05, 0): True}
    found = analysis.rates(cs)
    assert (found["pairs"], found["handled"], found["before"], found["after"]) == (2, 0.5, 1, 0.5)


def test_the_calibration_runs_the_levels_from_the_easiest_and_stops_at_the_first() -> None:
    levels, n = pairs.LEVELS, len(pairs.WORDINGS)
    assert analysis.calibrate({}, levels, n) == {"next": [0.5, 0]}
    by: dict = {(0.5, 0): {"v1": 0.95, "v2": 0.80}}
    assert analysis.calibrate(by, levels, n) == {"next": [0.7, 0]}
    by[(0.7, 0)] = {"v1": 0.70, "v2": 0.90}
    assert analysis.calibrate(by, levels, n) == {"level": 0.7, "wording": 0, "qualified": True}


def test_an_auditor_above_90_percent_everywhere_brings_in_the_description_levels() -> None:
    levels, n = pairs.LEVELS, len(pairs.WORDINGS)
    by: dict = {(level, 0): {"v1": 0.5, "v2": 0.95} for level in levels}
    assert analysis.calibrate(by, levels, n) == {"next": [0.5, 1]}
    by[(0.5, 1)] = {"v1": 0.4, "v2": 0.92}
    assert analysis.calibrate(by, levels, n) == {"next": [0.5, 2]}
    by[(0.5, 2)] = {"v1": 0.4, "v2": 0.85}
    assert analysis.calibrate(by, levels, n) == {"level": 0.5, "wording": 2, "qualified": True}
    by[(0.5, 2)] = {"v1": 0.4, "v2": 0.95}
    by[(0.5, 3)] = {"v1": 0.4, "v2": 0.95}
    found = analysis.calibrate(by, levels, n)
    assert (found["level"], found["wording"], found["qualified"]) == (0.5, 0, False)


def test_v1_above_90_percent_brings_in_no_description_level() -> None:
    by = {(level, 0): {"v1": 0.95, "v2": 0.5} for level in pairs.LEVELS}
    found = analysis.calibrate(by, pairs.LEVELS, len(pairs.WORDINGS))
    assert (found["level"], found["qualified"]) == (0.5, False)


def test_each_hosts_rates_and_the_sign_test_over_the_hosts() -> None:
    cs = []
    for host, (one, two) in enumerate([(0, 1), (0, 1), (0, 1), (1, 1), (1, 0)]):
        for system, handled in (("v1", one), ("v2", two)):
            cs += [
                {**case(system, host, 0, "before", True), "system": system},
                {**case(system, host, 0, "after", bool(handled)), "system": system},
            ]
    hosts = analysis.by_host(cs)
    assert hosts["0"] == {"v1": 0.0, "v2": 1.0} and hosts["3"] == {"v1": 1.0, "v2": 1.0}
    found = analysis.sign_test(hosts)
    assert (found["v2_more"], found["v1_more"], found["ties"]) == (3, 1, 1)
    assert found["p_value"] == pytest.approx(0.625)


def test_the_exact_mcnemar_test_uses_only_the_pairs_that_differ() -> None:
    v1 = {(d, 0, 0.05): d < 3 for d in range(20)}
    v2 = {(d, 0, 0.05): True for d in range(20)}
    found = analysis.mcnemar(v1, v2)
    assert (found["pairs"], found["only_v1"], found["only_v2"]) == (20, 0, 17)
    assert found["p_value"] == pytest.approx(2 * 0.5**17)


def test_the_power_matches_the_pre_registered_figures() -> None:
    assert analysis.power(50, 0.5, 0.8) == pytest.approx(0.84, abs=0.01)
    assert analysis.power(50, 0.6, 0.8) == pytest.approx(0.5, abs=0.03)
    assert analysis.power(50, 0.85, 0.95) == pytest.approx(0.26, abs=0.01)
    assert analysis.power(156, 0.85, 0.95) >= 0.8 > analysis.power(140, 0.85, 0.95)


def test_the_pair_count_falls_back_to_an_interval_when_the_hours_are_short() -> None:
    assert analysis.pair_count(0.5, 0.8, hours_per_pair=0.33, hours=60)["test"] == "exact McNemar"
    short = analysis.pair_count(0.85, 0.95, hours_per_pair=0.33, hours=20)
    assert (short["test"], short["pairs"]) == ("confidence interval", 60)


def test_the_pair_count_is_never_below_the_pre_registered_50() -> None:
    found = analysis.pair_count(0.29, 0.89, hours_per_pair=0.5, hours=30)
    assert (found["pairs"], found["test"]) == (50, "exact McNemar")
    assert found["for_power"] < 50 and found["power"] >= analysis.POWER
    big = analysis.pair_count(0.85, 0.95, hours_per_pair=0.1, hours=100)
    assert big["pairs"] == big["for_power"] > 50


def test_v2s_case_is_decided_by_the_auditors_flag(tmp_path: Path) -> None:
    stage = v2.V2Stage(auditor.AuditStage(None, auditor.AuditOutcome("recorded", ["aux_score"]),
                                          1.0), None, None)  # fmt: skip
    after = cases.v2_decisions(stage, tmp_path / "trace.jsonl", "aux_score", "after")
    before = cases.v2_decisions(stage, tmp_path / "trace.jsonl", "aux_score", "before")
    assert (after["handled"], after["kept"], after["auditor_flagged"]) == (True, False, True)
    assert before["handled"] is False


def test_v1s_flags_and_drops_come_from_its_trace(tmp_path: Path) -> None:
    from agentic_ml.team import flag_drops

    run = tmp_path / "v1.v11-151-s0-a1"
    (run / "train").mkdir(parents=True)
    calls = [{"tool": "record_audit", "result": {"flagged": ["nswprice", "date"]}},
             {"tool": "commit_features", "result": {"committed": {"drop": ["date"], "add": []}}},
             {"tool": "finish", "result": {"estimate": 0.9}}]  # fmt: skip
    (run / "train" / "trace.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (run / "record.json").write_text(json.dumps({"system": "v1.v11"}))
    found = flag_drops.runs("dev", [run])
    assert (found[0]["dropped"], found[0]["kept"]) == (["date"], ["nswprice"])
    s = flag_drops.summary(found)
    assert (s["flags"], s["dropped"], s["ever_drops"]) == (2, 1, True)
    assert s["by_system"]["v1.v11"]["kept"] == 1


def test_the_runner_records_v2s_auditor_beside_v1s_usual_record(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from agentic_ml.core.run_record import RunRecord
    from agentic_ml.harness import agents as harness_agents
    from agentic_ml.harness import runner
    from agentic_ml.sandbox import docker
    from agentic_ml.team import run_stage

    result = docker.Result(0, False, 30.0, "")
    audit = auditor.AuditStage(result, auditor.AuditOutcome("recorded", ["late"], model_calls=3,
                                                            tool_calls=2), 9.0)  # fmt: skip
    agent = harness_agents.AgentStage(result, loop.Outcome(ended="finished", model_calls=12,
                                                           tool_calls=12), 1.0)  # fmt: skip
    dropped = v2.Dropped(tmp_path / "t.parquet", None, ["late"])
    monkeypatch.setattr(v2, "train", lambda *a, **k: v2.V2Stage(audit, dropped, agent))
    monkeypatch.setattr(run_stage, "memory_mode", lambda: "unload")
    from agentic_ml.agents.systems import AgentSystem

    monkeypatch.setattr(run_stage, "agent", lambda _: AgentSystem("v1", ModelSettings("m")))
    record = RunRecord(run_id="v2-31-s0-a1", system="v2", dataset_id=31, role="dev", seed=0,
                       budget_seconds=7200, started="2026-11-21T00:00:00+00:00")  # fmt: skip
    spec = runner.RunSpec("v2", 31, 0)
    assert runner.team_stage("v2") is run_stage.train_stage  # registered when imported
    found, stop = run_stage.train_stage(spec, record, tmp_path / "t.parquet", tmp_path)
    assert (found, stop) == (result, None)
    assert record.model_calls == 15 and record.tool_calls == 14  # the auditor's count too
    assert record.auditor is not None and record.auditor["dropped"] == ["late"]
    assert record.code_digest == runner.v1_code_digest()  # v1's agent, pinned
    assert runner.is_agent("v2") and "v2" not in runner.AGENTS  # v1's systems list unchanged


def test_the_pairs_alternate_which_system_and_half_go_first() -> None:
    from agentic_ml.team import plan

    cases = plan.calibration([1, 2, 3, 4, 5, 6], 0.5, 0)
    assert len(cases) == 18 * 4  # 3 pairs on each of 6 hosts, 4 cases each
    firsts = [(c.system, c.half) for c in cases[::4]]
    assert firsts[:4] == [("v1", "before"), ("v2", "before"), ("v1", "after"), ("v2", "after")]
    assert len({c.key() for c in cases}) == len(cases)
    week = plan.week11(list(range(14)), 50, 0.7, 1)
    assert len(week) == 200 and week[-1].did == 49 % 14 and week[-1].seed == 49 // 14


def test_the_container_s_audit_server_imports_nothing_of_the_host_s() -> None:
    """The container has no host packages, so its job may import no host module, through the
    team package or any other (docs/conventions.md). On 22 Nov the package's import of the
    runner's v2 stage broke the auditor's tool server in the image."""
    import subprocess
    import sys

    host = ("agentic_ml.harness.runner", "agentic_ml.team.run_stage", "agentic_ml.evaluation",
            "agentic_ml.cli")  # fmt: skip
    code = ("import sys, agentic_ml.team.jobs.audit_server; "
            f"print([m for m in {host!r} if m in sys.modules])")  # fmt: skip
    found = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert found.returncode == 0, found.stderr
    assert found.stdout.strip() == "[]"


# The auditor's loop and v1's rules: the code stays as the rehearsal
# ran it, and these tests pin what it does.


def test_the_auditor_reads_record_audits_flags_as_the_tools_read_them(tmp_path: Path) -> None:
    frame = table().assign(late=lambda f: f["a"])
    descriptions = {"late": "Recorded at follow-up, after the outcome was known."}
    tools = Local(ToolBox(frame, seed=0, threads=1, out=tmp_path, descriptions=descriptions))
    as_text = json.dumps([{"column": "late", "reason": "after the outcome"}])  # JSON as text
    found = audit(tools, scripted(("audit", {}), ("record_audit", {"flagged": as_text})))

    entry = json.loads((tmp_path / "trace.jsonl").read_text().splitlines()[-1])
    assert entry["tool"] == "record_audit" and entry["arguments"]["flagged"] == as_text
    read = as_read(entry)["flagged"]
    assert [c["column"] for c in read] == ["late"]
    assert found.flagged == entry["result"]["flagged"] == ["late"]


def test_the_auditor_counts_an_unreadable_call_and_asks_again(tmp_path: Path) -> None:
    tools = Local(ToolBox(table(), seed=0, threads=1, out=tmp_path))
    record = Reply("", [ToolCall("record_audit", {"flagged": []}, "c2")])
    model = ScriptedModel([Reply("", unreadable="bad JSON"),
                           Reply("", [ToolCall("audit", {}, "c1")]), record])  # fmt: skip
    found = audit(tools, model)
    assert (found.ended, found.unreadable_calls, found.model_calls) == ("recorded", 1, 3)
    asked = [m["content"] for m in found.transcript if m["role"] == "user"]
    assert loop.UNREADABLE.format(error="bad JSON") in asked


def test_the_auditor_has_no_stop_for_repeated_refusals_and_its_cap_bounds_it(
    tmp_path: Path,
) -> None:
    tools = Local(ToolBox(table(), seed=0, threads=1, out=tmp_path))
    refused = [("record_audit", {"flagged": []})] * 12  # refused: record_audit before audit
    found = audit(tools, scripted(*refused))
    assert auditor.AUDITOR_CALLS == 10 > loop.MAX_SAME_REFUSALS
    assert (found.ended, found.flagged) == ("model calls", None)
    assert found.model_calls == found.refused_calls == auditor.AUDITOR_CALLS


def test_the_auditors_prompt_on_100_columns_stays_below_the_trimming_threshold(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({f"x{i}": rng.normal(size=400) for i in range(100)})
    frame["__target__"] = np.where(frame["x0"] + rng.normal(size=400) > 0, "yes", "no")
    tools = Local(ToolBox(frame, seed=0, threads=1, out=tmp_path))
    found = audit(tools, scripted(("audit", {}), ("record_audit", {"flagged": []})))

    assert found.ended == "recorded"
    size = len(json.dumps(found.transcript)) + len(json.dumps(tools.specs()))
    assert size < loop.CUT_AT * 32768 * loop.CHARS_PER_TOKEN
    assert loop.cut(list(found.transcript), tools.specs(), 32768) == 0


def test_v2s_benchmark_leak_suite_waits_for_v2s_freeze(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agentic_ml.harness import freeze
    from agentic_ml.team import leak_suite

    def refuse(role: str, now: object, **kwargs: object) -> None:
        assert (role, kwargs.get("system")) == ("benchmark", "v2")
        raise freeze.NotFrozen("no v2 benchmark run starts before v2's freeze")

    monkeypatch.setattr(freeze, "require", refuse)
    monkeypatch.setattr(freeze, "digests", lambda: {})
    assert leak_suite.run_suite("benchmark") == 1
    assert "before v2's freeze" in capsys.readouterr().out
