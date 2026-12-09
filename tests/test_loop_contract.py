"""The loop contract: each recorded
run's model replies and tool results, fed back to the agent loops, with no model, no Docker and
no training. The loops must send every request exactly as recorded, by the replay cache's key,
in the same order, call the same tools with the same arguments, and end each run the same way.

It reads only tracked files: a run's record.json (or a pair case's summary.json), its call logs,
transcripts and traces, and the tool specs from the tool code. It uses only the loops' entry
points and their two clients, so it runs unchanged against another implementation of the loops:
replace `ENTRY_POINT` and `AUDITOR_ENTRY_POINT`. A failure names the run, the call and the first
field that differs.

The runs: every recorded run of v1 and v2 on their frozen code:
- v1.v13's 24 dev runs, which are v1.v11's, replayed exactly on v1.v13's code;
- v1.v13's 60 final benchmark runs, and its ablation's 60, with the loop's feedback off;
- v2's 24 dev runs and its 60 final benchmark runs, the auditor's loop then v1's;
- the gate reruns of v1.v13 and v2 in their freeze checks;
- the 200 cases of the 50 pairs, both systems, both halves, each ending at commit_features.

Left out: runs of earlier v1 versions, whose code differs, v2's rehearsals before its freeze, and
runs a harness failure cut short (they were run again).
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from agentic_ml.agents import loop
from agentic_ml.agents.calls import request_key
from agentic_ml.agents.model import Message, Reply, ToolSpec
from agentic_ml.core.run_record import RunRecord
from agentic_ml.paths import REPO_ROOT
from agentic_ml.team import auditor
from agentic_ml.team.audit_tools import AuditOnly
from agentic_ml.tools import mcp

ENTRY_POINT: Callable[..., loop.Outcome] = loop.run
AUDITOR_ENTRY_POINT: Callable[..., auditor.AuditOutcome] = auditor.run_loop
DATA = REPO_ROOT / "data"
# the records' system, and whether the loop's feedback was on
V1_SYSTEMS = {"v1.v11": True, "v1.v13": True, "v1.v13.no-feedback": False}
FINAL = ("scored", "failed")


class Broken(AssertionError):
    """The loop left the recorded run."""


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def first_difference(sent: Any, recorded: Any, where: str = "") -> str | None:
    """The path of the first field where two JSON values differ, or None."""
    if isinstance(sent, dict) and isinstance(recorded, dict):
        for key in sorted(set(sent) | set(recorded)):
            if key not in sent or key not in recorded:
                return f"{where}.{key}: only {'sent' if key in sent else 'recorded'}"
            found = first_difference(sent[key], recorded[key], f"{where}.{key}")
            if found:
                return found
        return None
    if isinstance(sent, list) and isinstance(recorded, list):
        for i, (a, b) in enumerate(zip(sent, recorded, strict=False)):
            found = first_difference(a, b, f"{where}[{i}]")
            if found:
                return found
        if len(sent) != len(recorded):
            return f"{where}: {len(sent)} items sent, {len(recorded)} recorded"
        return None
    return None if sent == recorded else f"{where}: {sent!r} sent, {recorded!r} recorded"


class RecordedModel:
    """The model's side: each request must have the recorded key; the answer is the recorded
    reply."""

    def __init__(self, run: str, settings: Mapping[str, Any], agent_dir: Path) -> None:
        self.run, self.name = run, settings["name"]
        self._settings = {k: settings[k] for k in ("context", "think", "temperature")}
        self.calls = lines(agent_dir / "calls.jsonl")
        self.transcript = json.loads((agent_dir / "transcript.json").read_text())
        self.answered = 0

    def settings(self) -> dict[str, Any]:
        return self._settings

    def reply(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], seed: int, timeout: float
    ) -> Reply:
        n = self.answered + 1
        if self.answered >= len(self.calls):
            raise Broken(f"{self.run}: call {n}: a request past the recorded {len(self.calls)}")
        entry = self.calls[self.answered]
        if request_key(self.name, self._settings, messages, tools, seed) != entry["key"]:
            # the recorded request isn't stored, only its key: the messages are compared with
            # the recorded transcript, which holds them as the run left them
            field = first_difference(list(messages), self.transcript[: len(messages)], "messages")
            raise Broken(f"{self.run}: call {n}: the request differs at "
                         f"{field or 'the settings, the tool specs or the seed'}")  # fmt: skip
        self.answered += 1
        return Reply.from_json(entry["reply"])


class RecordedTools:
    """The tools' side: each call must be the recorded one, by name and arguments; the answer is
    the result the loop received, as the trace holds it (the MCP `structuredContent`)."""

    def __init__(self, run: str, trace: Path, listed: Sequence[Mapping[str, Any]]) -> None:
        self.run, self.trace, self.served = run, lines(trace), 0
        self.listed = listed

    def specs(self) -> list[ToolSpec]:
        return [{"name": t["name"], "description": t["description"],
                 "parameters": t["inputSchema"]} for t in self.listed]  # fmt: skip

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        n = self.served + 1
        if self.served >= len(self.trace):
            raise Broken(f"{self.run}: tool call {n}: past the recorded {len(self.trace)}")
        entry = self.trace[self.served]
        if name != entry["tool"]:
            raise Broken(f"{self.run}: tool call {n}: {name} sent, {entry['tool']} recorded")
        field = first_difference(dict(arguments), entry["arguments"], "arguments")
        if field:
            raise Broken(f"{self.run}: tool call {n} ({name}): {field}")
        self.served += 1
        result: dict[str, Any] = entry["result"]
        return result

    def fits(self, name: str, arguments: Mapping[str, Any]) -> bool:
        return True  # never asked: the contract runs with no model to unload


@dataclass(frozen=True)
class Case:
    """One recorded run or pair case, and what its loops are given and must end with."""

    name: str
    folder: Path
    v2: bool
    settings: Mapping[str, Any]
    seed: int
    seconds: float
    max_calls: int
    feedback: bool
    stop_after: str | None
    agent: Mapping[str, Any]  # v1's loop's end and counts, as recorded
    auditor: Mapping[str, Any] | None  # the auditor's, for v2


def _record_case(path: Path) -> Case | None:
    record = RunRecord.load(path)
    v2 = record.system == "v2"
    if record.status not in FINAL or not (v2 or record.system in V1_SYSTEMS):
        return None
    agent = {"ended": record.agent_ended, "model_calls": record.model_calls,
             "tool_calls": record.tool_calls, "refused_calls": record.refused_calls,
             "unreadable_calls": record.unreadable_calls, "loop_tunes": record.loop_tunes,
             "cut_results": record.cut_results,
             "max_prompt_tokens": record.max_prompt_tokens}  # fmt: skip
    check = path.parent.parent.parent  # a freeze check's folder, or data/ for data/runs
    name = record.run_id if check == DATA else f"{check.name}/{record.run_id}"
    return Case(name=name, folder=path.parent, v2=v2, settings=record.model_settings or {},
                seed=record.seed, seconds=float(record.budget_seconds),
                max_calls=record.work.get("model_calls", loop.MODEL_CALLS),
                feedback=V1_SYSTEMS.get(record.system, True), stop_after=None, agent=agent,
                auditor=getattr(record, "auditor", None) if v2 else None)  # fmt: skip


def _pair_case(path: Path) -> Case:
    s = json.loads(path.read_text())
    v2 = s["system"] == "v2"
    settings = {**s["model"], "name": s["model"]["name"]}
    return Case(name=s["case_id"], folder=path.parent, v2=v2, settings=settings, seed=s["seed"],
                seconds=float(loop.MODEL_CALLS * 3600), max_calls=loop.MODEL_CALLS,
                feedback=True, stop_after="commit_features",
                agent={"ended": s["ended"], "model_calls": s["model_calls"]},
                auditor=s.get("auditor") if v2 else None)  # fmt: skip


def contract_cases() -> list[Case]:
    found = []
    records = [*sorted((DATA / "runs").glob("*/record.json")),
               *sorted((DATA / "freeze-checks").glob("*/runs/*/record.json"))]  # fmt: skip
    for path in records:
        case = _record_case(path)
        if case is not None and (path.parent.parent.parent == DATA
                                 or RunRecord.load(path).system in ("v1.v13", "v2")):  # fmt: skip
            found.append(case)
    found += [_pair_case(p) for p in sorted((DATA / "pairs" / "week11").glob("*/summary.json"))]
    return found


def _check(case: Case, checks: Mapping[str, tuple[Any, Any]]) -> None:
    for name, (got, recorded) in checks.items():
        if got != recorded:
            raise Broken(f"{case.name}: {name}: {got!r} here, {recorded!r} recorded")


def replay_contract(case: Case, entry_point: Callable[..., loop.Outcome] = ENTRY_POINT,
                    auditor_entry_point: Callable[..., auditor.AuditOutcome] = AUDITOR_ENTRY_POINT
                    ) -> None:  # fmt: skip
    max_calls = case.max_calls
    audit: auditor.AuditOutcome | None = None
    if case.v2:
        assert case.auditor is not None
        a_model = RecordedModel(f"{case.name} (auditor)", case.settings,
                                case.folder / "auditor" / "agent")  # fmt: skip
        a_tools = RecordedTools(f"{case.name} (auditor)", case.folder / "auditor" / "train" /
                                "trace.jsonl", AuditOnly.tool_list())  # fmt: skip
        audit = auditor_entry_point(
            a_model, a_tools, auditor.role(), seed=case.seed, seconds=case.seconds,
            context=a_model.settings()["context"],
            max_calls=min(auditor.AUDITOR_CALLS, max_calls), clock=lambda: 0.0,
        )  # fmt: skip
        recorded = case.auditor
        _check(case, {
            "the auditor's end": (audit.ended, recorded["ended"]),
            "the auditor's flags": (audit.flagged, recorded["flagged"]),
            "the auditor's model calls": (a_model.answered, len(a_model.calls)),
            "the auditor's model calls counted": (audit.model_calls, recorded["model_calls"]),
            "the auditor's tool calls": (a_tools.served, len(a_tools.trace)),
            "the auditor's tool calls counted": (audit.tool_calls, recorded["tool_calls"]),
            "the auditor's refused calls": (audit.refused_calls, recorded["refused_calls"]),
            "the auditor's unreadable calls": (audit.unreadable_calls,
                                               recorded["unreadable_calls"]),
        })  # fmt: skip
        field = first_difference(audit.transcript, a_model.transcript, "auditor transcript")
        if field:
            raise Broken(f"{case.name}: the auditor's transcript differs at {field}")
        if audit.flagged is None:  # it never recorded: there is no agent stage
            return
        max_calls -= audit.model_calls
    model = RecordedModel(case.name, case.settings, case.folder / "agent")
    tools = RecordedTools(case.name, case.folder / "train" / "trace.jsonl", mcp.tool_list())
    outcome = entry_point(
        model, tools, loop.role("v1"), seed=case.seed, seconds=case.seconds,
        context=model.settings()["context"], max_calls=max_calls, clock=lambda: 0.0,
        stop_after=case.stop_after, feedback=case.feedback,
    )  # fmt: skip
    got = {"ended": outcome.ended, "model_calls": outcome.model_calls,
           "tool_calls": outcome.tool_calls, "refused_calls": outcome.refused_calls,
           "unreadable_calls": outcome.unreadable_calls, "loop_tunes": outcome.loop_tunes,
           "cut_results": outcome.cut_results,
           "max_prompt_tokens": outcome.max_prompt_tokens}  # fmt: skip
    if audit is not None:  # a v2 record counts the auditor's calls with the agent's
        for name in ("model_calls", "tool_calls", "refused_calls", "unreadable_calls"):
            got[name] += getattr(audit, name)
    _check(case, {  # the end first: a request that differs ends the run as the model's stop
        "the end": (got["ended"], case.agent["ended"]),
        "model calls": (model.answered, len(model.calls)),
        "tool calls": (tools.served, len(tools.trace)),
        **{f"{name.replace('_', ' ')} counted": (got[name], value)
           for name, value in case.agent.items() if name != "ended"},
    })  # fmt: skip
    field = first_difference(outcome.transcript, model.transcript, "transcript")
    if field:
        raise Broken(f"{case.name}: the transcript differs at {field}")


CASES = contract_cases()
COUNTS = {
    "v1.v13's dev runs (v1.v11's)": 24,
    "v1.v13's benchmark runs": 60,
    "v1.v13.no-feedback's benchmark runs": 60,
    "v2's dev runs": 24,
    "v2's benchmark runs": 60,
    "v1.v13's gate reruns": 9,
    "v2's gate reruns": 18,
    "pair cases": 200,
}


def _kind(case: Case) -> str:
    if case.stop_after:
        return "pair cases"
    if "/" in case.name:
        return "v2's gate reruns" if case.v2 else "v1.v13's gate reruns"
    record = RunRecord.load(case.folder / "record.json")
    if case.v2:
        return f"v2's {record.role} runs"
    if record.system == "v1.v11":
        return "v1.v13's dev runs (v1.v11's)"
    return f"{record.system}'s benchmark runs"


def test_the_contract_has_every_recorded_run_of_v1_and_v2() -> None:
    found: dict[str, int] = {}
    for case in CASES:
        found[_kind(case)] = found.get(_kind(case), 0) + 1
    assert found == COUNTS


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_the_loops_keep_the_recorded_run(case: Case) -> None:
    replay_contract(case)


def _copy(case: Case, tmp_path: Path) -> Case:
    folder = tmp_path / case.folder.name
    for path in case.folder.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".jsonl"):
            target = folder / path.relative_to(case.folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    return Case(**{**case.__dict__, "folder": folder})


def test_the_contract_names_the_run_the_call_and_the_field(tmp_path: Path) -> None:
    case = _copy(next(c for c in CASES if not c.v2 and not c.stop_after), tmp_path)
    trace = lines(case.folder / "train" / "trace.jsonl")
    trace[0]["result"]["rows"] = -1  # a tool result the next request carries
    (case.folder / "train" / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in trace))
    with pytest.raises(Broken, match=rf"{case.name}: call 2: the request differs at messages"):
        replay_contract(case)


def test_the_contract_names_the_auditors_call_and_field(tmp_path: Path) -> None:
    case = _copy(next(c for c in CASES if c.v2 and not c.stop_after), tmp_path)
    trace = lines(case.folder / "auditor" / "train" / "trace.jsonl")
    trace[0]["result"]["about"] = "changed"  # the audit's result, which the next request carries
    (case.folder / "auditor" / "train" / "trace.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in trace)
    )
    with pytest.raises(Broken, match=rf"{case.name} \(auditor\): call 2: the request differs"):
        replay_contract(case)
