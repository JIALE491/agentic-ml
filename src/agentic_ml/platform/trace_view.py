"""One run's trace, built after the fact from the files it already wrote.

A run's facts are spread over four files: the record (its steps, containers and totals), the
call log (each model call's reply, tokens and seconds), the tool trace (each tool call, its
result and when it ended) and, for v2, the auditor's own call log and trace. This joins them
into one tree of spans: the run, its containers, its stages (the auditor, the agent), each model
call, and under each the tool calls it asked for.

It reads files and writes one file. It sends no request and makes no network call, so it can't
change a run, and it works on every recorded run.

**What is recorded and what is derived.** The record's steps carry clock times. Model and tool
calls don't: the call log has each call's length, and the trace each tool call's seconds since
the loop started (`elapsed`). So a call's start and end are derived, from the stage's start and
those lengths, and every such span says so (`agentic_ml.timing`). A field a log lacks is listed
in the span's `agentic_ml.missing`, never filled in.

**Which tool calls a model call asked for.** The trace holds the calls that reached the tools;
the loop refuses some before they do, and makes some itself (`loop_tunes` in the record). The
join goes in order, by tool name, and where a name repeats, by time: a tool call belongs to the
last model call that had ended by the time it ran. On the 407 runs whose transcripts hold every
tool result, this join equals the transcripts' own.

The output is OpenTelemetry's JSON encoding of spans (OTLP/JSON), one file per run.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation import run_files

SCOPE = "agentic_ml.platform.trace_view"
DERIVED = "derived: seconds since the loop's start, taken as its stage's start"
RECORDED = "recorded: the record's steps"
TOLERANCE = 0.25  # seconds of loop overhead between a model call's end and its tool call
CALL_FIELDS = ("input_tokens", "output_tokens", "seconds", "load_seconds")
_CONTAINER = re.compile(
    r"^(?P<what>\w+) container (?P<event>launched|exited)(: code (?P<code>-?\d+))?"
)


class TraceError(RuntimeError):
    """A run's files can't be joined into one trace: what is missing or doesn't fit is named."""


@dataclass
class Span:
    name: str
    start: float  # seconds since the epoch
    end: float
    attributes: dict[str, Any] = field(default_factory=dict)
    children: list[Span] = field(default_factory=list)


@dataclass(frozen=True)
class _Stage:
    """One agent's files: its call log and its tool trace."""

    name: str  # "agent" or "auditor"
    calls: Path
    trace: Path


def _time(stamp: str) -> float:
    return datetime.fromisoformat(stamp).timestamp()


def _steps(record: RunRecord) -> list[tuple[float, str]]:
    found = []
    for step in record.steps:
        stamp, _, text = step.partition(" ")
        found.append((_time(stamp), text))
    return found


def _calls(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(line) for line in path.read_text().splitlines() if line]
    except (OSError, json.JSONDecodeError) as error:
        raise TraceError(f"{path} can't be read as a call log: {error}") from None


def join(
    calls: list[dict[str, Any]], trace: list[dict[str, Any]], forced: set[int]
) -> tuple[list[tuple[int, int]], list[int | None]]:
    """The tool calls each model call asked for, as (model call, its n-th call) in order, and for
    each the index of its trace entry, or None if the loop refused it before the tools. Trace
    entries in `forced` were made by the loop, not asked for."""
    ends = list(itertools.accumulate(float(c.get("wall_seconds") or 0.0) for c in calls))
    asked = [
        (m, n)
        for m, c in enumerate(calls)
        for n, _ in enumerate(c["reply"].get("tool_calls") or [])
    ]
    names = [calls[m]["reply"]["tool_calls"][n]["name"] for m, n in asked]
    found: list[int | None] = [None] * len(asked)
    tools_before, last = 0.0, -1
    for k, entry in enumerate(trace):
        tools_before += float(entry.get("seconds") or 0.0)
        if entry["call"] in forced:
            continue
        model_time = float(entry["elapsed"]) - tools_before
        same = [a for a in range(last + 1, len(asked)) if names[a] == entry["tool"]]
        if not same:
            raise TraceError(
                f"tool call {entry['call']} ({entry['tool']}) matches no call a "
                "model asked for after the last one joined"
            )
        ended = [a for a in same if ends[asked[a][0]] <= model_time + TOLERANCE]
        model = asked[ended[-1]][0] if ended else asked[same[0]][0]  # the last one ended by then
        last = next(a for a in same if asked[a][0] == model)  # its first such call not yet joined
        found[last] = k
    return asked, found


def _stage_span(stage: _Stage, start: float, tunes: dict[int, int]) -> Span:
    """One agent's model calls and tool calls. `tunes` maps each tool call the loop made itself
    (the record's `loop_tunes`) to the model call whose asked call it answered."""
    calls = _calls(stage.calls)
    trace = run_files.trace(stage.trace.parent) if stage.trace.is_file() else []
    asked, joined = join(calls, trace, set(tunes))
    span = Span(stage.name, start, start, {"agentic_ml.timing": DERIVED})
    clock = start
    by_call: dict[int, list[tuple[int, int | None]]] = {}
    for (m, n), k in zip(asked, joined, strict=True):
        by_call.setdefault(m, []).append((n, k))
    made = {
        model - 1: k
        for k, e in enumerate(trace)
        for call, model in tunes.items()
        if e["call"] == call
    }
    for m, call in enumerate(calls):
        reply = call["reply"]
        missing = [f for f in CALL_FIELDS if reply.get(f) is None]
        missing += [] if call.get("wall_seconds") is not None else ["wall_seconds"]
        wall = float(call.get("wall_seconds") or 0.0)
        attributes: dict[str, Any] = {
            "agentic_ml.model_call": m + 1,
            "agentic_ml.timing": DERIVED,
            "gen_ai.usage.input_tokens": reply.get("input_tokens"),
            "gen_ai.usage.output_tokens": reply.get("output_tokens"),
            "agentic_ml.model_seconds": reply.get("seconds"),
            "agentic_ml.load_seconds": reply.get("load_seconds"),
            "agentic_ml.tool_calls_asked": len(reply.get("tool_calls") or []),
            "agentic_ml.unreadable": bool(reply.get("unreadable")),
            "agentic_ml.reply_characters": len(reply.get("text") or ""),
        }
        if missing:
            attributes["agentic_ml.missing"] = missing
        model = Span(
            f"model call {m + 1}",
            clock,
            clock + wall,
            {k: v for k, v in attributes.items() if v is not None},
        )
        clock = model.end
        for n, k in by_call.get(m, []):
            name = reply["tool_calls"][n]["name"]
            if k is not None:
                tool = _tool_span(trace[k], start)
            elif m in made:  # the loop answered it with its own tune (the record's loop_tunes)
                tune = _tool_span(trace[made.pop(m)], start, made_by_loop=True)
                tool = Span(
                    f"{name} (answered by the loop's tune)",
                    tune.start,
                    tune.end,
                    {
                        "agentic_ml.tool": name,
                        "agentic_ml.answered_by": "loop",
                        "agentic_ml.timing": DERIVED,
                    },
                    [tune],
                )
            else:  # refused by the loop: it never reached the tools
                tool = Span(
                    f"{name} (refused by the loop)",
                    clock,
                    clock,
                    {
                        "agentic_ml.tool": name,
                        "agentic_ml.refused_by": "loop",
                        "agentic_ml.timing": DERIVED,
                    },
                )
            clock = max(clock, tool.end)
            model.children.append(tool)
        if m in made:  # a tune the loop made with no asked call left to answer
            tool = _tool_span(trace[made.pop(m)], start, made_by_loop=True)
            clock = max(clock, tool.end)
            model.children.append(tool)
        span.children.append(model)
    if made:
        raise TraceError(
            f"{stage.calls}: the loop's tunes after model calls "
            f"{sorted(m + 1 for m in made)} have no such model call"
        )
    span.end = clock
    return span


def _tool_span(entry: dict[str, Any], loop_start: float, made_by_loop: bool = False) -> Span:
    end = loop_start + float(entry["elapsed"])
    seconds = float(entry.get("seconds") or 0.0)
    result = entry.get("result", {})
    attributes = {
        "agentic_ml.tool": entry["tool"],
        "agentic_ml.tool_call": entry["call"],
        "agentic_ml.arguments": json.dumps(entry.get("arguments", {}), sort_keys=True),
        "agentic_ml.result_bytes": len(json.dumps(result)),
        "agentic_ml.refused_by": "tools" if "error" in result else "",
        "agentic_ml.cv_fits": len(entry.get("cv_seconds") or []),
        "agentic_ml.timing": DERIVED,
    }
    if made_by_loop:
        attributes["agentic_ml.made_by"] = "loop"
    name = entry["tool"] + (" (refused by the tools)" if "error" in result else "")
    return Span(name, end - seconds, end, {k: v for k, v in attributes.items() if v != ""})


def _containers(steps: list[tuple[float, str]]) -> list[Span]:
    open_: dict[str, float] = {}
    found = []
    for stamp, text in steps:
        match = _CONTAINER.match(text)
        if not match:
            continue
        what = match["what"]
        if match["event"] == "launched":
            open_[what] = stamp
        elif what in open_:
            found.append(
                Span(
                    f"{what} container",
                    open_.pop(what),
                    stamp,
                    {
                        "agentic_ml.exit_code": int(match["code"] or 0),
                        "agentic_ml.timing": RECORDED,
                    },
                )
            )
    return found


def build(folder: Path) -> Span:
    """A run's trace from its folder: the record, its call logs and its traces."""
    path = folder / "record.json"
    if not path.is_file():
        raise TraceError(f"{folder} has no record.json")
    record = RunRecord.load(path)
    steps = _steps(record)
    start = _time(record.started)
    end = max([start, *(stamp for stamp, _ in steps)])
    root = Span(
        f"run {record.run_id}",
        start,
        end,
        {
            "agentic_ml.run_id": record.run_id,
            "agentic_ml.system": record.system,
            "agentic_ml.dataset": record.dataset_id,
            "agentic_ml.role": record.role,
            "agentic_ml.seed": record.seed,
            "agentic_ml.status": record.status,
            "agentic_ml.timing": RECORDED,
        },
    )
    for name, value in (
        ("estimate", record.estimate),
        ("score", record.score),
        ("failure", record.failure),
        ("model_calls", record.model_calls),
        ("model_seconds", record.model_seconds),
        ("max_prompt_tokens", record.max_prompt_tokens),
    ):
        if value is not None:
            root.attributes[f"agentic_ml.{name}"] = value
    if "steps" not in json.loads(path.read_text()):  # records from before the harness's log
        root.attributes["agentic_ml.missing"] = ["steps"]
    containers = _containers(steps)
    root.children.extend(containers)
    training = next((c for c in containers if c.name == "training container"), None)
    stage_start = training.start if training else start
    tunes = {
        int(t["tool_call"]): int(t["model_call"])
        for t in (getattr(record, "loop_tunes", None) or [])
    }
    auditor = folder / "auditor"
    if (auditor / "agent" / "calls.jsonl").is_file():
        audit = _stage_span(
            _Stage("auditor", auditor / "agent" / "calls.jsonl", auditor / "train" / "trace.jsonl"),
            stage_start,
            {},
        )
        recorded = (getattr(record, "auditor", None) or {}).get("seconds")
        if recorded is not None:  # the record's own length of the stage, the container included
            audit.end = max(audit.end, stage_start + float(recorded))
        (training or root).children.append(audit)
        stage_start = audit.end
    if (folder / "agent" / "calls.jsonl").is_file():
        agent = _stage_span(
            _Stage("agent", folder / "agent" / "calls.jsonl", folder / "train" / "trace.jsonl"),
            stage_start,
            tunes,
        )
        (training or root).children.append(agent)
    root.end = max(root.end, *(_ends(root)))
    return root


def _ends(span: Span) -> list[float]:
    return [span.end, *(e for child in span.children for e in _ends(child))]


def spans(root: Span) -> list[Span]:
    """Every span, the root first, depth first."""
    return [root, *(s for child in root.children for s in spans(child))]


def _id(*parts: str, size: int) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:size]


def _value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, list):
        return {"arrayValue": {"values": [_value(v) for v in value]}}
    return {"stringValue": str(value)}


def otlp(root: Span) -> dict[str, Any]:
    """The trace in OpenTelemetry's JSON encoding (OTLP/JSON): ids derived from the run id and
    each span's path, so the same run gives the same file."""
    run_id = str(root.attributes["agentic_ml.run_id"])
    trace_id = _id(run_id, size=32)
    out: list[dict[str, Any]] = []

    def walk(span: Span, path: str, parent: str) -> None:
        span_id = _id(run_id, path, size=16)
        failed = (
            "refused_by" in " ".join(span.attributes)
            or span.attributes.get("agentic_ml.status") == "failed"
        )
        entry: dict[str, Any] = {
            "traceId": trace_id,
            "spanId": span_id,
            "name": span.name,
            "kind": 1,
            "startTimeUnixNano": str(round(span.start * 1e9)),
            "endTimeUnixNano": str(round(span.end * 1e9)),
            "attributes": [{"key": k, "value": _value(v)} for k, v in span.attributes.items()],
            "status": {"code": 2 if failed else 1},
        }
        if parent:
            entry["parentSpanId"] = parent
        out.append(entry)
        for n, child in enumerate(span.children):
            walk(child, f"{path}/{n}", span_id)

    walk(root, "0", "")
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [{"key": "service.name", "value": {"stringValue": "agentic-ml"}}]
                },
                "scopeSpans": [{"scope": {"name": SCOPE}, "spans": out}],
            }
        ]
    }


def summary(root: Span) -> list[str]:
    """A few lines a person reads: each stage's calls, tokens and refusals, and the containers."""
    a = root.attributes
    lines = [
        f"{a['agentic_ml.run_id']}: {a['agentic_ml.system']} on {a['agentic_ml.dataset']}, "
        f"seed {a['agentic_ml.seed']}, {a['agentic_ml.role']}; {a['agentic_ml.status']}"
    ]
    for span in spans(root):
        if span.name.endswith("container"):
            lines.append(
                f"  {span.name}: {span.end - span.start:.0f} s, exit "
                f"{span.attributes['agentic_ml.exit_code']}"
            )
        if span.name in ("auditor", "agent"):
            models = [c for c in span.children if c.name.startswith("model call")]
            tools = [t for m in models for t in m.children]  # the calls the model asked for
            by_loop = sum(t.attributes.get("agentic_ml.refused_by") == "loop" for t in tools)
            by_tools = sum(t.attributes.get("agentic_ml.refused_by") == "tools" for t in tools)
            tuned = sum(t.attributes.get("agentic_ml.answered_by") == "loop" for t in tools)
            tokens_in = sum(m.attributes.get("gen_ai.usage.input_tokens", 0) for m in models)
            tokens_out = sum(m.attributes.get("gen_ai.usage.output_tokens", 0) for m in models)
            missing = sorted(
                {f for m in models for f in m.attributes.get("agentic_ml.missing", [])}
            )
            lines.append(
                f"  {span.name}: {len(models)} model calls, {span.end - span.start:.0f} s; "
                f"{tokens_in} tokens in, {tokens_out} out; {len(tools)} tool calls asked: "
                f"{by_tools} refused by the tools, {by_loop} by the loop, {tuned} answered by "
                "the loop's tune"
                + (f"; missing from the log: {', '.join(missing)}" if missing else "")
            )
    lines.append(f"  call times are {DERIVED}")
    return lines
