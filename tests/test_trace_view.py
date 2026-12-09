"""The trace view: one run's trace, joined from the files it wrote, as OTLP/JSON.
The golden traces are a v1 run with a loop refusal, a tools' refusal and the loop's own tune,
and a v2 run with its auditor."""

import json
import shutil
import socket
from pathlib import Path
from typing import Any

import pytest

from agentic_ml import cli
from agentic_ml.paths import REPO_ROOT
from agentic_ml.platform import trace_view

RUNS = REPO_ROOT / "data" / "runs"
GOLDEN = REPO_ROOT / "tests" / "golden"
V1_RUN, V2_RUN = "v1.v13-40983-s2-a1", "v2-31-s0-a1"


def _otlp_spans(trace: dict[str, Any]) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = trace["resourceSpans"][0]["scopeSpans"][0]["spans"]
    return spans


@pytest.mark.parametrize("run", [V1_RUN, V2_RUN])
def test_a_trace_equals_its_golden_copy_field_by_field(run: str) -> None:
    built = _otlp_spans(trace_view.otlp(trace_view.build(RUNS / run)))
    golden = _otlp_spans(json.loads((GOLDEN / f"trace-{run}.otlp.json").read_text()))
    assert len(built) == len(golden)
    for new, old in zip(built, golden, strict=True):
        for key in old:
            assert new[key] == old[key], (old["name"], key)


def test_every_runs_trace_has_its_records_counts() -> None:
    """Every recorded run: the model calls, the tool calls asked, the refused ones and the
    largest prompt are the record's own, and every traced tool call is placed once."""
    checked = 0
    for path in sorted(RUNS.glob("*/record.json")):
        record = json.loads(path.read_text())
        spans = trace_view.spans(trace_view.build(path.parent))
        models = [s for s in spans if s.name.startswith("model call")]
        if not models:
            continue
        asked = [t for m in models for t in m.children]
        traced = [s for s in spans if "agentic_ml.tool_call" in s.attributes]
        logs = [path.parent / "train", path.parent / "auditor" / "train"]
        lines = sum(len((d / "trace.jsonl").read_text().splitlines()) for d in logs
                    if (d / "trace.jsonl").is_file())  # fmt: skip
        refused = sum(s.attributes.get("agentic_ml.refused_by") in ("loop", "tools") for s in spans)
        largest = max(m.attributes["gen_ai.usage.input_tokens"] for m in models)
        if record.get("model_calls") is None:  # a harness failure's attempt has no totals
            continue
        assert len(models) == record["model_calls"], path
        assert len(asked) == record["tool_calls"], path
        assert refused == record["refused_calls"], path
        assert len(traced) == lines, path
        if "max_prompt_tokens" in record:
            assert largest == record["max_prompt_tokens"], path
        checked += 1
    assert checked >= 340  # 342 runs on 5 Dec 2026


@pytest.mark.parametrize("run", [V1_RUN, V2_RUN])
def test_the_join_is_the_transcripts_own(run: str) -> None:
    """Each tool message in the transcript is its trace entry's result (with the calls left
    added), or a refusal the loop wrote; the join finds the same pairs from the logs alone."""
    folder = RUNS / run
    record = json.loads((folder / "record.json").read_text())
    tunes = {t["tool_call"] for t in record.get("loop_tunes") or []}
    calls = [json.loads(x) for x in (folder / "agent" / "calls.jsonl").read_text().splitlines()]
    trace = [json.loads(x) for x in (folder / "train" / "trace.jsonl").read_text().splitlines()]
    transcript = json.loads((folder / "agent" / "transcript.json").read_text())
    expected: list[int | None] = []
    k = 0
    for message in (m for m in transcript if m["role"] == "tool"):
        content = json.loads(message["content"])
        content.pop("model_calls_left", None)
        while k < len(trace) and trace[k]["call"] in tunes:
            k += 1
        if k < len(trace) and content == trace[k]["result"]:
            expected.append(k)
            k += 1
        else:
            expected.append(None)
    assert trace_view.join(calls, trace, tunes)[1] == expected


def test_a_field_a_log_lacks_is_marked_missing_never_filled_in(tmp_path: Path) -> None:
    folder = tmp_path / V1_RUN
    shutil.copytree(RUNS / V1_RUN, folder, ignore=shutil.ignore_patterns("*.parquet", "*.joblib"))
    log = folder / "agent" / "calls.jsonl"
    calls = [json.loads(x) for x in log.read_text().splitlines()]
    del calls[0]["reply"]["input_tokens"]
    log.write_text("".join(json.dumps(c) + "\n" for c in calls))
    first = next(s for s in trace_view.spans(trace_view.build(folder)) if s.name == "model call 1")
    assert first.attributes["agentic_ml.missing"] == ["input_tokens"]
    assert "gen_ai.usage.input_tokens" not in first.attributes
    assert "missing from the log: input_tokens" in "\n".join(
        trace_view.summary(trace_view.build(folder))
    )


def test_the_file_is_otlp_json_with_one_trace_and_every_parent_in_it() -> None:
    spans = _otlp_spans(trace_view.otlp(trace_view.build(RUNS / V2_RUN)))
    ids = {s["spanId"] for s in spans}
    assert len(ids) == len(spans) and len({s["traceId"] for s in spans}) == 1
    for span in spans:
        assert len(span["traceId"]) == 32 and len(span["spanId"]) == 16
        assert int(span["startTimeUnixNano"]) <= int(span["endTimeUnixNano"])
        assert span.get("parentSpanId", next(iter(ids))) in ids
        for attribute in span["attributes"]:
            assert set(attribute["value"]) <= {"stringValue", "intValue", "doubleValue",
                                               "boolValue", "arrayValue"}  # fmt: skip
    assert sum("parentSpanId" not in s for s in spans) == 1


def test_a_run_with_no_agent_has_its_containers_only() -> None:
    spans = trace_view.spans(trace_view.build(RUNS / "lgbm-1067-s0-a1"))
    assert [s.name for s in spans[1:]] == ["training container", "scoring container"]


def test_a_record_from_before_the_step_log_says_its_steps_are_missing() -> None:
    root = trace_view.build(RUNS / "lgbm-31-s0-a1")
    assert root.attributes["agentic_ml.missing"] == ["steps"] and root.children == []


def test_a_trace_reads_files_and_opens_no_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the trace view opened a connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    trace_view.otlp(trace_view.build(RUNS / V2_RUN))


def test_the_command_writes_the_file_and_prints_the_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "t.json"
    assert cli.main(["trace", V2_RUN, "--out", str(out)]) == 0
    assert _otlp_spans(json.loads(out.read_text()))[0]["name"] == f"run {V2_RUN}"
    assert "auditor: 2 model calls" in capsys.readouterr().out
    assert cli.main(["trace", "no-such-run"]) == 1
    assert "has no record.json" in capsys.readouterr().err
