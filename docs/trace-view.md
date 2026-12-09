# The trace view

One run's trace, built after the fact from the files the run already wrote.

```sh
uv run agentic-ml trace v2-31-s0-a1            # writes data/traces/v2-31-s0-a1.otlp.json
uv run agentic-ml trace RUN --out trace.json   # or a file of your choice; RUN may be a folder
```

It prints a summary and writes one file in OpenTelemetry's JSON encoding of spans (OTLP/JSON):

```text
v2-31-s0-a1: v2 on 31, seed 0, dev; scored
  training container: 565 s, exit 0
  auditor: 2 model calls, 63 s; 1570 tokens in, 2004 out; 2 tool calls asked: 0 refused by the tools, 0 by the loop, 0 answered by the loop's tune
  agent: 13 model calls, 497 s; 111707 tokens in, 10872 out; 12 tool calls asked: 0 refused by the tools, 2 by the loop, 1 answered by the loop's tune
  scoring container: 2 s, exit 0
  call times are derived: seconds since the loop's start, taken as its stage's start
```

## The spans

```text
run                                   the record: system, dataset, seed, role, status, score
├── training container                the record's steps: launched and exited, with the exit code
│   ├── auditor                       v2 only: its own call log and trace
│   │   └── model call N              tokens in and out, model seconds, load seconds, tool calls asked
│   │       └── tool call             arguments, result size, refused or not, CV fits
│   └── agent
│       └── model call N
│           ├── tool call
│           ├── finish (refused by the loop)
│           └── finish (answered by the loop's tune)
│               └── tune              the call the loop made itself
└── scoring container
```

## What it reads, and what it doesn't claim

- **It reads** the record, the call logs and the tool traces: the files a fresh clone holds. It
  writes one file and sends no request, so it can't change a run. A test shows it opens no
  connection.
- **Clock times come from the record's steps** only. The call log has each model call's length,
  and the trace each tool call's seconds since the loop started. So model and tool calls' times
  are derived from the stage's start, and every such span says so in `agentic_ml.timing`.
- **A field a log lacks is listed in `agentic_ml.missing`, never filled in.** The 72 baseline
  records from before the harness logged its steps have no containers, and say `steps` is
  missing.
- **Which tool calls a model call asked for** is joined from the logs: in order, by tool name,
  and by time where a name repeats. On every run whose transcript holds each tool result (407
  agents and auditors), the join equals the transcript's; on all 753 runs in `data/runs`, each
  trace's model calls, tool calls asked and refused calls equal its record's.
- **No viewer is named here.** The file follows the OTLP/JSON encoding, and a test checks its
  shape, but it hasn't been opened in a tracing tool.
