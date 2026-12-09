# The code's conventions

How the code is laid out, and the rules every change keeps.

## The layers

Imports point down only. No import sits inside a function to get around a cycle. Two exceptions
remain: `harness/preflight.py` imports `team` inside `plantings()`, and `api.py` and `cli` import
each other inside `create_app` and `cmd_serve`. Imports of heavy or host-only libraries inside a function (lightgbm, flaml, openml,
uvicorn) are not cycles and are allowed.

| Layer | What it holds | May import |
| --- | --- | --- |
| `core` | cross-validation, learners, features, the audit's statistics, the run record | nothing in the package |
| `tools` | the ToolBox and its MCP server: v1's tools | `core` |
| `agents` | the loop, the model adapters, the role prompts | `tools`, `core` |
| `baselines` | FLAML, LightGBM, logistic regression, the no-LLM baseline | `tools`, `core` |
| `data` | the draw, the splits, the planted leaks and pairs, the dataset registry | `core` |
| `sandbox/jobs` | what runs inside the container | `tools`, `baselines`, `core`, `data` |
| `sandbox/docker.py` | the host's side of the container | `core` |
| `evaluation` | what is computed from records: criteria, gate, reports, the trace reader | `core`, `data`, `tools` |
| `harness` | what runs things: the runner, vault, replay, rebuild, checks, freeze, lock | all of the above |
| `cli` | parses arguments, calls one function, prints | all of the above |
| `team` | v2: the auditor, the drop, the pairs, and its commands in `team/cli.py` | all but `cli` |
| `team/jobs` | what runs inside v2's audit container | `tools`, `team.audit_tools` |
| `api.py` | the local API, an entry point beside `cli` | all but `cli`, apart from the exception above |
| `platform` | the tooling around the runs (trials, your own data, the trace view, the regression gate, v2.guard and v2.strip), outside v1's code and every freeze digest | all but `cli` and `api.py` |
| `paths.py` | every path the package names | nothing in the package; every layer may import it |

- **v1's code** is `agents`, `tools`, `core` but the run record, the tool server and
  `harness/agents.py`. Changing it makes a new version. A version takes an older one's
  runs only if they all replay exactly on its code.
- **The container's side never imports the host's.** A job module imports nothing from
  `harness`, `evaluation` or `cli`, and the host never imports a job module.

## The CLI

- A command parses its arguments, calls one function in `harness`, `evaluation` or `team`, and
  prints what it returns. It holds no loop over runs or cases, and no rule.
- Commands are grouped by when they are used: `cli/setup.py`, `cli/runs.py`, `cli/checks.py`,
  `cli/reports.py`, and `cli/history.py` for the pilot's one-off measurements, which are kept as
  they ran, since the published records cite their outputs.
- Tests reach the logic in its own module. A test of a command itself goes through `cli.main`.

## State

- Every path into `registry/` is named once, in `paths.py`.
- A worktree's data folder names its checkout in `data/checkout.json`: its runs take its
  prefix and its test reads go in its own audit log.
- A measurement file gains entries through `measure.save` and never loses one.
- A derived file is listed in `derived_files`, is written from tracked files alone, and a fresh
  clone writes it byte for byte. The quick check, `scripts/derived-check.sh`, proves it.

## Traces and records

- One reader of a run's trace: `evaluation/run_files.py`. It gives each call's arguments as the
  tools read them (`toolbox.as_read`), so no reader takes the arguments as sent. The
  replay alone compares raw trace lines.
- One function names a version: `v1`, `v1.v14`, `v1.v13.no-feedback`.

## Errors

- No silent fallback. A missing file, record or model is an error that says what is
  missing, never a default.
- A broad `except Exception` only where a failure is sorted into the system's or the harness's,
  with a comment saying which.
- A command reports a refusal or a failed check by printing it and returning its exit code. A
  refusal goes to stderr, so a command whose output is data never prints one into it.
- Exit codes: 0 done; 1 couldn't; `steps.RECORDED` (2) recorded a negative result;
  `steps.RUNS_AGAIN` (3) stopped for the harness, and runs again; `steps.PAUSED` (4); and
  `steps.USAGE` (64) for wrong arguments, which argparse would otherwise report as 2. `uv run`
  itself still exits 2 if it can't start the command at all.

## Before every commit

[Which checks a change must pass](evals.md) lists them by the paths changed, and
`scripts/which-evals.sh` prints them for the working tree. Every change needs:

- ruff, the formatter's check, mypy, the unit tests, and the Docker tests if `src/` changed;
- the quick check;
- the name checks on the staged file names, the staged diff and the commit message.

## While a batch runs

No code changes, nothing heavy, documents only. One batch at a time on a machine.
