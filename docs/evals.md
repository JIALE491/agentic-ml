# Which checks a change must pass

The regression gate. Every suite the project has is listed here with the changes that
need it, so which one a change must pass is written down, not remembered.

```sh
zsh scripts/which-evals.sh              # the working tree's changes, staged or not, and new files
zsh scripts/which-evals.sh BASE [HEAD]  # the paths changed from BASE to HEAD
uv run agentic-ml which-evals PATH...   # the same, for paths given by hand
```

Each prints the checks in the order to run them, each with how to run it. CI's checks job
prints the list for the commit it checks.

## The table

A path can match several rows. A change must pass every check of every row it matches. The table
is `agentic_ml/platform/evals.py`'s `TABLE`; a test keeps this copy equal to it.

| Changed | Must pass |
| --- | --- |
| anything | lint, unit, quick, names |
| `src/` | docker |
| code a recorded run passes through (the package but `cli`, `api.py`, `platform` and `evaluation`) | ci-replays, v2-replays |
| v1's code: `agents`, `tools`, `core` but the run record, and `harness/agents.py` | new-version, v1-replays, v2-replays |
| a role prompt or a tool spec (`agents/roles`, `team/roles`, `tools/toolbox.py`, `tools/schema.py`, `team/audit_tools.py`) | new-version, dev-leak-suite |
| the auditor (`team/auditor.py`, `team/roles/auditor.md`, `team/audit_tools.py`, `team/jobs`) | new-version, dev-leak-suite, injection-cases, pair-rehearsal |
| the model or its settings (`agents/systems.py`) | model-check |
| the image (`docker/`, `uv.lock`, `pyproject.toml`, `sandbox/jobs`) | image, ci-replays |
| a part a freeze digest covers (v1's code, `freeze.COMPONENTS`, the batch scripts, `uv.lock`) | freeze-note |
| run records (`data/`, `registry/`) | verify-audit |


## The checks

| Check | What it is |
| --- | --- |
| lint | ruff, the formatter's check and mypy |
| unit | the unit tests, which include the loop-contract test on every recorded run and case |
| quick | `scripts/derived-check.sh`: a fresh clone rewrites every derived file and compares it |
| names | the three name checks before a commit: the staged file names, the staged diff and the message |
| docker | the Docker tests, on an image built from the commit |
| verify-audit | every test-set read belongs to one submission |
| image | the sandbox image built again, and its environment record compared with the last one |
| ci-replays | CI's replay job's steps from a fresh clone: wilt and kc1, seed 0, v1.v13 and v2, under the exact rule |
| v2-replays | v2's 24 dev runs replayed on the current code, each judged by `scripts/compare_runs.py` |
| v1-replays | v1.v13's 24 dev runs, the same way |
| new-version | a new version, which claims no old run unless every one replays exactly on it |
| dev-leak-suite | the dev leak suite, run as the new version |
| injection-cases | the auditor's prompt-injection cases, both sets, each counted apart: `scripts/injection-cases.sh FOLDER 1` and `FOLDER 2`, run as the new version |
| pair-rehearsal | the pairs' dev rehearsal, run as the new version |
| model-check | a new model check; no old run can be claimed |
| freeze-note | not a check: a part a freeze digest covers changed, so benchmark runs are refused until a new freeze |

## Why each row

- **Anything:** the checks before every commit (`docs/conventions.md`), and the quick check.
- **`src/`:** the Docker tests run before a commit that changes the package.
- **Code a recorded run passes through:** a change there can change a replay without changing
  v1's code, so CI's 4 replays and v2's 24 dev replays show it doesn't. v2's runs cover v1's agent too. `cli`, `api.py`, `platform` and
  `evaluation` are outside it: they start runs or read records, and the unit tests and the
  quick check cover them.
- **v1's code:** a new version, which takes the old runs only if all of them replay exactly on
  it. v2 runs v1's agent, so v2's runs must replay too.
- **A role prompt or a tool spec:** the requests change, so nothing replays; it is a new version
  that claims no old run, judged afresh on the dev leak suite.
- **The auditor:** the same, and also the injection cases, both sets, and the pair rehearsal,
  which measure what the auditor is for.
- **The model or its settings:** a new model check.
- **The image:** the environment record and CI's replays.
- **A frozen part:** the freeze's guard refuses benchmark runs.
- **Run records:** the vault check, with the quick check already in "anything".
