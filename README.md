# Agentic ML

Agents that turn a tabular dataset into a validated model and an honest report.
Every run is scored on held-out test data that the agents never see.

## Background

Give an LLM agent a dataset and a set of ML tools, and it can build a good classifier. But an
agent judged on its score can cheat without meaning to: if a column was recorded after the
outcome (a call's duration, a test done for the diagnosis), it raises the score, and an agent that
has seen that score tends to keep it. The model then looks excellent and fails in real use.

This project builds such agents and measures them honestly:

- **v1** is one agent that audits the columns, trains and tunes models through the tools, and
  reports a locked estimate of its own score.
- **v2** puts a separate **auditor** in front of v1. The auditor reads the data's audit and the
  column descriptions, but never sees a score, and its decision on each column is binding.
- Both are compared with **FLAML** (an AutoML library), default **LightGBM**, logistic
  regression and a fixed **no-LLM rule**, on the same splits, budget and limits.

The question it answers: **does an auditor that never sees scores keep out leaks that a single
agent keeps once it has seen them raise its score?**

## Results

On 20 benchmark datasets from OpenML-CC18, 3 seeds each:

- **v1 is close to FLAML:** median test ROC AUC 0.9556 against 0.9569, with honest estimates of
  its own score.
- **v2 keeps leaks out where v1 doesn't.** On 50 pairs of planted columns, identical except that
  one is described as known *before* the outcome and the other *after* it, v2 left the "after"
  column out in all 50; v1 in 14. v1 had flagged it every time, then kept it after seeing it
  help. (Exact McNemar test, p = 4.1 × 10⁻⁹.)
- **The price:** v2's audit rules also dropped two real columns, the call's duration on
  bank-marketing and a thyroid test on sick, which cost it accuracy on those two datasets
  (median 0.034 below FLAML). Both are columns a realistic model may not have. An exploratory
  check made after the benchmark removed the call's duration for every system with
  `--known-later`: over seeds 0 to 2, v2.strip's mean was 0.8006 and FLAML's 0.8007, against
  about 0.80 and 0.935 on the benchmark, where FLAML kept it
  ([Tried here](docs/your-data.md#bank-marketing-with-the-call-length-removed)).

| | v1 | v2 |
| --- | --- | --- |
| "After" columns kept out, on 50 pairs | 14 of 50 | **50 of 50** |
| Honest estimates | yes | yes |
| Median test ROC AUC against FLAML's | −0.0013 | −0.034 |

Every run is recorded and replays exactly, from a fresh clone, with no model calls. The full
results, with the five pre-registered criteria, are in [docs/results.md](docs/results.md).

## How it works

```
your data ──► sealed split ──► [ auditor ] ──► [ agent + ML tools ] ──► model ──► scored once
                 │                (v2 only)         in a sandbox                    by the vault
                 └── test labels go to a vault no container can read
```

- **The agent** runs a tool-calling loop on a local LLM (LangGraph, Ollama). Its tools run in a
  locked Docker sandbox through MCP: no network, read-only, capped memory and CPU.
- **The tools** enforce the order: audit every column, train a baseline, choose features and
  models, then `finish` once. The final estimate is computed by code on fresh folds, not by the
  LLM.
- **The vault** holds the test labels. Each run submits predictions once, and every access is
  logged.
- **Every run** keeps its model calls, tool calls and results, so it can be replayed and checked
  byte for byte.

## Quick start

**Requirements**

| | |
| --- | --- |
| Operating system | **Linux** or **macOS**. On **Windows**, use WSL 2 (Ubuntu) with Docker Desktop's WSL integration; this is untested. Native Windows isn't supported. |
| Tools | [Docker](https://docs.docker.com/get-docker/), [uv](https://docs.astral.sh/uv/), Python 3.12 (uv installs it), git and zsh |
| Model, for new runs | [Ollama](https://ollama.com) with a tool-calling model; the published runs used `lfm3:1.7b` |
| Memory | 8 GB of RAM is enough for the published model |
| Cost | none: the model runs locally |

**Install and check**

```sh
git clone https://github.com/JIALE491/agentic-ml.git && cd agentic-ml
uv sync --locked
uv run agentic-ml build-sandbox   # the sandbox image
uv run agentic-ml doctor          # checks Docker, the image, Ollama and the model, and says how to fix each
```

**Run it on your own data** (any tabular classification dataset, CSV or Parquet):

```sh
uv run agentic-ml data-add churn.csv --target churned   # checks it, seals a test split
uv run agentic-ml data-run churn --system v2.strip      # the agents build and score a model
uv run agentic-ml data-report churn                     # its test score beside FLAML's
```

Your data stays in `mydata/`, on your machine. Guide: [docs/your-data.md](docs/your-data.md).

**Use another model:** any model Ollama serves, or any local server with the OpenAI chat API
(vLLM, llama.cpp, LM Studio), saved once by name with `model-add` and chosen with `--profile`:
[docs/other-models.md](docs/other-models.md).

**Run the API with Docker** (no Python needed on the host, only Docker, and Ollama for runs):

```sh
docker compose run --rm api build-sandbox   # the sandbox image, once
docker compose up --build -d                # the API, on http://127.0.0.1:8000
curl http://127.0.0.1:8000/health           # check it answers
docker compose run --rm api doctor          # the readiness check, from inside the container
docker compose down                         # stop it
```

Run these from the repository's root. The container uses the host's Docker for the sandbox, so
it stays on 127.0.0.1 for local use only. Details: [docs/docker.md](docs/docker.md).

## Also included

- **A local API** (FastAPI): records, runs, progress as Server-Sent Events, cancel, predictions,
  and an approval mode ([docs/api.md](docs/api.md)).
- **A trace of every run** in OpenTelemetry's format ([docs/trace-view.md](docs/trace-view.md)).
- **Resume** a stopped run from its recorded calls: `agentic-ml resume`.
- **A defense against instructions planted in column descriptions** (v2.strip), measured on two
  sets of injection cases ([docs/results.md](docs/results.md#instructions-planted-in-a-description)).
- **A regression gate:** which checks a change needs, by the files it touches
  ([docs/evals.md](docs/evals.md)).

## Reproduce the results

The recorded runs are in `data/`. One command rebuilds every table and replays seed 0 of v1 and
v2 on all 20 benchmark datasets, from a fresh clone, with no model:

```sh
zsh scripts/release.sh     # takes several hours; exits 0 if everything matches
```

CI replays two datasets the same way on every version tag. Every other check, and what each
proves: [docs/reproducing.md](docs/reproducing.md).

This repository is a snapshot of the final code. The run records name commits from the private
development history; what a replay needs from them is in `docker/recorded-commits.json`.

## Limitations

- **The model is small:** lfm3:1.7b. A larger model may do better;
  [docs/other-models.md](docs/other-models.md) shows how to try one.
- **Classification only,** with a random stratified split: no regression, and no split by time.
- **A column description can still steer the auditor** when an instruction is written as a plain
  fact. v2.strip removes orders and requests, but not facts.
- **Whether a column is a leak depends on when you predict.** The agents can't know that from the
  data; check what they dropped or kept in the report.

More: [docs/known-issues.md](docs/known-issues.md).

## Datasets and licence

The code is under the MIT licence ([LICENSE](LICENSE)). The datasets aren't in this repository:
`agentic-ml split` downloads them from OpenML, and each keeps its own licence. Which datasets, how
they were chosen, and their licences and sources: [docs/datasets.md](docs/datasets.md).

## Layout

| Path | What it holds |
| --- | --- |
| `src/agentic_ml/` | The package: the ML core and tools, the agents, the auditor (`team/`), the harness, the sandbox, the baselines, the evaluation, the CLI and the API. |
| `docs/` | The results, the datasets, and the guides. |
| `data/`, `registry/` | Every recorded run, and every file the published numbers come from. |
| `scripts/` | The rebuild, the run comparison and the batch scripts. |
| `docker/`, `compose.yaml` | The sandbox image and the API's container. |
| `tests/` | Unit tests, the loop-contract test, and the Docker tests (`-m docker`). |
