# How a result is reproduced

Seven ways to run or rebuild what is on record, each answering one question. They share one
replay: a run's recorded model calls answered in order, with every tool call compared.

| Question | Command | Time | Records |
| --- | --- | --- | --- |
| Do the derived files follow from the tracked run files alone? | `scripts/derived-check.sh`, the quick check, before every commit | minutes | nothing: it prints |
| Does one agent run do the same again, under another load? | `agentic-ml replay` | one run | `registry/replays.json` |
| Does a fresh clone rebuild a system's runs, on a fresh image? | `scripts/clone-test.sh`, then `agentic-ml freeze-check clone` | about 2 hours | `data/rebuilds/<system>-*` |
| Does this checkout's image replay a system's runs? | `agentic-ml rebuild --system S`, with `--role benchmark` for the benchmark's | about 2 hours | `data/rebuilds/<system>-*` |
| Does new v1 code send the old requests exactly? | `agentic-ml rebuild --system S --on-current-code` | about 2 hours | `data/rebuilds/on-<version>-<system>-*`, which `take-runs` reads. The LangGraph port's: `on-v1.v14-v1.v11-*` and `on-v1.v14-v2-*`, 1.8 hours each |
| Does a fresh clone rebuild the results, and replay seed 0 of v1 and v2 on the benchmark? | `scripts/release.sh`, the full rebuild | about 9 hours (3 Dec 2026) | `data/rebuilds/release-<time>/` |
| Does a fresh machine replay wilt and kc1 exactly? | CI's replay job in `.github/workflows/ci.yml`, on a version tag (`v*`) or by hand. It runs `scripts/release.sh` with four run ids. | about 20 minutes on a runner, estimated; the same steps took 9 on the Mac | the job's artifact, `ci-replay`; the Mac's own run is `data/rebuilds/ci-local-*` |

The gate's freeze check also replays the first of its 9 runs to finish, and v2's
replay answers its two call logs, the auditor's then the agent's, in order.

**Which to run:**
- **Before a commit:** the quick check.
- **After a change to v1's code that should change nothing:** `--on-current-code`. If every run
  is exact, the new version may take the old runs.
- **After a change to the harness or the rebuild:** `--on-current-code`, CI's 4 replays and the
  full rebuild.
- **For a new version of a system:** the clone test.

[Which checks a change must pass](evals.md) lists them by the paths a change touches.

**Runs recorded before this snapshot.** Every run record names the commit it ran on, from the
project's private development history, which this repository doesn't carry. A replay needs only
the lockfile and the sandbox's requirements at that commit, and `docker/recorded-commits.json`
holds their SHA-256 for every commit a run record names.

**What `open_apps_mb` is.** A run record's `open_apps_mb`, with the summaries' matching CPU
figures, is the memory and CPU that Chrome and VS Code used during the run, recorded as part of
the host's load on the 8 GB development machine. Newer runs leave it empty.

## Every command

The commands that built the records, from setup to v1's dev results. Most take hours, need
Ollama with the model, and write new runs, so they are for building again, not for checking. To
check the results, use `scripts/release.sh`.

```sh
uv sync --locked
uv run agentic-ml draw            # re-runs the pre-registered draw; refuses a different result
uv run agentic-ml split           # downloads from OpenML and seals the splits, or verifies them
uv run agentic-ml build-sandbox   # builds the image from the hash-pinned requirements
uv run pytest -m docker           # checks the sandbox's locks against the image
caffeinate -i uv run agentic-ml dev-baselines   # all four baselines, resumable; caffeinate keeps a Mac awake
uv run agentic-ml summary
uv run agentic-ml verify-audit    # every test-set access belongs to one submission, over every folder of runs
uv run agentic-ml ceiling         # LightGBM CV on training splits only
uv run agentic-ml margin --save   # criterion 3's margin from registry/dev-baselines.json
uv run agentic-ml memory-probe    # each learner's largest configuration under 3 GB
uv run agentic-ml agent-check --model <ollama tag> --dataset 31   # an agent on a dev training split, unscored
uv run agentic-ml model-checks    # an agent check for every candidate, scored on dev test splits, with a time limit
uv run agentic-ml pick-model      # the committed rule's pick, into registry/model-pick.json
uv run agentic-ml ollama-probe    # the same request to Ollama twice: the same reply?
uv run agentic-ml memory-mode     # unloading against paging the model, one dev run each, on qwen3.5:4b
uv run agentic-ml replay          # the first finished v1 run again, from its cache
uv run agentic-ml phase2-case     # v1 on a planted copy of credit-g until it commits, and whether cases are too slow
touch data/PAUSE                  # batches stop before their next run; remove it to go on
scripts/workbatch.sh [step]       # the whole batch, from a Terminal window: memory test to margin
uv run agentic-ml work-check --label idle   # the no-LLM baseline on a fixed trial budget
uv run agentic-ml work-compare <check> <check>   # the same results, under different load?
uv run agentic-ml flaml-repeats   # how much FLAML's results move with load
uv run agentic-ml leak-suite      # the dev leak suite, on v1 and the no-LLM rule
uv run agentic-ml v1-dev          # v1's dev results next to FLAML's and the no-LLM baseline's, and its work
```

## The tooling around the runs

None of these makes a benchmark run, and the ones that run a model keep their runs apart from
every published count.

```sh
uv run agentic-ml which-evals PATH...    # the checks a change to these paths needs (docs/evals.md)
uv run agentic-ml trace RUN              # one run's trace from its files, as OTLP/JSON, into data/traces
zsh scripts/injection-cases.sh FOLDER [TEXTS]   # the auditor's 144 prompt-injection cases on v2 as frozen, about 1.6 hours;
                                                 # TEXTS 1, the first set (the default), or 2, the second
uv run agentic-ml guard-suite SUITE --folder F   # v2.guard on the injection cases, the dev leak suite or the pairs
uv run agentic-ml strip-check                     # v2.strip's rule on every real and recorded description: what it would remove
uv run agentic-ml strip-suite injection --folder F --texts N   # v2.strip on injection set N, 1 or 2
uv run agentic-ml strip-suite replays            # v2's 24 dev runs replayed with v2.strip's rule applied
uv run agentic-ml resume SYSTEM DATASET SEED     # a stopped run's next attempt, its model answering from the stopped one's log first
uv run agentic-ml resume-check --folder F        # the live check of resuming: v1 on dataset 31, seed 2, killed after 4 calls, then resumed; about 6 minutes
uv run agentic-ml serve --approval       # the API, starting a run only from a request the owner approved
uv run agentic-ml requests [--all]       # the requests that wait for approval
uv run agentic-ml approve ID             # or: agentic-ml reject ID --reason "..."
uv run agentic-ml doctor                 # is this machine ready? each missing piece with its fix; --profile NAME checks a profile's model
uv run agentic-ml model-add NAME --model TAG     # a model saved by name in mydata/models.json, as its server serves it now;
                                                 # --context, --max-output, --server, --replace
uv run agentic-ml model-check NAME               # a saved model on tool calls, one short run and 4 leak cases, with the hours
                                                 # of the full jobs projected: usable, slow or not usable; --limit-hours
uv run agentic-ml trial-init NAME --model TAG    # a trial with another model, kept apart from the published runs;
                                                 # --context, --max-output N (8192 by default, 0 for none) and --server URL, or --profile NAME
uv run agentic-ml trial-run NAME --system v1     # its runs; --role benchmark, --datasets, --seeds
uv run agentic-ml trial-leaks NAME --system v1   # the leak suite with the trial's model; --suite benchmark
uv run agentic-ml trial-pairs NAME               # the pair rehearsal on dev with the trial's model; --datasets, --seeds
uv run agentic-ml trial-report NAME              # its scores, leak counts and pair rates beside the published ones; the guide is docs/other-models.md
uv run agentic-ml data-add FILE --target COLUMN  # your own CSV or Parquet, checked and sealed in mydata/NAME;
                                                 # --name, --descriptions JSON, --budget configurations=N,model_calls=N,memory=Ng,cpus=N,hours=N,context=N,
                                                 # --known-later COLUMN... (columns known only after the outcome, removed before the split)
uv run agentic-ml data-run NAME --system v2.strip  # a system on it, and FLAML beside it; --seeds, --model, --server, --max-output, or --profile NAME
uv run agentic-ml data-report NAME               # each run's test ROC AUC beside FLAML's; the guide is docs/your-data.md
docker compose up --build -d                     # the API in a container, on 127.0.0.1:8000 (docs/docker.md)
docker compose run --rm api doctor               # the readiness check, from inside the container
docker compose down
```

The API's stream and cancel, `GET /runs/{id}/events` and `DELETE /runs/{id}`, are in
[api.md](api.md).
