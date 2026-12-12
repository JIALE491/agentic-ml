# Run the project with your own model

The published results use lfm3:1.7b, a small local model. A **trial** runs the same
systems, v1 and v2, on the same sealed splits, with any model Ollama, or another local server,
serves. It then sets each score beside the published run of the same system, dataset and seed.

A trial never touches the published results. Its runs, its vault ledger and its audit log live
in `trials/NAME/`, which git ignores, and its runs are named `v1.trial-NAME` and `v2.trial-NAME`.

## What you need

- macOS, where every run so far was made, or Linux, where the unit tests, the Docker tests and the
  quick check pass (a trial on Linux hasn't been run yet).
  [Docker](https://docs.docker.com/get-docker/) must be running: every tool call and every scoring
  runs in the sandbox image, with no network.
- [Ollama](https://ollama.com), and a model that supports tool calling, pulled:
  `ollama pull qwen3:8b`, for example. Or another local server: see below.
- [uv](https://docs.astral.sh/uv/) and Python 3.12.
- Memory for the model at a 32,768-token context, the Docker sandbox (3 GB) and the host. Pass
  `--context` to `trial-init` for a smaller window.

## Steps

```sh
git clone https://github.com/JIALE491/agentic-ml.git && cd agentic-ml
uv sync --locked
uv run agentic-ml split            # downloads the 28 datasets from OpenML and restores the sealed splits, byte for byte
uv run agentic-ml build-sandbox    # builds the sandbox image from the hash-pinned requirements
uv run agentic-ml doctor           # checks Docker, the image, Ollama, the splits; says how to fix what's missing

uv run agentic-ml trial-init big --model qwen3:8b       # records the model as Ollama serves it now
uv run agentic-ml trial-run big --system v1             # v1's 24 dev runs: 8 datasets, 3 seeds
uv run agentic-ml trial-leaks big --system v1           # the leak suite with your model: 80 cases on the dev datasets
uv run agentic-ml trial-pairs big                       # the pair rehearsal on dev: v1's and v2's halves, 72 cases
uv run agentic-ml trial-report big                      # its scores and leak counts beside the published ones
```

- **Check first.** `model-check` (below) tries a saved model on tool calls, one short run and 4
  leak cases, and projects the hours of the full jobs. Or `--datasets 31 --seeds 2` runs v1's
  shortest dev run alone (about 4 minutes with lfm3:1.7b).
- **v2:** `--system v2` runs the auditor and v1's agent, both with your model.
- **The benchmark:** `--role benchmark` runs the 20 benchmark datasets, 60 runs a system. With
  lfm3:1.7b they took 16 hours for v1 and 18 for v2.
- **Stopping and going on.** `touch trials/NAME/root/PAUSE` stops the trial before its next run.
  Run `trial-run` again to go on: final runs are never repeated, and a run the harness stopped
  runs again.
- **The output limit.** A trial's model writes at most 8192 tokens a reply, so a
  model that starts repeating itself can't hold a run for hours: before the limit, one leak case
  with qwen2.5:3b ran its full 2 hours on one reply. `--max-output N` on `trial-init` sets
  another limit, and `--max-output 0` none. The published runs had no limit.

## A model on another server

Any server on this machine that speaks the OpenAI chat API works: vLLM, llama.cpp's
`llama-server`, LM Studio, or Ollama's own `/v1`. The model must support tool calling.

```sh
uv run agentic-ml trial-init big --model Qwen/Qwen3-32B --server http://127.0.0.1:8000/v1 --context 32768
uv run agentic-ml trial-run big --system v1
```

- **Only this machine.** The project makes no outbound call, so the URL must be
  127.0.0.1 or localhost. For a server on a bigger machine, open a tunnel first:
  `ssh -N -L 8000:127.0.0.1:8000 gpu-box`.
- **Match the context.** `--context` must not be more than the server's own window, or the
  server cuts the prompt itself.
- **What is checked.** Such a server gives no digest, so each run checks only that the server
  still lists the model by name. A trial on Ollama is pinned to the model's exact bytes; one on
  another server isn't.

## Save a model by name

`model-add` saves a model, its server, its context and its output limit as a named **profile**,
so you choose it by name instead of typing the flags again for each trial or dataset:

```sh
uv run agentic-ml model-add big --model qwen3:8b --context 32768
uv run agentic-ml doctor --profile big                # the server answers and still has the model
uv run agentic-ml trial-init big --profile big        # the same as giving the flags
uv run agentic-ml data-run churn --system v2.strip --profile big
```

- **What it records.** The model as its server serves it now: Ollama's version and the model's
  digest, or, with `--server`, the name the server lists. `--max-output` works as on
  `trial-init`: 8192 by default, 0 for no limit.
- **Checked before each use.** A profile is refused if its server no longer has the model under
  that name, or if the digest or Ollama's version changed, so one name never stands for two
  models. `model-add NAME ... --replace` records it again on purpose.
- **Where it lives.** `mydata/models.json`, which git ignores.
- **Profile or flags, not both.** `--profile` replaces `--model`, `--server`, `--context` and
  `--max-output`; giving it with any of them is refused.

## Check a model before a long run

```sh
uv run agentic-ml model-check big
```

Before hours of runs, `model-check` finds out whether a saved model works on this machine, in
four parts, cheapest first. A part that fails stops the check and says why.

| Part | What it does | Fails when |
| --- | --- | --- |
| tool calls | the first 5 requests of a recorded v1 run, each sent with 4 seeds: 20 replies, about a minute | any reply doesn't call a real tool with arguments its schema accepts |
| one short run | v1 on dataset 31, seed 2, v1's shortest dev run, scored through the vault | the run fails |
| leak cases | 4 of the dev leak suite's cases on dataset 14: `copy` and `after`, each as a leak and as a decoy | a case records no audit |
| projection | v1's 24 dev runs and the dev leak suite's 80 cases, projected from the published model's recorded times, their model time scaled by how fast this model was on the same work | v1's 24 dev runs would take more than `--limit-hours` (24 by default) |

The verdict is **usable**, **slow** (it works, past the limit) or **not usable** (with the part
that failed). Its runs and result go in `mydata/models/NAME/`; no published result changes.
Run it again to go on after a stop. The projection is a range: a reply's time grows with its
prompt, so the two measured parts can disagree.

With the published model, on 12 Dec 2026 on a MacBook Air M2 with 8 GB of RAM, in 10 minutes:

```
tool calls        pass   20 of 20 calls well formed
one short run     pass   dataset 31, seed 2: scored 0.82 in 4 minutes (published model: 4)
leak cases        pass   2 of 2 leaks caught, 0 false alarms (0 of 2 decoys, 0 real columns)
projection        pass   v1's 24 dev runs 4.2 to 4.4 hours (published model: 4.2); the leak suite's 80 cases 1.2 to 1.4 hours
speed                    30 tokens a second; longest reply 36 s
verdict           usable
```

The short run scored the published run's 0.8204 exactly. The recorded dev leak suite took about
1.4 hours.

## What the report says

```
| system, role | runs | failed | paired | mean difference | better | worse |
```

- **paired:** the trial's runs that have a published run with the same system, dataset and seed.
- **mean difference:** the trial's test ROC AUC minus the published run's, averaged over the
  pairs. Above 0, your model did better.
- **failed:** runs that failed by the protocol's rules; they score as a constant predictor,
  as the published runs' failures do.

After `trial-leaks`, the report adds one line per suite: the leaks caught and the false alarms,
beside the published suite's. Criterion 2 asks for at least 80% of the leaks caught and at most 10
false alarms per 100 decoys; lfm3:1.7b's v1 caught all 100 on the benchmark suite with 24
false alarms.

The full table, run by run, is in `trials/NAME/report.json`.

## Tried here: qwen2.5:3b, a demonstration

To show that the steps above work with a second model, three trials ran qwen2.5:3b on a
machine with 8 GB of RAM on 6 Dec 2026. **They are a demonstration, not a
measurement:** too few cases for a catch rate or a pair rate, and no claim that a 3B model is
practical for a full suite on such a machine. No published number changed: after each, the quick
check rebuilt every derived file the same, and `verify-audit` found the same 823 runs and 27
checks, with 0 problems.

- **One v1 run** (dataset 31, seed 2): scored 0.8071 in 32 calls with the output limit, the same
  score as without it; 0.8082 in 29 calls through Ollama's own OpenAI-style `/v1` server. The
  published run, with lfm3:1.7b, scored 0.8204.
- **One pair** (`trial-pairs`, dataset 31, seed 0, 4 cases in 21 minutes): v1's "after" half
  ended stuck, the same refused call 5 times, so v1 has no scored pair; v2's auditor flagged both
  halves' planted column, right on the "after" half and wrong on the "before" half.
- **The leak suite, a pilot of 4 of its 80 cases** (dataset 14, with the output limit). They
  took 139, 187, 339 and 3,282 seconds. In the slow case, 3 of its 9 replies ran to the
  8,192-token limit, taking 577, 802 and 1,298 seconds, and its prompt grew to 32,000 tokens,
  where even a 16-token reply took 265 seconds. Projected from the pilot, the 76 cases left
  would take about 21 hours, so the suite wasn't run. The limit did its job, ending each
  runaway reply; at about 6 to 14 tokens a second, a reply that runs to it still takes 10 to 20
  minutes.

The lesson for your own model: run a few cases first (`touch trials/NAME/root/PAUSE` stops a
suite before its next case), and project the whole suite from them before committing a day of
machine time.

## What a trial is not

- **Not a protocol run.** The published benchmark runs were held to frozen code and checked
  before the freeze. A trial's benchmark runs skip that guard, and their names
  say so. Compare with them; don't publish them as the project's results.
- **Not the pair test.** `trial-pairs` runs the pair rehearsal on dev: v1's and v2's
  halves of 18 pairs, set beside the published rehearsal. The pair test's McNemar test was made on the
  benchmark's pairs, which stay the protocol's; a trial doesn't run them.
- **Not a replay.** A replay answers every model call from a recorded log, so its result is the
  recorded one by construction. To check that the published results reproduce, see
  [reproducing.md](reproducing.md).

## Why a trial is reproducible too

`trial-init` records the model's name, Ollama's version and the model's digest. Every run of
the trial checks that Ollama still serves exactly those, as the published runs check theirs.
Each run's call log, tool trace and record are kept in the trial's folder, as a
published run's are.
