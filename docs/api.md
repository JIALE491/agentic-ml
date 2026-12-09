# The API

One local FastAPI service, on 127.0.0.1 only. It serves
the records that already exist, starts a run the way the CLI does, and predicts with a finished
run's model inside the sandbox. It adds no new kind of result.

```sh
uv run agentic-ml serve            # http://127.0.0.1:8000, or --port N
uv run agentic-ml serve --approval # a run starts only from an approved request
```

| Endpoint | What it does |
| --- | --- |
| `GET /health` | `{"status": "ok"}`, whether a run this service started is in progress, and that run's error after its 202, if it had one |
| `GET /results` | the results table: the whole of `registry/results-benchmark.json` |
| `GET /runs` | the run records in `data/runs`; `?system=` and `?role=` narrow them |
| `GET /runs/{run_id}` | one run record |
| `GET /runs/{run_id}/report` | one run's report, built by code from its record and its trace's `finish` result |
| `GET /runs/{run_id}/events` | the run's progress as Server-Sent Events, read from its files, until its status is final |
| `DELETE /runs/{run_id}` | cancels a run during training; it is recorded as the harness's stop, not a result |
| `POST /requests` | asks for a run, `{"system", "dataset", "seed"}`, to wait for the owner's approval |
| `GET /requests`, `GET /requests/{id}` | the requests and their state: `pending`, `approved`, `rejected` or `started` |
| `POST /requests/{id}/run` | starts an approved request's run, once, as `POST /runs` does |
| `POST /runs` | starts one run, `{"system", "dataset", "seed"}`, through the CLI's path; the seed must be one of the benchmark's (0, 1, 2) |
| `POST /predict` | `{"run_id", "rows"}`: predictions from a finished run's model, in the sandbox |

## What every request meets first

- **Only this machine's names.** A request whose Host header isn't `127.0.0.1` or `localhost`
  answers **400**, so a web page can't reach the service by rebinding its own name to 127.0.0.1.
  A cross-site form can't start a run either: a body that isn't JSON answers **422**.
- **A size limit on every body:** 32 MiB for `POST /predict` and 4 KiB for anything else. Above
  it the answer is **413**, and a Content-Length that isn't a number is **400**. Both are checked
  before the body is parsed.
- **A body of the right shape:** `POST /runs` takes `system`, a name of lowercase letters,
  digits, dots and dashes; `dataset`, a JSON number above 0; and `seed`, a JSON number of 0 or
  more. `POST /predict` takes `run_id`, a folder's name, and `rows`. A field it doesn't know, a
  number sent as a string, or a value of the wrong shape answers **422** before any check runs.
  Which systems and seeds may run is the CLI's check, below.
- **One error shape:** every error answers `{"detail": "..."}`. An unexpected error's own text,
  such as a path or a container's output, goes to the service's log, not the answer. A record or
  registry file that can't be read answers **500**.

## What each endpoint may and may not do

- **The read endpoints** read files and nothing else. A run id must be a folder in `data/runs`.
  Anything else, a path included, is a 404.
- **The report** has no model's words in it. Every number comes from the record, or from the
  trace's accepted `finish` result. A run with no `finish` result has a report without one.
- **`POST /runs`** runs exactly what `agentic-ml run` runs:
  - the same checks before a run: the memory test's decision, and Ollama and the model as v1's
    record names them;
  - the same guard, the same `Harness.run`, and the run lock.

  Its answers:
  - **202** once its run holds the lock. The run goes on in the service's own thread, and its
    record appears under `GET /runs/{run_id}`. An error after the 202 is logged and shown on
    `/health` as `last_error`; the run's record says what happened to it.
  - **404** for a dataset that isn't in the draw.
  - **409** for a refusal by the checks before a run (a system or seed off the schedule, no memory
    decision, Ollama or the model not as v1's record names them), and while anything else holds
    the lock: a batch, a CLI run, another API run or a prediction.
  - **409** for a run that already has a final result, since runs are never repeated,
    and for a run the freeze's guard refuses, such as a benchmark run on code whose digests are
    not the frozen ones. Both are refused before the run starts.
  - **500** if the harness can't start at all, for example with Docker not answering.
- **`POST /predict`** reuses the scoring container:
  - the same image, the same limits, no network and a read-only root;
  - the same job, `python -m agentic_ml.sandbox.jobs.predict`.

  The caller's rows take the test features' place. The model file is mounted read-only, and the
  predictions are read back from the container's output. The API process:
  - never loads a model file;
  - never calls the vault;
  - never mounts anything from the vault or a test split.

  A v2 run's model was trained without the columns its auditor dropped. So those columns are
  dropped from the rows, wherever they appear, the same way scoring drops them, by `TEST_DROPS`.

  **It takes the run lock**, as a run does, so a prediction never runs beside a batch's or a
  run's containers. Its answers:
  - **200** with the predictions;
  - **404** for a run that doesn't exist, or has no `train/model.joblib` on this Mac (model files
    aren't tracked in git);
  - **409** while anything holds the run lock, or another container is running;
  - **413** above the limits below, and **422** for no rows;
  - **500** if the container fails; its output goes to the service's log;
  - **503** if the sandbox image is missing or holds other code than `src/`.

  Its limits, so one request can't exhaust the machine's memory:
  - **At most 10,000 rows**, and **at most 32 MiB** of request body. Above either, it answers
    **413**. The size is checked before the body is parsed, by the declared length and by the
    bytes actually sent.
  - **One prediction at a time.** While one runs, another answers **409** before its body is
    read. The read endpoints are not held.
  - At the caps, 10,000 rows of the widest dataset's 77 columns are about 30 MB of JSON, and
    parsing them adds about 80 MB to the API process. Scoring already predicts test splits of up
    to 12,211 rows in its 3 GB container.
- **`GET /runs/{run_id}/events`** reads only the files the run already writes: each new step in
  its record, and each new line of the agent's and the auditor's `calls.jsonl` and `trace.jsonl`.
  It opens a file only while it reads it, every 2 seconds, from where it last stopped; a line
  still being written waits for the next read. An event holds numbers and names: a step's text,
  a model call's seconds, tokens and the tools it asked for, a tool call's name, seconds and
  whether it was refused. Never the model's words or a tool's result. The stream ends with an
  `end` event, `{"status", "score", "failure"}`, once the status is final, or when the client
  goes. A run that is already over gives all its events at once. **404** for an unknown run.
- **`DELETE /runs/{run_id}`** writes a `CANCEL` file in the run's folder. The run's watcher
  checks for it at each poll, up to 60 seconds, and stops the container as it stops a hung one.
  The record is `harness_failed`, with the error "cancelled through the API during training":
  not a result, and the run can start again. Its answers:
  - **202** while the run trains (`started`);
  - **409** once training is over (`estimate_locked`: the vault is scoring it), or for a run
    whose status is final;
  - **404** for an unknown run.
- **Approval mode** (`serve --approval`). `POST /runs` answers **403**; a run goes
  through a request instead:
  1. `POST /requests` with the same body as `POST /runs`, checked the same way: **201** with the
     request, `pending`; **422** for a malformed body; **404** for a dataset not in the draw.
  2. The owner decides at this machine's terminal: `agentic-ml requests` lists what waits;
     `agentic-ml approve ID` or `agentic-ml reject ID --reason "..."` decides, once.
  3. `POST /requests/{id}/run` starts the approved request's run through `POST /runs`'s own
     path, with its answers, and the request's id added. The request is taken before the run
     starts, so it starts once: **409** for a request that is pending, rejected or started. If
     the run doesn't start (the lock held, a check refusing it), the request stays approved.

  The requests are kept in `data/platform/platform.sqlite`. Without the mode, the endpoints are
  there, but `POST /runs` starts runs as before.
- **`GET /runs`** reads each record file once. Later requests reuse it, and read a record again
  only when its file changes. A record that is gone drops out.

## Not in scope

Deploying, monitoring, retraining, a web UI, a chat interface, user accounts and hosting stay
out. The service listens only on 127.0.0.1 and has no authentication,
so it is for this machine alone.
