"""The local API (docs/api.md): one FastAPI
service on 127.0.0.1 that serves the records, starts a run the CLI's way, and predicts with a
finished run's model inside the sandbox.

It adds no new kind of result. The read endpoints read files. `POST /runs` runs exactly what
`agentic-ml run` runs, under the same run lock. `POST /predict` runs the scoring container's job
on the caller's rows, under the same run lock: this process never loads a model file and never
touches the vault or a test split.

It answers only requests addressed to this machine by name (127.0.0.1 or localhost), so a web
page can't reach it by rebinding its own name to 127.0.0.1. Every error answers one JSON shape,
`{"detail": ...}`, and the details of an unexpected one go to the service's log, not the answer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.requests import Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agentic_ml.core.clock import utc_now
from agentic_ml.core.run_record import RunRecord
from agentic_ml.harness import freeze, runner, steps
from agentic_ml.harness.runner import Harness, HarnessBusy, RunSpec
from agentic_ml.paths import RESULTS, data_root
from agentic_ml.platform import approvals
from agentic_ml.platform.events import RunEvents
from agentic_ml.sandbox import docker
from agentic_ml.team import run_stage  # noqa: F401  registers v2's test drops

HOST = "127.0.0.1"
NAMES = ["127.0.0.1", "localhost"]  # the Host headers it answers (DNS rebinding)
LOG = logging.getLogger("agentic_ml.api")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,200}")  # whole id only: fullmatch
# POST /predict's limits (docs/api.md). Scoring already predicts test splits of up to 12,211 rows
# in its 3 GB container. At the caps, 10,000 rows of the widest dataset's 77 columns are about
# 30 MB of JSON, and parsing them adds about 80 MB to this process. One prediction at a time, so
# that is also this process's peak: requests while one runs are refused before their body is read.
MAX_PREDICT_ROWS = 10_000
MAX_PREDICT_BYTES = 32 * 1024 * 1024
MAX_BODY_BYTES = 4 * 1024  # any other request's body: POST /runs's is under 100 bytes
EVENTS_POLL_SECONDS = 2.0  # how often a run's event stream reads its files


SYSTEM = r"^[a-z0-9][a-z0-9.-]{0,63}$"  # a system's name, by its shape: `v1.v13.no-feedback`


class RunRequest(BaseModel):
    """`POST /runs`'s body, checked before anything runs (422): JSON numbers only, no field it
    doesn't know. Which systems and seeds may run is the CLI's check, as for `agentic-ml run`."""

    model_config = ConfigDict(extra="forbid")
    system: str = Field(pattern=SYSTEM)
    dataset: int = Field(gt=0, strict=True)
    seed: int = Field(0, ge=0, strict=True)


class PredictRequest(BaseModel):
    """`POST /predict`'s body (422 if malformed). The row cap answers 413, in `predict`."""

    model_config = ConfigDict(extra="forbid")
    run_id: str = Field(pattern=f"^{RUN_ID.pattern}$")
    rows: list[dict[str, Any]]


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def _run_dir(root: Path, run_id: str) -> Path:
    """A run's folder in data/runs, or a 404: a run id is a folder's name, never a path."""
    folder = root / "runs" / run_id
    if not RUN_ID.fullmatch(run_id) or not (folder / "record.json").is_file():
        raise HTTPException(404, f"no run {run_id!r}")
    return folder


def report(folder: Path) -> dict[str, Any]:
    """One run's report, by code alone: its record's numbers, and the trace's accepted finish
    result. No model's words."""
    record = RunRecord.load(folder / "record.json")
    finish = None
    trace = folder / "train" / "trace.jsonl"
    if trace.is_file():
        for line in trace.read_text().splitlines():
            entry = json.loads(line)
            if entry.get("tool") == "finish" and "error" not in entry.get("result", {}):
                finish = entry["result"]
    found: dict[str, Any] = {
        "run_id": record.run_id, "system": record.system, "dataset": record.dataset_id,
        "role": record.role, "seed": record.seed, "status": record.status,
        "estimate": record.estimate, "score": record.score, "failure": record.failure,
        "gap": (None if record.estimate is None or record.score is None
                else round(record.estimate - record.score, 6)),
        "work": record.work, "train_seconds": record.train_seconds,
        "model_calls": record.model_calls, "tool_calls": record.tool_calls,
        "refused_calls": record.refused_calls, "agent_ended": record.agent_ended,
        "flagged_kept": record.flagged_kept, "finish": finish,
    }  # fmt: skip
    auditor = getattr(record, "auditor", None)
    if auditor:
        found["auditor"] = {k: auditor.get(k) for k in ("ended", "flagged", "dropped",
                                                         "model_calls")}  # fmt: skip
    return found


class RecordIndex:
    """`GET /runs`'s list, read once: a record file is read again only when its file changes,
    by its size, modification time or inode (a record is saved by replacing it), and a record
    whose folder is gone drops out. Each request stats the record files and reads none that is
    unchanged."""

    def __init__(self, runs: Path) -> None:
        self.runs = runs
        self.lock = threading.Lock()
        self.cache: dict[Path, tuple[tuple[int, int, int], dict[str, Any]]] = {}
        self.reads = 0  # record files read since the start, for the tests

    def records(self) -> list[dict[str, Any]]:
        with self.lock:
            found: dict[Path, tuple[tuple[int, int, int], dict[str, Any]]] = {}
            for path in sorted(self.runs.glob("*/record.json")):
                try:
                    stat = path.stat()
                except FileNotFoundError:  # removed between the listing and now: not a run
                    continue
                stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
                cached = self.cache.get(path)
                if cached is None or cached[0] != stamp:
                    cached = (stamp, _json(path))
                    self.reads += 1
                found[path] = cached
            self.cache = found
            return [record for _, record in found.values()]


class BodyGate:
    """Every request body's size limit, applied before the body is parsed: MAX_PREDICT_BYTES for
    `POST /predict` and MAX_BODY_BYTES for anything else, by the declared length or by the bytes
    actually sent (413 above it, 400 for a length that isn't a number). `POST /predict` also runs
    one at a time: 409 while another prediction runs, before its body is read."""

    def __init__(self, app: ASGIApp, busy: threading.Lock,
                 max_bytes: int = MAX_PREDICT_BYTES) -> None:  # fmt: skip
        self.app, self.busy, self.max_bytes = app, busy, max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS"):
            await self.app(scope, receive, send)
            return
        predict = scope["path"] == "/predict"
        limit = self.max_bytes if predict else MAX_BODY_BYTES
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and not declared.isdigit():
            await _refuse(send, 400, "the Content-Length header isn't a number")
            return
        if declared is not None and int(declared) > limit:
            await _refuse(send, 413, f"a request to {scope['path']} may be {limit} bytes at most")
            return
        if predict and not self.busy.acquire(blocking=False):
            await _refuse(send, 409, "a prediction is running; predict after it")
            return
        try:
            body, more = bytearray(), True
            while more:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                body += message.get("body", b"")
                more = message.get("more_body", False)
                if len(body) > limit:
                    await _refuse(
                        send, 413, f"a request to {scope['path']} may be {limit} bytes at most"
                    )
                    return
            sent = False

            async def replay() -> Message:
                nonlocal sent
                if sent:
                    return {"type": "http.disconnect"}
                sent = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            await self.app(scope, replay, send)
        finally:
            if predict:
                self.busy.release()


async def _refuse(send: Send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode())]})  # fmt: skip
    await send({"type": "http.response.body", "body": body})


def predict(folder: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The run's model on the caller's rows, in a fresh sandbox container, as scoring runs it:
    the same job, image and limits, no network and a read-only root. The model file is mounted
    read-only and never loaded here. A v2 run's columns its auditor dropped are dropped from the
    rows the way scoring drops them."""
    record = RunRecord.load(folder / "record.json")
    model = folder / "train" / "model.joblib"
    if not model.is_file():
        raise HTTPException(404, f"{record.run_id} has no model file on this machine")
    if not rows:
        raise HTTPException(422, "no rows")
    if len(rows) > MAX_PREDICT_ROWS:
        raise HTTPException(413, f"{len(rows)} rows; a request may have {MAX_PREDICT_ROWS} at most")
    drop = list(runner.TEST_DROPS[record.system](record)) if record.system in runner.TEST_DROPS \
        else []  # fmt: skip
    frame = pd.DataFrame(rows)
    frame = frame.drop(columns=[c for c in drop if c in frame.columns])  # in any row
    with tempfile.TemporaryDirectory(prefix="predict-") as work:
        features, out = Path(work) / "features.parquet", Path(work) / "out"
        out.mkdir()
        frame.to_parquet(features)
        try:
            result = docker.run(
                ["python", "-m", "agentic_ml.sandbox.jobs.predict"],
                mounts=[docker.Mount(model, "/model/model.joblib"),
                        docker.Mount(features, "/data/test_features.parquet"),
                        docker.Mount(out, "/out", writable=True)],
                timeout_seconds=runner.SCORING_TIMEOUT_SECONDS,
            )  # fmt: skip
        except docker.ContainerBusy:  # one container at a time on the laptop
            raise HTTPException(409, "a container is running; predict after it") from None
        output = out / "predictions.parquet"
        if not result.ok or not output.is_file():
            LOG.error("the prediction container for %s failed: exit %s; %s", record.run_id,
                      result.returncode, result.stderr[-2000:])  # fmt: skip
            raise HTTPException(500, f"the prediction container for {record.run_id} failed; "
                                "the service's log has its output")  # fmt: skip
        predictions = pd.read_parquet(output)
    return [{str(k): v for k, v in row.items()} for row in predictions.to_dict(orient="records")]


class Runs:
    """`POST /runs`: one run at a time, in a thread of the service's own, through the CLI's
    path. The answer waits only until the run holds the lock, or can't."""

    def __init__(self, root: Path, prepare: Callable[[RunSpec], None]) -> None:
        self.root, self.prepare = root, prepare
        self.thread: threading.Thread | None = None
        self.last_error: str | None = None  # the last run's error after its 202, for /health

    def start(self, request: RunRequest) -> tuple[int, dict[str, Any]]:
        spec = RunSpec(request.system, request.dataset, request.seed)
        role = steps.roles().get(request.dataset)
        if role is None:
            return 404, {"detail": f"no dataset {request.dataset} in the draw"}
        try:
            self.prepare(spec)  # the CLI's checks before a run
        except Exception as error:  # a refusal before the run: not this service's to fix
            return 409, {"detail": str(error)}
        ready = threading.Event()
        said: dict[str, Any] = {}

        def work() -> None:
            answered = False  # True once the 202 is out: after that, only /health can tell
            try:
                harness = Harness(self.root)  # inside: if it fails, the answer still comes
                with harness.locked():
                    if harness.is_done(spec):
                        said.update(status=409, detail="this run already has a final result, "
                                    "and runs are never repeated")  # fmt: skip
                        ready.set()
                        return
                    try:  # Harness.run's own guard, here so a refusal answers 409, not 202
                        freeze.require(role, freeze.digests(), system=spec.name)
                    except Exception as refused:
                        said.update(status=409, detail=str(refused))
                        ready.set()
                        return
                    said.update(status=202, system=spec.name, dataset=spec.did, seed=spec.seed)
                    self.last_error = None
                    answered = True
                    ready.set()
                    harness.run(spec, role)
            except HarnessBusy as busy:
                said.update(status=409, detail=str(busy))
            except Exception as error:  # the harness's or Docker's; logged, never swallowed
                LOG.exception("the run %s failed", spec.name)
                if answered:  # /health says what happened
                    self.last_error = f"{spec.name} on {spec.did}, seed {spec.seed}: {error!r}"
                else:
                    said.update(status=500, detail="the run couldn't start; the service's "
                                "log has the error")  # fmt: skip
            finally:
                ready.set()

        thread = threading.Thread(target=work, name="api-run", daemon=True)
        thread.start()
        ready.wait()
        status = said.pop("status")
        if status == 202:  # only the run that holds the lock is the one in progress
            self.thread = thread
        return status, said


def create_app(root: Path | None = None,
               prepare: Callable[[RunSpec], None] | None = None,
               approval: bool = False,
               requests: approvals.Requests | None = None) -> FastAPI:  # fmt: skip
    """The service. `root` is the data folder; `prepare` the CLI's checks before a run. With
    `approval`, a run starts only from a request the owner approved at this machine's terminal;
    `requests` is where they are kept, the data folder's SQLite file if none."""
    from agentic_ml.cli.runs import prepare_run

    root = root or data_root()
    runs = Runs(root, prepare or prepare_run)
    app = FastAPI(title="agentic-ml", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.predicting = threading.Lock()  # held while a prediction runs
    app.add_middleware(BodyGate, busy=app.state.predicting)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=NAMES)  # outermost: checked first
    index = RecordIndex(root / "runs")
    app.state.index = index

    @app.exception_handler(OSError)
    @app.exception_handler(json.JSONDecodeError)
    @app.exception_handler(ValidationError)  # a record that isn't a run record
    async def unreadable(request: Request, error: Exception) -> JSONResponse:
        """A record or registry file that is missing, unreadable or not JSON."""
        LOG.error("%s %s: %r", request.method, request.url.path, error)
        return JSONResponse({"detail": "a file this answer needs can't be read; the service's "
                             "log names it"}, status_code=500)  # fmt: skip

    @app.get("/health")
    def health() -> dict[str, Any]:
        running = runs.thread is not None and runs.thread.is_alive()
        return {"status": "ok", "run_in_progress": running, "last_error": runs.last_error}

    @app.get("/results")
    def results() -> Any:
        return _json(RESULTS["benchmark"])

    @app.get("/runs")
    def all_runs(system: str | None = None, role: str | None = None) -> list[Any]:
        return [record for record in index.records()
                if (system is None or record.get("system") == system)
                and (role is None or record.get("role") == role)]  # fmt: skip

    @app.get("/runs/{run_id}")
    def one_run(run_id: str) -> Any:
        return _json(_run_dir(root, run_id) / "record.json")

    @app.get("/runs/{run_id}/report")
    def run_report(run_id: str) -> dict[str, Any]:
        return report(_run_dir(root, run_id))

    @app.get("/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request) -> StreamingResponse:
        """The run's progress as Server-Sent Events, read from its files, until its status is
        final or the client goes."""
        follow = RunEvents(_run_dir(root, run_id))

        async def stream() -> Any:
            while True:
                for event in await asyncio.to_thread(follow.poll):
                    yield event.sse()
                if follow.ended or await request.is_disconnected():
                    return
                await asyncio.sleep(EVENTS_POLL_SECONDS)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})  # fmt: skip

    @app.delete("/runs/{run_id}")
    def cancel_run(run_id: str) -> JSONResponse:
        """Cancel a run during training: its watcher stops it at its next poll, and it is
        recorded as the harness's stop, not a result."""
        folder = _run_dir(root, run_id)
        status = RunRecord.load(folder / "record.json").status
        if status == "estimate_locked":
            raise HTTPException(409, "training is over and the vault is scoring the run; a "
                                "cancel can't stop that")  # fmt: skip
        if status != "started":
            raise HTTPException(409, f"the run is over: {status}")
        (folder / runner.CANCEL_FILE).write_text(utc_now() + "\n")
        return JSONResponse({"run_id": run_id, "cancelling": True}, status_code=202)

    @app.post("/runs")
    def start_run(request: RunRequest) -> JSONResponse:
        if approval:
            raise HTTPException(403, "this service runs only approved requests: POST /requests, "
                                "then `agentic-ml approve ID` at this machine's terminal, then "
                                "POST /requests/ID/run")  # fmt: skip
        status, body = runs.start(request)
        return JSONResponse(body, status_code=status)

    asked = requests or approvals.SqliteRequests(root / approvals.STORE)

    @app.post("/requests")
    def ask(request: RunRequest) -> JSONResponse:
        """A run asked for, to wait for the owner's approval."""
        if request.dataset not in steps.roles():
            raise HTTPException(404, f"no dataset {request.dataset} in the draw")
        found = asked.add(request.system, request.dataset, request.seed)
        return JSONResponse(found.to_json(), status_code=201)

    @app.get("/requests")
    def all_requests() -> list[dict[str, Any]]:
        return [r.to_json() for r in asked.all()]

    @app.get("/requests/{request_id}")
    def one_request(request_id: int) -> dict[str, Any]:
        try:
            return asked.get(request_id).to_json()
        except approvals.NoRequest as none:
            raise HTTPException(404, str(none)) from None

    @app.post("/requests/{request_id}/run")
    def run_request(request_id: int) -> JSONResponse:
        """Start an approved request's run, once: the request is taken first, in one step, and
        given back if the run doesn't start."""
        try:
            found = asked.move(request_id, "approved", "started")
        except approvals.NoRequest as none:
            raise HTTPException(404, str(none)) from None
        except approvals.AlreadyDecided as decided:
            raise HTTPException(409, str(decided)) from None
        status, body = runs.start(RunRequest(system=found.system, dataset=found.dataset,
                                             seed=found.seed))  # fmt: skip
        if status != 202:
            asked.move(request_id, "started", "approved")
        return JSONResponse({**body, "request": request_id}, status_code=status)

    @app.post("/predict")
    def run_predict(request: PredictRequest) -> dict[str, Any]:
        folder = _run_dir(root, request.run_id)
        try:  # under the run lock, as a run is: never beside a batch's or a run's containers
            with Harness(root).locked():
                return {"run_id": request.run_id, "predictions": predict(folder, request.rows)}
        except HarnessBusy as busy:
            raise HTTPException(409, f"{busy}; predict after it") from None
        except (docker.StaleImage, docker.DockerUnreachable) as unready:  # or ImageNotFound
            raise HTTPException(503, str(unready)) from None

    return app
