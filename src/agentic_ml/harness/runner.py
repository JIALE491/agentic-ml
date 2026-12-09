"""The run loop: train in the sandbox, lock the estimate, score in a fresh container.

Trusted code here only reads JSON and Parquet written by containers; it never loads a model.
A run ends scored or failed, and either is final. Only the
harness's own failure, decided by the rerun rules, repeats a run. So does a
first hang: a run that makes no progress for 2 hours, or whose model server fails, runs again
once, and only a second hang is the system's failure.
"""

from __future__ import annotations

import dataclasses
import fcntl
import json
import math
import os
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import pandas as pd

from agentic_ml.agents import ollama
from agentic_ml.agents.systems import AGENTS, agent, memory_mode
from agentic_ml.core.clock import utc_now
from agentic_ml.core.run_record import UNFINISHED, Failure, RunRecord
from agentic_ml.data import split
from agentic_ml.evaluation import run_files
from agentic_ml.harness import agents, checkout, freeze, host, machine
from agentic_ml.harness.audit import AuditLog
from agentic_ml.harness.vault import SplitInfo, Vault
from agentic_ml.harness.versions import run_name, switches, v1_code_digest
from agentic_ml.paths import REPO_ROOT
from agentic_ml.sandbox import docker
from agentic_ml.tools.toolbox import CONFIGURATIONS

# The hang cutoff: every system's run is stopped as hung only after 2 hours in
# which it wrote nothing to its run folder and its container was never busy. The run-time limit
# is 12 hours for every system, over 3 times the slowest run estimated; a run
# still working then fails and isn't run again. The watcher enforces it. v1's code and Docker
# get an hour more, so the watcher always acts first.
IDLE_CUTOFF_SECONDS = 7200
# A file in a run's folder that cancels it during training: the API's DELETE writes it, and the
# watcher stops the run as it stops a hung one. It is the harness's stop, not a result, and the
# run can start again.
CANCEL_FILE = "CANCEL"
CANCELLED = "cancelled through the API during training; not a result, and the run can start again"

RUN_LIMIT_SECONDS = 12 * 3600
LIMIT_MARGIN_SECONDS = 3600
CUTOFF_SECONDS = RUN_LIMIT_SECONDS
STARTUP_GRACE_SECONDS = 30  # container start and teardown, on top of the cutoff
SCORING_TIMEOUT_SECONDS = 1800  # it only catches a hang
TOOL_JOBS = {"nollm": "agentic_ml.sandbox.jobs.nollm"}  # systems that drive the tools
WORK_JOBS = ("flaml",)  # baselines that search, so take the work budget
# While this file is in the data folder, batches stop before their next run, so I can have the
# laptop back after the current one.
PAUSE_FILE = "PAUSE"


# v2: the auditor, then v1's frozen agent on what it leaves. Its own module, so
# v1's code and its systems list stay as they are.
TEAMS = ("v2",)

# A team's training stage, by system: given the run's spec and record, its training split and its
# folder, the stage's result and why the harness stopped it, if it did. team/run_stage.py
# registers v2's, so the harness imports nothing from `team`.
TeamStage = Callable[["RunSpec", RunRecord, Path, Path], tuple[docker.Result, str | None]]
TEAM_STAGES: dict[str, TeamStage] = {}


# The columns a team's run left out of training, by system, given its record: the harness takes
# them out of the test features before scoring, so scoring sees the columns training saw.
# team/run_stage.py registers v2's. A system with none is scored on every column.
TestDrops = Callable[[RunRecord], Sequence[str]]
TEST_DROPS: dict[str, TestDrops] = {}


def team_stage(system: str) -> TeamStage:
    if system not in TEAM_STAGES:
        raise RuntimeError(f"{system}'s training stage isn't registered: import agentic_ml.team")
    return TEAM_STAGES[system]


def is_agent(system: str) -> bool:
    return system in AGENTS or system in TEAMS


class HarnessBusy(RuntimeError):
    pass


# This process's own hold on each data folder, beside the file lock: a filesystem that doesn't
# enforce flock, as Docker Desktop's sharing of a Mac's folders doesn't, still can't let two
# threads of one service, such as the API's, run at once.
_HELD: set[str] = set()
_HELD_GUARD = threading.Lock()


def stop_model_runner() -> None:
    """A run with no progress may be waiting on the model. Ending Ollama's model process turns
    that wait into the model server's error, and the next run loads the model again."""
    subprocess.run(["pkill", "-f", "ollama runner"], capture_output=True)


@dataclass(frozen=True)
class RunSpec:
    system: str
    did: int
    seed: int
    cutoff_seconds: int = CUTOFF_SECONDS
    ablation: str | None = None  # one of v1's switches off

    @property
    def name(self) -> str:
        return run_name(self.system, self.ablation)


@dataclass(frozen=True)
class Scoring:
    """How scoring ended: Docker never started its container (`result.started` is False),
    the system failed it, or the vault gave a score."""

    result: docker.Result
    failure: tuple[Failure, str] | None = None
    score: float | None = None


class Harness:
    def __init__(self, root: Path, runs: Path | None = None, prefix: str = "") -> None:
        """`runs` and `prefix` keep a freeze check's runs apart from the dev runs: in their own
        folder, with run ids the audit log can't confuse. The vault, its audit
        log and the splits are the one set every run shares. A worktree's runs take its prefix
        too, and its test reads go in its own audit log."""
        mine = checkout.of(root)
        self.root = root
        self.runs = runs or root / "runs"
        self.prefix = mine.run_prefix + prefix
        self.audit = AuditLog(root / mine.audit_log, folder=root)
        self.manifest = split.load_manifest()
        splits = {did: SplitInfo(e["classes"], e["n_test"]) for did, e in self.manifest.items()}
        self.vault = Vault(root, self.audit, splits)
        self.git_commit = _git_commit()
        self.image_id = _image_id()
        self.image_recipe = docker.recipe()
        self._lock: IO[str] | None = None

    @contextmanager
    def locked(self) -> Iterator[Harness]:
        """Hold the run lock while running: this data folder's, and the laptop's, which every
        checkout shares. The operating system releases both when this process
        ends, however it ends, so a free lock means no harness is running."""
        self.root.mkdir(parents=True, exist_ok=True)
        key = str(self.root.resolve())
        with _HELD_GUARD:
            if key in _HELD:
                raise HarnessBusy("another harness is running")
            _HELD.add(key)
        try:
            with self._file_locked():
                yield self
        finally:
            with _HELD_GUARD:
                _HELD.discard(key)

    @contextmanager
    def _file_locked(self) -> Iterator[Harness]:
        handle = (self.root / "harness.lock").open("w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise HarnessBusy("another harness is running") from None
        laptop = machine.run_lock(REPO_ROOT)
        try:
            laptop.__enter__()
        except machine.Busy as busy:
            handle.close()
            raise HarnessBusy(str(busy)) from None
        self._lock = handle
        try:
            docker.check_image()
            docker.remove_leftovers()
            self.close_stopped_attempts()
            yield self
        finally:
            self._lock = None
            laptop.__exit__(None, None, None)
            handle.close()

    def close_stopped_attempts(self) -> list[RunRecord]:
        """With the lock held, an unfinished attempt belongs to a harness that stopped.

        If the vault had already scored it, that score stands. Otherwise the attempt is
        the harness's own failure, and its last logged step says where it stopped.
        """
        closed = []
        for r in self.records():
            if r.status not in UNFINISHED:
                continue
            score = self.vault.recorded_score(r.run_id)
            if score is not None and r.status == "estimate_locked":
                r.log("the harness stopped after the vault scored; score taken from its ledger")
                r.record_score(score)
            else:
                last = r.steps[-1] if r.steps else "none logged"
                r.harness_fail(f"the harness stopped mid-run; last step: {last}")
            r.save(self.runs / r.run_id / "record.json")
            closed.append(r)
        return closed

    def records(self) -> list[RunRecord]:
        return [RunRecord.load(p) for p in sorted(self.runs.glob("*/record.json"))]

    def _attempts(self, spec: RunSpec) -> list[RunRecord]:
        return [
            r
            for r in self.records()
            if (r.system, r.dataset_id, r.seed) == (spec.name, spec.did, spec.seed)
        ]

    def pause_requested(self) -> bool:
        return (self.root / PAUSE_FILE).exists()

    def is_done(self, spec: RunSpec) -> bool:
        """Scored and failed runs are final. A harness failure is run again."""
        return any(r.status in ("scored", "failed") for r in self._attempts(spec))

    def run(self, spec: RunSpec, role: str) -> RunRecord:
        if self._lock is None:
            raise RuntimeError("runs need the run lock: use `with harness.locked():`")
        if is_agent(spec.system):
            agent("v1")  # refuses an agent without v1's model, which v2 runs too (0025, 0114)
        freeze.require(role, freeze.digests(), system=spec.name)  # each system's record (0113)
        attempt = len(self._attempts(spec)) + 1
        run_id = f"{self.prefix}{spec.name}-{spec.did}-s{spec.seed}-a{attempt}"
        run_dir = self.runs / run_id
        record_path = run_dir / "record.json"
        record = RunRecord(
            run_id=run_id,
            system=spec.name,
            dataset_id=spec.did,
            role=role,
            seed=spec.seed,
            budget_seconds=spec.cutoff_seconds,  # the safety cutoff, under the work budget
            work={"configurations": CONFIGURATIONS}
            | ({"model_calls": agents.loop.MODEL_CALLS} if is_agent(spec.system) else {}),
            started=utc_now(),
            git_commit=self.git_commit,
            image_id=self.image_id,
            image_recipe=self.image_recipe or None,
        )
        record.save(record_path)
        try:
            return self._run(spec, record, record_path)
        except Exception as error:
            # An exception here is in the harness's own code: everything that reads what a
            # system wrote is caught inside `_run` and counted as the system's failure.
            if record.status in UNFINISHED:
                record.harness_fail(f"harness error: {error!r}")
                record.save(record_path)
            raise

    def _run(self, spec: RunSpec, record: RunRecord, record_path: Path) -> RunRecord:
        run_dir = record_path.parent
        run_id = record.run_id
        paths = split.split_paths(spec.did, self.root)
        split.verify(self.manifest[spec.did], self.root)

        unloaded = ollama.unload_all()  # no run shares the laptop with a model it didn't load
        record.log("no model in memory" + (f"; unloaded {', '.join(unloaded)}" if unloaded else ""))
        record.log(host.load())  # the load every run shares
        train_out = run_dir / "train"
        train_out.mkdir(parents=True)
        record.log("training container launched")
        record.save(record_path)
        swapped = host.swapouts()
        record.log(f"stopped as hung after {IDLE_CUTOFF_SECONDS} s without progress, and at "
                   f"{spec.cutoff_seconds} s in any case")  # fmt: skip
        agent = is_agent(spec.system)
        watch = docker.Watch((run_dir,), IDLE_CUTOFF_SECONDS, limit_seconds=spec.cutoff_seconds,
                             poll_seconds=docker.WATCH_POLL_SECONDS,
                             on_hang=stop_model_runner if agent else None,
                             cancel=run_dir / CANCEL_FILE)  # fmt: skip
        with docker.watching(watch):
            if spec.system in TEAMS:
                trained, stop = team_stage(spec.system)(spec, record, paths.train, run_dir)
            elif agent:
                trained, stop = self._train_agent(
                    spec, record, paths.train, train_out, run_dir / "agent"
                )
            else:
                trained = docker.run(
                    self._job(spec),
                    mounts=[
                        docker.Mount(paths.train, "/data/train.parquet"),
                        docker.Mount(train_out, "/out", writable=True),
                    ],
                    timeout_seconds=spec.cutoff_seconds + LIMIT_MARGIN_SECONDS,
                )
                stop = "training reached its time limit" if trained.timed_out else None
        if watch.cancelled:
            record.log(_exit_step("training", trained))
            record.harness_fail(CANCELLED)
            record.save(record_path)
            return record
        if watch.over_limit:
            if swapped is not None and (now := host.swapouts()) is not None:
                record.swapouts = now - swapped
            record.log(_exit_step("training", trained))
            hours = spec.cutoff_seconds // 3600
            why = f"still running at the {hours}-hour limit; not run again"
            return self._fail(record, record_path, "over_budget", why)
        if watch.hung:
            stop = f"no progress for {IDLE_CUTOFF_SECONDS // 3600} hours" + (
                f" ({stop})" if stop and agent else ""
            )
        if swapped is not None and (now := host.swapouts()) is not None:
            record.swapouts = now - swapped
        record.log(_exit_step("training", trained))
        if not trained.started:
            return self._harness_failed(record, record_path, "training", trained)
        record.train_seconds = round(trained.seconds, 1)
        if stop is not None:
            return self._hung(spec, record, record_path, stop)
        record.finished_within_budget = trained.ok
        if not trained.ok:
            return self._fail(record, record_path, *_failure(trained, "training"))
        try:
            report = json.loads((train_out / "estimate.json").read_text())
            estimate = float(report["estimate"])
        except Exception as error:  # whatever the system wrote, a bad report is its own failure
            ended = f" (the agent ended: {record.agent_ended})" if record.agent_ended else ""
            return self._fail(
                record, record_path, "invalid_output", f"no estimate{ended}: {error!r}"
            )
        if not (math.isfinite(estimate) and 0.0 <= estimate <= 1.0):
            return self._fail(record, record_path, "invalid_output", f"estimate {estimate}")
        record.peak_memory_mb = report.get("peak_memory_mb")
        record.finish = report.get("finish")
        if agent:
            drops = report.get("features", {}).get("drop", [])
            record.flagged_kept = flagged_kept(train_out, drops)
            if record.flagged_kept:
                record.log(f"flagged but kept: {', '.join(record.flagged_kept)}")
        record.lock_estimate(estimate)
        record.save(record_path)

        def log(step: str) -> None:
            record.log(step)
            record.save(record_path)

        drop = list(TEST_DROPS[spec.system](record)) if spec.system in TEST_DROPS else []
        scoring = self.score(
            run_id, spec.did, train_out / "model.joblib", run_dir / "score", log, drop=drop
        )
        if not scoring.result.started:
            return self._harness_failed(record, record_path, "scoring", scoring.result)
        if scoring.result.timed_out:
            return self._hung(spec, record, record_path, "scoring reached its cutoff")
        if scoring.failure:
            return self._fail(record, record_path, *scoring.failure)
        assert scoring.score is not None
        record.record_score(scoring.score)
        if swapped is not None and (now := host.swapouts()) is not None:
            record.swapouts = now - swapped  # the whole run's, training and scoring
        record.save(record_path)
        return record

    def score(
        self,
        run_id: str,
        did: int,
        model_file: Path,
        out: Path,
        log: Callable[[str], None],
        drop: Sequence[str] = (),
    ) -> Scoring:
        """Predict the test features in a fresh container, then submit the predictions to the
        vault once. Runs and the model-picking checks are scored only here,
        after their estimate is written. `log` keeps each step where a stopped harness finds it.
        `drop` names the columns the run left out of training, which the container doesn't get
        either. With none, it gets the sealed test features as they are."""
        out.mkdir()
        self.audit.record("test_features_mounted", run_id=run_id, did=did)
        without = f", without {', '.join(drop)}" if drop else ""
        log(f"scoring container launched with the test features{without}")
        with self._test_features(did, drop) as features:
            result = docker.run(
                ["python", "-m", "agentic_ml.sandbox.jobs.predict"],
                mounts=[
                    docker.Mount(model_file, "/model/model.joblib"),
                    docker.Mount(features, "/data/test_features.parquet"),
                    docker.Mount(out, "/out", writable=True),
                ],
                timeout_seconds=SCORING_TIMEOUT_SECONDS,
            )
        log(_exit_step("scoring", result))
        if not result.started:
            return Scoring(result)
        if not result.ok:
            return Scoring(result, failure=_failure(result, "scoring"))
        try:
            predictions = pd.read_parquet(out / "predictions.parquet")
            self.vault.validate(did, predictions)
        except Exception as error:  # whatever the system wrote, a bad file is its own failure
            return Scoring(result, failure=("invalid_output", f"predictions: {error!r}"))
        log("predictions submitted")
        return Scoring(result, score=self.vault.submit(run_id, did, predictions))  # errors: ours

    @contextmanager
    def _test_features(self, did: int, drop: Sequence[str]) -> Iterator[Path]:
        """The sealed test features, or, with columns to drop, a copy without them that lives
        only while the container runs, in the data folder and never in the run's."""
        sealed = split.split_paths(did, self.root).test_features
        if not drop:
            yield sealed
            return
        frame = pd.read_parquet(sealed)
        unknown = sorted(set(drop) - set(frame.columns))
        if unknown:
            raise ValueError(f"dropped columns not in the test features: {unknown}")
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".scoring-") as folder:
            features = Path(folder) / "test_features.parquet"
            frame.drop(columns=list(drop)).to_parquet(features)
            yield features

    @staticmethod
    def _job(spec: RunSpec) -> list[str]:
        if spec.system in TOOL_JOBS:
            job = ["python", "-m", TOOL_JOBS[spec.system]]
        else:
            job = [
                "python",
                "-m",
                "agentic_ml.sandbox.jobs.train_baseline",
                "--system",
                spec.system,
            ]
        work = (
            ["--trials", str(CONFIGURATIONS)] if spec.system in TOOL_JOBS
            else ["--configurations", str(CONFIGURATIONS)] if spec.system in WORK_JOBS
            else []
        )  # fmt: skip
        return [*job, "--seed", str(spec.seed), "--threads", str(docker.THREADS), *work]

    @staticmethod
    def _train_agent(
        spec: RunSpec, record: RunRecord, train_split: Path, train_out: Path, agent_dir: Path
    ) -> tuple[docker.Result, str | None]:
        """The agent's training stage, and why the harness stopped it, if it did."""
        system = agent(spec.system)
        if spec.system == "v1":
            record.code_digest = v1_code_digest()
        stage = agents.train(
            system.model,
            system.role,
            train_split=train_split,
            out=train_out,
            agent_dir=agent_dir,
            seed=spec.seed,
            grace_seconds=STARTUP_GRACE_SECONDS,
            memory=memory_mode(),
            cutoff_seconds=spec.cutoff_seconds + LIMIT_MARGIN_SECONDS,
            feedback=switches(spec.name)["feedback"],
        )
        o = stage.outcome
        record.memory_mode, record.unloads = stage.memory, o.unloads
        record.reload_seconds = round(o.reload_seconds, 1)
        record.model, record.model_settings = system.model.name, dataclasses.asdict(system.model)
        record.model_reloads, record.max_prompt_tokens = o.model_reloads, o.max_prompt_tokens
        record.cut_results = o.cut_results
        record.ollama_version = stage.served_by.get("ollama_version")
        record.model_digest = stage.served_by.get("model_digest")
        record.model_calls, record.model_seconds = o.model_calls, round(o.model_seconds, 1)
        record.tool_calls, record.refused_calls, record.agent_ended = (
            o.tool_calls, o.refused_calls, o.ended,
        )  # fmt: skip
        record.unreadable_calls = o.unreadable_calls
        record.loop_tunes = o.loop_tunes
        record.log(f"model loaded in {stage.load_seconds:.1f} s; the agent ended: {o.ended}")
        stop = f"the harness stopped the agent: {o.ended}" if stage.harness_stop else None
        return stage.result, stop

    def _hung(self, spec: RunSpec, record: RunRecord, path: Path, why: str) -> RunRecord:
        """A first hang is the harness's stop, and the run runs again. A second one is the
        system's failure: heavy load alone shouldn't fail a run that would finish on a quiet
        laptop."""
        record.hung = why
        if any(a.hung for a in self._attempts(spec) if a.run_id != record.run_id):
            return self._fail(record, path, "over_budget", f"{why}, for the second time")
        record.harness_fail(f"{why}; it runs again once")
        record.save(path)
        return record

    @staticmethod
    def _fail(record: RunRecord, path: Path, failure: Failure, error: str) -> RunRecord:
        record.fail(failure, error)
        record.save(path)
        return record

    @staticmethod
    def _harness_failed(
        record: RunRecord, path: Path, stage: str, result: docker.Result
    ) -> RunRecord:
        record.harness_fail(f"Docker never started the {stage} container: {result.stderr[-500:]}")
        record.save(path)
        return record


def _exit_step(stage: str, result: docker.Result) -> str:
    if not result.started:
        return f"{stage} container never started"
    notes = [note for note, on in (("timed out", result.timed_out),
                                   ("out of memory", result.oom_killed)) if on]  # fmt: skip
    return f"{stage} container exited: code {result.returncode}, {result.seconds:.0f} s" + "".join(
        f", {note}" for note in notes
    )


def _failure(result: docker.Result, stage: str) -> tuple[Failure, str]:
    if result.timed_out:
        return "over_budget", f"{stage} passed its time limit"
    if result.oom_killed:
        return "out_of_memory", f"{stage} was killed at the memory cap"
    return "crashed", f"{stage} exited with code {result.returncode}: {result.stderr[-2000:]}"


# What a run runs, and the batch script that ran it; the registry isn't
CODE = ("src", "docker", "pyproject.toml", "uv.lock", "scripts")


BATCH_COMMIT = "AGENTIC_ML_BATCH_COMMIT"  # a batch's starting commit


def flagged_kept(train_dir: Path, drops: Sequence[str]) -> list[str]:
    """The columns the run's last recorded audit flagged that its finished model still used:
    the audit from the tools' trace, the drops from the model, not from anything the agent wrote.
    A missing or unreadable trace is an error, not "none"."""
    return [c for c in run_files.last_flagged(train_dir) if c not in set(drops)]


def _git_commit() -> str | None:
    """HEAD, marked "-dirty" when the code has uncommitted changes. Measurements a batch writes
    to the registry before its runs don't count. In a
    batch, the commit it started at, so a commit made while it runs can't split its records."""
    if os.environ.get(BATCH_COMMIT):
        return os.environ[BATCH_COMMIT]
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", *CODE], capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("-dirty" if dirty.stdout.strip() else "")


def _image_id() -> str | None:
    return docker.inspect("{{.Id}}")


def interleaved(
    systems: Sequence[str], datasets: Sequence[int], seeds: Sequence[int]
) -> list[RunSpec]:
    """Rotate the system order per dataset and seed, so no system always runs hot or cold."""
    specs = []
    for seed in seeds:
        for i, did in enumerate(datasets):
            shift = (i + seed) % len(systems)
            for system in [*systems[shift:], *systems[:shift]]:
                specs.append(RunSpec(system, did, seed))
    return specs
