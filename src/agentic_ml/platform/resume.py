"""Resume a stopped agent run from its own call log.

A run the harness stopped mid-run (killed, the laptop shut, Docker gone) is the harness's
failure, and its next attempt runs it again from the start. Resuming is that next
attempt with one change: its model answers from the stopped attempt's call log, in order, for as
long as each request is the one the log recorded, and from the live model after that.

The requests are the same while the run follows the same path: the tools' results are
reproducible, so a request whose key matches is answered with exactly the reply the
model gave then. The first request whose key differs, or the first past the log's end, goes to
the live model, and every later one too: the log is never consulted again once the run leaves
it. Nothing else is restored: no checkpointer, no saved state.

v1's code is not changed. The switch is a model that `agents.train` is given in the harness's own
process, as a replay's is: `resumed()` swaps `ModelSettings.model` for the attempt's length.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_ml.agents.calls import request_key
from agentic_ml.agents.model import Message, Reply, Served, ToolSpec
from agentic_ml.agents.systems import ModelSettings, memory_mode
from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import split
from agentic_ml.harness import steps
from agentic_ml.harness.runner import Harness, RunSpec
from agentic_ml.paths import data_root

SUMMARY = "resume.json"  # in the resumed attempt's folder: what came from the log


def logged(log: Path) -> list[dict[str, Any]]:
    """The call log's whole lines; a last line the stop cut in half is left out."""
    text = log.read_text() if log.is_file() else ""
    found = []
    for line in text.splitlines(keepends=True):
        if not line.endswith("\n"):
            break
        try:
            found.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return found


@dataclass
class Resumed:
    """The live model, behind the stopped attempt's call log."""

    live: Served
    entries: list[dict[str, Any]]
    from_log: int = 0  # requests answered from the log
    left_log_at: int | None = None  # the request, from 1, that first went to the live model
    why: str | None = None  # why it left: the log ended, or a request the log didn't hold
    calls: int = field(default=0, init=False)

    @property
    def name(self) -> str:
        return self.live.name

    def settings(self) -> dict[str, Any]:
        return self.live.settings()

    def load(self) -> float:
        return self.live.load()

    def unload(self) -> None:
        self.live.unload()

    def served_by(self) -> dict[str, str | None]:
        return self.live.served_by()

    def reply(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], seed: int, timeout: float
    ) -> Reply:
        self.calls += 1
        if self.left_log_at is None:
            if self.calls > len(self.entries):
                self.left_log_at, self.why = self.calls, "the log ended"
            else:
                entry = self.entries[self.calls - 1]
                key = request_key(self.name, self.settings(), messages, tools, seed)
                if key == entry["key"]:
                    self.from_log += 1
                    return Reply.from_json(entry["reply"])
                self.left_log_at, self.why = self.calls, "a request the log didn't hold"
        return self.live.reply(messages, tools, seed, timeout)

    def summary(self) -> dict[str, Any]:
        return {
            "logged": len(self.entries),
            "from_log": self.from_log,
            "left_log_at": self.left_log_at,
            "why": self.why,
        }


@contextlib.contextmanager
def resumed(log: Path) -> Iterator[list[Resumed]]:
    """Inside the block, the agent's model is the live one behind `log`. The list it yields
    holds the model once the run has made it."""
    made: list[Resumed] = []
    before = ModelSettings.model

    def model(self: ModelSettings, keep_alive: int) -> Resumed:
        found = Resumed(before(self, keep_alive), logged(log))
        made.append(found)
        return found

    ModelSettings.model = model  # type: ignore[method-assign,assignment]
    try:
        yield made
    finally:
        ModelSettings.model = before  # type: ignore[method-assign]


class NothingToResume(RuntimeError):
    """No stopped attempt with a call log to resume from."""


def stopped_attempt(harness: Harness, spec: RunSpec) -> RunRecord:
    """The spec's latest attempt, if the harness stopped it and it left a call log."""
    if harness.is_done(spec):
        raise NothingToResume(f"{spec.name} on {spec.did}, seed {spec.seed}, has a final result")
    attempts = [
        r
        for r in harness.records()
        if (r.system, r.dataset_id, r.seed) == (spec.name, spec.did, spec.seed)
    ]
    if not attempts:
        raise NothingToResume(f"{spec.name} on {spec.did}, seed {spec.seed}, has no attempt")
    last = max(attempts, key=lambda r: int(r.run_id.rpartition("-a")[2]))
    if last.status != "harness_failed":
        raise NothingToResume(f"{last.run_id} is {last.status}, not stopped by the harness")
    if not logged(harness.runs / last.run_id / "agent" / "calls.jsonl"):
        raise NothingToResume(f"{last.run_id} has no model call in its log")
    return last


def resume(harness: Harness, spec: RunSpec, role: str) -> RunRecord:
    """The next attempt of a stopped run, its model answering from the stopped one's log first.
    Needs the run lock, as any run does."""
    stopped = stopped_attempt(harness, spec)
    log = harness.runs / stopped.run_id / "agent" / "calls.jsonl"
    with resumed(log) as made:
        record = harness.run(spec, role)
    found = {
        "resumed": stopped.run_id,
        "run_id": record.run_id,
        "status": record.status,
        **(
            made[0].summary()
            if made
            else {
                "logged": len(logged(log)),
                "from_log": 0,
                "left_log_at": None,
                "why": "no model call",
            }
        ),
    }
    (harness.runs / record.run_id / SUMMARY).write_text(json.dumps(found, indent=2) + "\n")
    return record


# The live check: v1 on the dev dataset and seed whose recorded run was shortest, in a
# data root of its own, killed once its log holds STOP_AFTER calls, then resumed.
CHECK = RunSpec("v1", 31, 2)
STOP_AFTER = 4
WAIT_SECONDS = 1800  # for the first calls, and for the killed process to end
KEPT = Path.home() / ".agentic-ml" / "resume-check"  # the check's root once it is over: no run
# file of its own stays under data/, where the data manifest would take it


def check_root(folder: str) -> Path:
    """The check's own data root, holding copies of its dataset's sealed files: its runs, its
    vault ledger and its audit log stay apart from every published count."""
    root = data_root() / "platform" / "resume" / folder / "root"
    for part in ("splits", "vault"):
        source = data_root() / part / str(CHECK.did)
        target = root / part / str(CHECK.did)
        target.mkdir(parents=True, exist_ok=True)
        for path in source.iterdir():
            if path.is_file() and not (target / path.name).exists():
                shutil.copy2(path, target / path.name)
    split.verify(split.load_manifest()[CHECK.did], root)
    return root


def start(root: Path) -> int:
    """The run the check stops: v1's run, in its own process, as `agentic-ml run` makes it."""
    harness = Harness(root)
    with harness.locked():
        harness.run(CHECK, "dev")
    return 0


def live_check(folder: str) -> int:
    root = check_root(folder)
    harness = Harness(root)
    if harness.records():
        print(f"{root} already holds runs: use a new folder")
        return 1
    memory_mode()  # the CLI's checks before an agent's run (cli/runs.py), which this layer
    steps.served_as_recorded()  # can't import: the memory decision, and the model as recorded
    first = harness.runs / f"{harness.prefix}{CHECK.name}-{CHECK.did}-s{CHECK.seed}-a1"
    log = first / "agent" / "calls.jsonl"
    child = subprocess.Popen([sys.executable, "-m", "agentic_ml.platform.resume", str(root)])
    began = time.monotonic()
    while len(logged(log)) < STOP_AFTER:
        if child.poll() is not None or time.monotonic() - began > WAIT_SECONDS:
            print(f"the run ended or stalled before {STOP_AFTER} calls: exit {child.poll()}")
            child.kill()
            return 1
        time.sleep(0.2)
    os.kill(child.pid, signal.SIGKILL)  # as a laptop that shuts: nothing runs after it
    child.wait(timeout=WAIT_SECONDS)
    before = logged(log)
    print(f"killed {first.name} with {len(before)} calls logged", flush=True)
    with harness.locked():  # closes the killed attempt as the harness's, and its containers
        record = resume(harness, CHECK, "dev")
    summary = json.loads((harness.runs / record.run_id / SUMMARY).read_text())
    after = logged(harness.runs / record.run_id / "agent" / "calls.jsonl")
    unchanged = [
        a["key"] == b["key"] and a["reply"] == b["reply"]
        for a, b in zip(before, after, strict=False)
    ]
    valid = RunRecord.load(harness.runs / record.run_id / "record.json")
    passes = {
        "every_logged_call_from_the_log": summary["from_log"] == len(before)
        and summary["why"] == "the log ended",
        "the_logged_calls_unchanged": len(unchanged) == len(before) and all(unchanged),
        "a_valid_scored_record": valid.status == "scored" and valid.score is not None,
    }
    result = {
        "rule": "docs/adr/0135",
        "check": dataclasses.asdict(CHECK),
        "recorded_run": "v1.v11-31-s2-a1",
        "stopped_after": len(before),
        "stopped": first.name,
        "resume": summary,
        "score": valid.score,
        "model_calls": valid.model_calls,
        "passes": passes,
        "passed": all(passes.values()),
    }
    (root.parent / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    kept = KEPT / folder  # the data manifest takes every run file under data/
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(root, kept)
    print(f"the check's root, with its runs and its copies of the sealed files: {kept}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(start(Path(sys.argv[1])))
