"""One harness at a time on the laptop, across every checkout.

Each data folder has its own run lock, so main's checkout and v2's worktree wouldn't see each
other's. On 8 GB, two batches at once would share the memory every measurement assumes is the
run's. So the laptop has one more lock, in a fixed place outside any data folder:

- **The run lock**, `run.lock`, is held by every harness while it runs, with who holds it in
  `run.json`. The operating system releases it when the process ends, however it ends.
- **The batch claim**, `batch.json`, names the checkout whose batch is running and the batch's
  process. A batch claims it first and releases it at its end. Between the batch's commands
  no harness holds the run lock, so the claim is what keeps another checkout out then. A
  claim whose process has ended is stale, and is ignored.

A batch's own commands, and the clones its steps make, carry its process in `AGENTIC_ML_BATCH`,
so its claim lets them in. The place is `~/.agentic-ml`, or `AGENTIC_ML_MACHINE` for tests.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

BATCH_ENV = "AGENTIC_ML_BATCH"


class Busy(RuntimeError):
    """Another checkout's harness or batch has the laptop."""


def place() -> Path:
    found = Path(os.environ.get("AGENTIC_ML_MACHINE", Path.home() / ".agentic-ml"))
    found.mkdir(parents=True, exist_ok=True)
    return found


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # another user's process: alive
        return True
    return True


def batch_claim() -> dict[str, Any] | None:
    """The live batch claim, or None if there is none or its process has ended."""
    path = place() / "batch.json"
    try:
        claim: dict[str, Any] = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return claim if alive(int(claim["pid"])) else None


def claim_batch(checkout: Path, pid: int) -> None:
    """Claim the laptop for a batch of this checkout. Refused while another checkout's batch
    or harness has it."""
    with _holding(checkout, f"batch {pid}"):  # no harness of any checkout runs meanwhile
        claim = batch_claim()
        if claim is not None and claim["pid"] != pid:
            raise Busy(f"a batch of {claim['checkout']} has the laptop (process {claim['pid']})")
        record = {"checkout": str(checkout), "pid": pid,
                  "since": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
        (place() / "batch.json").write_text(json.dumps(record) + "\n")


def release_batch(pid: int) -> None:
    claim = batch_claim()
    if claim is None or claim["pid"] == pid:
        (place() / "batch.json").unlink(missing_ok=True)


@contextmanager
def _holding(checkout: Path, what: str) -> Iterator[None]:
    handle: IO[str] = (place() / "run.lock").open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        try:
            holder = json.loads((place() / "run.json").read_text())
        except (OSError, json.JSONDecodeError):
            holder = {"checkout": "unknown"}
        raise Busy(f"a harness of {holder['checkout']} is running ({holder.get('what')})") from None
    try:
        (place() / "run.json").write_text(json.dumps({"checkout": str(checkout), "what": what,
                                                      "pid": os.getpid()}) + "\n")  # fmt: skip
        yield
    finally:
        handle.close()


@contextmanager
def run_lock(checkout: Path) -> Iterator[None]:
    """Hold the laptop's run lock while a harness runs. Refused while a harness of any checkout
    runs, or while another checkout's batch has claimed the laptop."""
    with _holding(checkout, f"harness {os.getpid()}"):
        claim = batch_claim()
        mine = os.environ.get(BATCH_ENV) == str(claim["pid"]) if claim else False
        if claim is not None and Path(claim["checkout"]) != checkout and not mine:
            raise Busy(f"a batch of {claim['checkout']} has the laptop (process {claim['pid']})")
        yield
