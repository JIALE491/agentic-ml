"""Approval before a run: a run asked for through the API waits until someone at
this machine's terminal approves it.

The requests are kept in one SQLite file, `data/platform/platform.sqlite`, behind a small
interface, `Requests`, with an in-memory fake for tests (one store, SQLite, from the
standard library; no server database). Each connection is opened for one operation and closed,
so the API's threads and the CLI never share one.

A request's life: `pending`, then `approved` or `rejected` by the owner, then `started` once the
API has started its run. A decision is made once; a started request never starts again.
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol

from agentic_ml.core.clock import utc_now
from agentic_ml.paths import data_root

Status = Literal["pending", "approved", "rejected", "started"]
STORE = "platform/platform.sqlite"  # under the data root, untracked


@dataclass(frozen=True)
class Request:
    id: int
    system: str
    dataset: int
    seed: int
    status: Status
    asked_at: str
    decided_at: str | None = None
    reason: str | None = None  # the owner's, for a rejection
    started_at: str | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class NoRequest(LookupError):
    """No request with that id."""


class AlreadyDecided(RuntimeError):
    """The request isn't in the state this step needs."""


class Requests(Protocol):
    def add(self, system: str, dataset: int, seed: int) -> Request: ...

    def get(self, request_id: int) -> Request: ...

    def all(self) -> list[Request]: ...

    def move(self, request_id: int, before: Status, after: Status, reason: str | None = None
             ) -> Request:  # fmt: skip
        """Move a request from `before` to `after`, or raise AlreadyDecided if it isn't
        `before`: the check and the change are one step, so two can't both win."""
        ...


def _stamped(found: Request, after: Status, reason: str | None) -> Request:
    now = utc_now()
    if after == "started":
        return replace(found, status=after, started_at=now)
    if found.status == "started":  # given back: the run didn't start, the approval stands
        return replace(found, status=after, started_at=None)
    return replace(found, status=after, decided_at=now, reason=reason)


class MemoryRequests:
    """The fake, for tests."""

    def __init__(self) -> None:
        self.rows: dict[int, Request] = {}

    def add(self, system: str, dataset: int, seed: int) -> Request:
        found = Request(len(self.rows) + 1, system, dataset, seed, "pending", utc_now())
        self.rows[found.id] = found
        return found

    def get(self, request_id: int) -> Request:
        if request_id not in self.rows:
            raise NoRequest(f"no request {request_id}")
        return self.rows[request_id]

    def all(self) -> list[Request]:
        return [self.rows[k] for k in sorted(self.rows)]

    def move(self, request_id: int, before: Status, after: Status, reason: str | None = None
             ) -> Request:  # fmt: skip
        found = self.get(request_id)
        if found.status != before:
            raise AlreadyDecided(f"request {request_id} is {found.status}, not {before}")
        self.rows[request_id] = _stamped(found, after, reason)
        return self.rows[request_id]


SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    system TEXT NOT NULL,
    dataset INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'started')),
    asked_at TEXT NOT NULL,
    decided_at TEXT,
    reason TEXT,
    started_at TEXT
)
"""
COLUMNS = ("id", "system", "dataset", "seed", "status", "asked_at", "decided_at", "reason",
           "started_at")  # fmt: skip


class SqliteRequests:
    """The requests in one SQLite file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or data_root() / STORE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute(SCHEMA)

    @contextlib.contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        """One connection for one operation, in one transaction that takes the write lock
        before its first read, so a check and the change after it can't be split by another
        connection; committed on success, rolled back on an error, always closed. (Python's
        own transactions begin only at the first write, after the read.)"""
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")
        finally:
            db.close()

    @staticmethod
    def _row(row: tuple[Any, ...] | None, request_id: int) -> Request:
        if row is None:
            raise NoRequest(f"no request {request_id}")
        return Request(**dict(zip(COLUMNS, row, strict=True)))

    def add(self, system: str, dataset: int, seed: int) -> Request:
        with self._db() as db:
            cursor = db.execute(
                "INSERT INTO requests (system, dataset, seed, status, asked_at) "
                "VALUES (?, ?, ?, 'pending', ?)",
                (system, dataset, seed, utc_now()),
            )
            request_id = int(cursor.lastrowid or 0)
            row = db.execute(f"SELECT {', '.join(COLUMNS)} FROM requests WHERE id = ?",
                             (request_id,)).fetchone()  # fmt: skip
        return self._row(row, request_id)

    def get(self, request_id: int) -> Request:
        with self._db() as db:
            row = db.execute(f"SELECT {', '.join(COLUMNS)} FROM requests WHERE id = ?",
                             (request_id,)).fetchone()  # fmt: skip
        return self._row(row, request_id)

    def all(self) -> list[Request]:
        with self._db() as db:
            rows = db.execute(f"SELECT {', '.join(COLUMNS)} FROM requests ORDER BY id").fetchall()
        return [self._row(r, 0) for r in rows]

    def move(self, request_id: int, before: Status, after: Status, reason: str | None = None
             ) -> Request:  # fmt: skip
        with self._db() as db:  # the read and the write are one transaction
            row = db.execute(f"SELECT {', '.join(COLUMNS)} FROM requests WHERE id = ?",
                             (request_id,)).fetchone()  # fmt: skip
            found = self._row(row, request_id)
            if found.status != before:
                raise AlreadyDecided(f"request {request_id} is {found.status}, not {before}")
            moved = _stamped(found, after, reason)
            db.execute(
                "UPDATE requests SET status = ?, decided_at = ?, reason = ?, started_at = ? "
                "WHERE id = ?",
                (moved.status, moved.decided_at, moved.reason, moved.started_at, request_id),
            )
        return moved
