"""Deadlines for model fits, so that a fit stops at a given time.

Under the work budget no tool sets one (docs/adr/0045-a-work-budget.md), so in a run the
learners' checks do nothing; the memory probe still uses them. `with until(at):` sets a
deadline, a time on `clock.monotonic()`, for every fit started inside the block. Boosting checks
it after each round and forests after each chunk of trees (see `core.learners`), and they raise
`DeadlinePassed` once it has gone by. An inner deadline can only bring the time forward, never
push it back.
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager

from agentic_ml.core import clock

_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar("deadline", default=None)


class DeadlinePassed(RuntimeError):
    pass


@contextmanager
def until(at: float) -> Iterator[None]:
    outer = _deadline.get()
    token = _deadline.set(at if outer is None else min(at, outer))
    try:
        yield
    finally:
        _deadline.reset(token)


def check() -> None:
    at = _deadline.get()
    if at is not None and clock.monotonic() > at:
        raise DeadlinePassed("stopped at its time limit")
