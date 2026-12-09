"""One clock for every timestamp the project writes, and one for every duration it measures.

Under the work budget, nothing in a run decides by time, so these only measure: no replay needs
the run's times to match it (docs/adr/0048-no-timings-for-the-agent.md).
"""

from __future__ import annotations

import datetime as dt
import time


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def monotonic() -> float:
    return time.monotonic()
