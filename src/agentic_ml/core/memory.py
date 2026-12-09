"""Peak memory of the container: what the tools and the baselines report, and the pilot's memory
gate measured."""

from __future__ import annotations

import resource
from pathlib import Path

CGROUP_PEAK = Path("/sys/fs/cgroup/memory.peak")


def peak_memory_mb() -> float:
    """The cgroup's peak if the kernel reports it, else this process tree's max RSS."""
    if CGROUP_PEAK.exists():
        return round(int(CGROUP_PEAK.read_text()) / 2**20, 1)
    kib = max(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )
    return round(kib / 1024, 1)
