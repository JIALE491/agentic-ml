"""What the harness reads from the machine itself: its free memory and swap, from macOS's vm_stat
and sysctl or from Linux's /proc. Nothing here looks at which apps are open."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

MEMINFO = Path("/proc/meminfo")
VMSTAT = Path("/proc/vmstat")


@dataclass(frozen=True)
class Memory:
    """System-wide memory in MB: what is free now, the swap-outs since the machine started, and
    `swap_used_mb`, the swap in use now, where it can be read."""

    free_mb: float
    swapouts: int
    swap_used_mb: float | None = None


def parse_vm_stat(text: str) -> Memory:
    page = int(re.search(r"page size of (\d+) bytes", text).group(1))  # type: ignore[union-attr]
    pages = {
        name.strip().strip('"'): int(value.strip().rstrip("."))
        for name, value in (line.split(":", 1) for line in text.splitlines()[1:] if ":" in line)
    }

    def mb(*names: str) -> float:
        return round(sum(pages.get(n, 0) for n in names) * page / 2**20, 1)

    return Memory(
        free_mb=mb("Pages free", "Pages speculative"),
        swapouts=pages["Swapouts"],
    )


def parse_swapusage(text: str) -> float | None:
    """The swap in use, in MB, from `sysctl vm.swapusage`."""
    found = re.search(r"used\s*=\s*([\d.]+)([MG])", text)
    if not found:
        return None
    return round(float(found.group(1)) * (1024 if found.group(2) == "G" else 1), 1)


def parse_meminfo(meminfo: str, vmstat: str) -> Memory:
    """Linux's /proc/meminfo and /proc/vmstat, in the same terms as macOS's."""
    kb = {
        name: int(value.split()[0])
        for name, value in (line.split(":", 1) for line in meminfo.splitlines() if ":" in line)
    }
    counts = dict(line.split() for line in vmstat.splitlines() if len(line.split()) == 2)

    def mb(name: str) -> float:
        return round(kb.get(name, 0) / 1024, 1)

    return Memory(
        free_mb=mb("MemAvailable"),
        swapouts=int(counts.get("pswpout", 0)),
        swap_used_mb=round(mb("SwapTotal") - mb("SwapFree"), 1),
    )


def open_apps() -> dict[str, float] | None:
    """Nothing: no code looks at which apps are open. Kept only because v2's
    case runners and the leak suite's call it, and changing them would change v2's code digest
    and the leak suite's."""
    return None


def memory() -> Memory | None:
    """Now, from /proc on Linux or vm_stat on macOS; None where neither can be read."""
    if MEMINFO.is_file() and VMSTAT.is_file():
        try:
            return parse_meminfo(MEMINFO.read_text(), VMSTAT.read_text())
        except (OSError, ValueError):
            return None
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    found = parse_vm_stat(out)
    try:
        swap = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True,
                              check=True).stdout  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return found
    return Memory(**{**found.__dict__, "swap_used_mb": parse_swapusage(swap)})


def swapouts() -> int | None:
    now = memory()
    return None if now is None else now.swapouts


def load() -> str:
    """The load a run shares the machine with, for its log: free memory and swap in use."""
    now = memory()
    if now is None:
        return "free memory unknown"
    swap = "unknown" if now.swap_used_mb is None else f"{now.swap_used_mb:.0f} MB"
    return f"free memory {now.free_mb:.0f} MB, swap in use {swap}"
