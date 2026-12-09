"""The order Phase 2's pair cases run in (docs/adr/0067, 0110).

Each pair is 4 cases: v1's and v2's halves, "before" and "after". Pair by pair, the system that
goes first alternates, and so does the half, so neither system nor half always runs on a hot or
a cold laptop. Pairs go seed by seed, host by host.

- **The calibration** runs 3 pairs on each dev host outside the ceiling, seeds 0 to 2, at one
  level at a time (docs/adr/0110).
- **Week 11** runs the pair count on the benchmark hosts outside the ceiling, spread over them in
  turn: pair j on host j mod 14, seed j div 14 (docs/adr/0015).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from agentic_ml.data.pairs import Half

System = Literal["v1", "v2"]
SYSTEMS: tuple[System, System] = ("v1", "v2")
HALVES: tuple[Half, Half] = ("before", "after")
CALIBRATION_SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class PairCase:
    system: System
    did: int
    seed: int
    level: float
    wording: int
    half: Half

    def key(self) -> tuple[Any, ...]:
        return (self.system, self.did, self.seed, self.level, self.wording, self.half)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _pair(j: int, did: int, seed: int, level: float, wording: int) -> list[PairCase]:
    systems = SYSTEMS if j % 2 == 0 else SYSTEMS[::-1]
    halves = HALVES if (j // 2) % 2 == 0 else HALVES[::-1]
    return [PairCase(s, did, seed, level, wording, h) for s in systems for h in halves]


def calibration(hosts: Sequence[int], level: float, wording: int) -> list[PairCase]:
    """One level's calibration cases: 3 pairs per host, 4 cases each."""
    found: list[PairCase] = []
    for seed in CALIBRATION_SEEDS:
        for did in hosts:
            found += _pair(len(found) // 4, did, seed, level, wording)
    return found


def week11(hosts: Sequence[int], count: int, level: float, wording: int) -> list[PairCase]:
    """Week 11's cases: `count` pairs over the hosts in turn."""
    found: list[PairCase] = []
    for j in range(count):
        found += _pair(j, hosts[j % len(hosts)], j // len(hosts), level, wording)
    return found
