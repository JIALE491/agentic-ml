"""Each benchmark week's runs, in a fixed order.

1. Seed by seed: every system and dataset at seed 0, then 1, then 2.
2. Within a seed, the largest datasets first, by rows times features.
3. Within a dataset, the systems rotate, so a different system goes first on each dataset.
4. v1's runs and the model-free runs alternate where the order allows: each week's systems are
   listed with them interleaved, and the rotation keeps that order.

Week 11's v1 half runs under v2's freeze record, so it isn't here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SEEDS = (0, 1, 2)
# Each week's systems, interleaved: a system with a model, then one without, where there are
# both. "v1:no-feedback" is v1 with an ablation's switch off. Memory was dropped before the
# freeze, and its ablation with it.
WEEKS: dict[int, tuple[str, ...]] = {
    6: ("v1", "flaml", "lgbm", "logreg"),
    8: ("nollm", "v1:no-feedback"),
    11: ("v2",),  # v2's benchmark pass, under v2's record; then its leak suite and the pairs
}


@dataclass(frozen=True)
class Planned:
    system: str  # as `agentic-ml run --system` takes it
    ablation: str | None
    dataset: int
    seed: int

    def line(self) -> str:
        return f"{self.system} {self.ablation or '-'} {self.dataset} {self.seed}"


class NotBuilt(ValueError):
    """A week names an ablation whose switch isn't built yet."""


def by_size(datasets: Sequence[Mapping[str, Any]]) -> list[int]:
    """The datasets, largest first: rows times features, then rows, then id."""
    ordered = sorted(datasets, key=lambda d: (-d["rows"] * d["features"], -d["rows"], d["did"]))
    return [d["did"] for d in ordered]


def plan(week: int, datasets: Sequence[Mapping[str, Any]], ablations: Sequence[str]
         ) -> list[Planned]:  # fmt: skip
    """The week's runs in order. `ablations` are the switches built so far."""
    if week not in WEEKS:
        raise ValueError(f"no batch for week {week}; the weeks are {sorted(WEEKS)}")
    systems: list[tuple[str, str | None]] = []
    for name in WEEKS[week]:
        system, _, switch = name.partition(":")
        if switch and switch not in ablations:
            raise NotBuilt(f"week {week} needs v1's {switch} switch, which isn't built yet")
        systems.append((system, switch or None))
    order = by_size(datasets)
    runs = []
    for seed in SEEDS:
        for i, did in enumerate(order):
            turn = (i + seed) % len(systems)
            for name, ablation in systems[turn:] + systems[:turn]:
                runs.append(Planned(name, ablation, did, seed))
    return runs
