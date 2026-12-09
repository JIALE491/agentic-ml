"""Random search over one learner's parameters, in an order fixed by the seed."""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from agentic_ml.core.cv import Scores
from agentic_ml.core.learners import Learner, TooLarge

DRAWS_PER_TRIAL = 20  # how many draws over the memory limit may be skipped, per trial asked for


def candidates(learner: Learner, seed: int, call: int) -> Iterator[dict[str, Any]]:
    """The defaults, then random draws from the learner's space. The same seed and call number
    always give the same order."""
    yield dict(learner.defaults)
    rng = np.random.default_rng([seed, zlib.crc32(learner.name.encode()), call])
    while True:
        yield {name: param.sample(rng) for name, param in learner.space.items()}


class Seen(Exception):
    """The configuration was already scored: it uses no work, and isn't a trial."""


@dataclass(frozen=True)
class Trial:
    params: dict[str, Any]
    scores: Scores | None  # None if the draw was over the memory limit, and skipped
    note: str = ""


def random_search(
    learner: Learner,
    run: Callable[[dict[str, Any]], Scores],
    *,
    seed: int,
    call: int,
    max_trials: int,
) -> list[Trial]:
    """Run configurations in seeded order until `max_trials` have run. `run(params)`
    cross-validates one configuration. A draw over the memory limit, or one already scored, is
    skipped and doesn't count as a trial. Nothing here depends on time
    (docs/adr/0045-a-work-budget.md)."""
    trials: list[Trial] = []
    draws = candidates(learner, seed, call)
    for _ in range(max_trials * DRAWS_PER_TRIAL):
        if sum(t.scores is not None for t in trials) >= max_trials:
            break
        params = next(draws)
        try:
            trials.append(Trial(params, run(params)))
        except TooLarge as error:
            trials.append(Trial(params, None, f"skipped: {error}"))
        except Seen:
            trials.append(Trial(params, None, "seen"))
    return trials
