"""The seeded dataset draw.

Pure functions over a metadata snapshot, so the draw can be re-run and checked offline.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from agentic_ml.data.openml_api import DatasetMeta

SEED = 20261107

MAX_ROWS = 50_000
MAX_FEATURES = 100
BENCHMARK_MIN_ROWS = 2_000
DEV_MIN_ROWS = 1_000
LARGE_ROWS = 40_000
N_BENCHMARK = 20
N_DEV = 8

FAMILIES: dict[str, frozenset[int]] = {
    "mfeat": frozenset({14, 16, 18, 22}),
    "nasa-defect": frozenset({1049, 1050, 1053, 1063, 1067, 1068}),
}


def family_of(did: int) -> str | None:
    for family, members in FAMILIES.items():
        if did in members:
            return family
    return None


def seeded_order(dids: Iterable[int], step: str, seed: int = SEED) -> list[int]:
    """Order ids by SHA-256 of "seed|step|id": a shuffle no library version can change."""
    return sorted(dids, key=lambda did: hashlib.sha256(f"{seed}|{step}|{did}".encode()).hexdigest())


@dataclass(frozen=True)
class Draw:
    seed: int
    base_pool: tuple[int, ...]
    benchmark_eligible: tuple[int, ...]
    family_representatives: dict[str, int]
    large_dev: int
    benchmark: tuple[int, ...]
    dev: tuple[int, ...]


def draw(datasets: Sequence[DatasetMeta], seed: int = SEED) -> Draw:
    base = sorted(
        (d for d in datasets if d.rows <= MAX_ROWS and d.features <= MAX_FEATURES),
        key=lambda d: d.did,
    )

    eligible = [d.did for d in base if d.rows >= BENCHMARK_MIN_ROWS]
    representatives: dict[str, int] = {}
    for name, members in FAMILIES.items():
        in_family = [did for did in eligible if did in members]
        if in_family:
            representatives[name] = seeded_order(in_family, f"family-{name}", seed)[0]
    eligible = [
        did for did in eligible if (fam := family_of(did)) is None or representatives[fam] == did
    ]

    rows = {d.did: d.rows for d in base}
    large = [did for did in eligible if rows[did] > LARGE_ROWS]
    large_dev = seeded_order(large, "large-dev", seed)[0]

    pool = [did for did in eligible if did != large_dev]
    benchmark = seeded_order(pool, "benchmark", seed)[:N_BENCHMARK]
    benchmark_families = {f for did in benchmark if (f := family_of(did)) is not None}

    dev_pool = [
        d.did
        for d in base
        if d.rows >= DEV_MIN_ROWS
        and d.did not in benchmark
        and d.did != large_dev
        and family_of(d.did) not in benchmark_families
    ]
    dev = [large_dev]
    families_in_dev: set[str] = set()
    for did in seeded_order(dev_pool, "dev", seed):
        if len(dev) == N_DEV:
            break
        dev_family = family_of(did)
        if dev_family is not None:
            if dev_family in families_in_dev:
                continue
            families_in_dev.add(dev_family)
        dev.append(did)

    if len(benchmark) != N_BENCHMARK or len(dev) != N_DEV:
        raise ValueError(f"draw came up short: {len(benchmark)} benchmark, {len(dev)} dev")
    return Draw(
        seed=seed,
        base_pool=tuple(d.did for d in base),
        benchmark_eligible=tuple(eligible),
        family_representatives=representatives,
        large_dev=large_dev,
        benchmark=tuple(sorted(benchmark)),
        dev=tuple(sorted(dev)),
    )


VALIDATION_MIN_ROWS = 750  # three quarters of dev's 1,000, which only 3 of the rest meet
N_VALIDATION = 8


def validation(
    datasets: Sequence[DatasetMeta], drawn: Iterable[int], seed: int = SEED
) -> list[int]:
    """The validation leak suite's datasets: base-pool datasets with at least
    750 rows, in neither dev nor the benchmark nor a family either uses, the first 8 in seeded
    order."""
    taken = set(drawn)
    used = {f for did in taken if (f := family_of(did)) is not None}
    pool = [d.did for d in datasets if d.rows <= MAX_ROWS and d.features <= MAX_FEATURES
            and d.rows >= VALIDATION_MIN_ROWS and d.did not in taken
            and family_of(d.did) not in used]  # fmt: skip
    chosen = seeded_order(pool, "validation", seed)[:N_VALIDATION]
    if len(chosen) != N_VALIDATION:
        raise ValueError(f"only {len(chosen)} validation datasets")
    return sorted(chosen)
