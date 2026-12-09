import json

import pytest

from agentic_ml.data import registry
from agentic_ml.data.draw import (
    BENCHMARK_MIN_ROWS,
    DEV_MIN_ROWS,
    LARGE_ROWS,
    MAX_FEATURES,
    MAX_ROWS,
    N_BENCHMARK,
    N_DEV,
    draw,
    family_of,
    seeded_order,
)
from agentic_ml.data.openml_api import DatasetMeta


def meta(did: int, rows: int, features: int = 10) -> DatasetMeta:
    return DatasetMeta(
        did=did, name=f"d{did}", rows=rows, features=features, classes=2, minority=rows // 4
    )


@pytest.fixture
def suite() -> list[DatasetMeta]:
    families = [meta(did, 2_000) for did in (14, 16, 18, 22)]
    families += [meta(1049, 1_458), meta(1050, 1_563), meta(1053, 10_885)]
    families += [meta(1063, 522), meta(1067, 2_109), meta(1068, 1_109)]
    large = [meta(did, 45_000) for did in (201, 202, 203, 204)]
    plain = [meta(300 + i, 2_500 + 100 * i) for i in range(20)]
    small = [meta(400 + i, 1_200 + 50 * i) for i in range(10)]
    excluded = [meta(500, 60_000), meta(501, 5_000, features=150), meta(502, 800)]
    return families + large + plain + small + excluded


def test_seeded_order_is_fixed() -> None:
    # Pinned so a change to the hashing scheme cannot slip through unnoticed.
    assert seeded_order([1, 2, 3, 4, 5], "test", 1) == [5, 3, 4, 1, 2]


def test_draw_is_deterministic(suite: list[DatasetMeta]) -> None:
    assert draw(suite) == draw(list(reversed(suite)))


def test_sizes_and_limits(suite: list[DatasetMeta]) -> None:
    result = draw(suite)
    rows = {m.did: m for m in suite}
    assert len(result.benchmark) == N_BENCHMARK
    assert len(result.dev) == N_DEV
    assert not set(result.benchmark) & set(result.dev)
    for did in result.benchmark:
        assert BENCHMARK_MIN_ROWS <= rows[did].rows <= MAX_ROWS
        assert rows[did].features <= MAX_FEATURES
    for did in result.dev:
        assert DEV_MIN_ROWS <= rows[did].rows <= MAX_ROWS


def test_one_large_dataset_is_reserved_for_dev(suite: list[DatasetMeta]) -> None:
    result = draw(suite)
    assert result.large_dev in result.dev
    assert next(m for m in suite if m.did == result.large_dev).rows > LARGE_ROWS


def test_families(suite: list[DatasetMeta]) -> None:
    result = draw(suite)
    benchmark_families = [f for did in result.benchmark if (f := family_of(did))]
    assert len(benchmark_families) == len(set(benchmark_families))
    dev_families = [f for did in result.dev if (f := family_of(did))]
    assert len(dev_families) == len(set(dev_families))
    assert not set(benchmark_families) & set(dev_families)


@pytest.mark.skipif(not registry.DATASETS.exists(), reason="draw not run yet")
def test_committed_draw_reproduces() -> None:
    result = draw(registry.load_snapshot())
    committed = json.loads(registry.DATASETS.read_text())
    assert [d["did"] for d in committed["benchmark"]] == list(result.benchmark)
    assert [d["did"] for d in committed["dev"]] == list(result.dev)
    assert committed["snapshot_sha256"] == registry.snapshot_sha256()


def test_the_validation_set_avoids_dev_the_benchmark_and_their_families() -> None:
    # on the committed snapshot and draw
    from agentic_ml.data import registry
    from agentic_ml.data.draw import family_of, validation

    metas = registry.load_snapshot()
    drawn = [d["did"] for d in registry.load_datasets()]
    chosen = validation(metas, drawn)
    assert (
        chosen
        == validation(metas, drawn)
        == [d["did"] for d in registry.load_datasets("validation")]
    )
    rows = {m.did: m.rows for m in metas}
    assert len(chosen) == 8 and not set(chosen) & set(drawn)
    assert all(rows[did] >= 750 and family_of(did) is None for did in chosen)
