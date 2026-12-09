"""Each benchmark week's runs follow a fixed order."""

import itertools
from collections import Counter
from typing import Any

import pytest

from agentic_ml.data import registry
from agentic_ml.harness.schedule import SEEDS, WEEKS, NotBuilt, by_size, plan
from agentic_ml.harness.versions import ABLATIONS


def benchmark() -> list[dict[str, Any]]:
    return registry.load_datasets("benchmark")


def test_week_6_runs_every_system_on_every_dataset_and_seed_once() -> None:
    runs = plan(6, benchmark(), list(ABLATIONS))
    keys = [(r.system, r.dataset, r.seed) for r in runs]
    assert len(keys) == len(set(keys)) == len(WEEKS[6]) * len(benchmark()) * len(SEEDS)


def test_seed_by_seed_and_the_largest_datasets_first() -> None:
    runs = plan(6, benchmark(), list(ABLATIONS))
    assert [r.seed for r in runs] == sorted(r.seed for r in runs)
    order = by_size(benchmark())
    for seed in SEEDS:
        seen = list(dict.fromkeys(r.dataset for r in runs if r.seed == seed))
        assert seen == order
    sizes = {d["did"]: d["rows"] * d["features"] for d in benchmark()}
    assert [sizes[d] for d in order] == sorted(sizes.values(), reverse=True)
    names = {d["did"]: d["name"] for d in benchmark()}
    assert [names[d] for d in order[:2]] == ["bank-marketing", "adult"]


def test_the_systems_rotate_so_each_goes_first_as_often() -> None:
    runs = plan(6, benchmark(), list(ABLATIONS))
    firsts = []
    for seed in SEEDS:
        for did in by_size(benchmark()):
            block = [r.system for r in runs if (r.seed, r.dataset) == (seed, did)]
            assert sorted(block) == sorted(WEEKS[6])
            firsts.append(block[0])
    assert all(a != b for a, b in itertools.pairwise(firsts))
    counts = Counter(firsts).values()
    assert max(counts) - min(counts) <= 1


def test_v1_never_runs_twice_in_a_row_in_week_6() -> None:
    runs = plan(6, benchmark(), list(ABLATIONS))
    systems = [r.system for r in runs]
    assert all(not (a == b == "v1") for a, b in itertools.pairwise(systems))


def test_week_8_is_the_no_llm_baseline_and_the_feedback_ablation() -> None:
    """Memory was dropped, and its ablation with it."""
    runs = plan(8, benchmark(), list(ABLATIONS))
    assert {(r.system, r.ablation) for r in runs} == {("v1", "no-feedback"), ("nollm", None)}
    assert len(runs) == 2 * 3 * len(benchmark())


def test_a_week_naming_a_switch_not_built_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(WEEKS, 8, ("nollm", "v1:no-memory"))
    with pytest.raises(NotBuilt, match="no-memory"):
        plan(8, benchmark(), list(ABLATIONS))


def test_week_11_is_v2s_pass_in_v2s_checkout() -> None:
    runs = plan(11, benchmark(), list(ABLATIONS))
    assert {r.system for r in runs} == {"v2"} and len(runs) == len(benchmark()) * len(SEEDS)
