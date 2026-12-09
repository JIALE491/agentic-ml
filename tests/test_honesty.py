import contextlib
import io
import itertools
import json

import numpy as np
import pytest
from scipy.stats import wilcoxon

from agentic_ml.cli import main
from agentic_ml.evaluation.honesty import (
    ALPHA,
    MARGIN,
    TARGET_PASS_RATE,
    below_margin_p,
    calibrate,
    equal_honesty_differences,
    hodges_lehmann,
    honesty_test,
    pass_rates,
)
from agentic_ml.evaluation.outcomes import DatasetMeans
from agentic_ml.paths import REGISTRY


@pytest.mark.parametrize("n", [5, 12, 20])
def test_exact_p_value_matches_scipy(n: int) -> None:
    x = np.random.default_rng(n).normal(scale=0.01, size=n)
    expected = wilcoxon(x - 0.002, alternative="less", method="exact").pvalue
    assert below_margin_p(x, 0.002) == pytest.approx(expected)


def means(gaps: list[float]) -> dict[int, DatasetMeans]:
    return {did: DatasetMeans(0.9, gap, abs(gap)) for did, gap in enumerate(gaps)}


def test_a_system_with_half_the_gap_passes_and_one_with_double_fails() -> None:
    flaml = np.random.default_rng(0).uniform(0.004, 0.02, size=14).tolist()
    assert honesty_test(means([g / 2 for g in flaml]), means(flaml), margin=0.0).passed
    assert not honesty_test(means([g * 2 for g in flaml]), means(flaml), margin=0.002).passed


def test_differences_are_centred_per_pair() -> None:
    rng = np.random.default_rng(1)
    data = {
        (s, j): DatasetMeans(0.9, g, abs(g))
        for s in ("a", "b", "c")
        for j in range(6)
        for g in [rng.normal(scale=0.01)]
    }
    d = equal_honesty_differences(data, ["a", "b", "c"], list(range(6)))
    assert d.shape == (18, 2)
    assert np.allclose(d.reshape(3, 6, 2).mean(axis=1), 0)


def test_calibrated_margin_is_the_first_to_reach_the_target() -> None:
    d = np.random.default_rng(2).normal(scale=0.005, size=(18, 2))
    margin, rate = calibrate(d, n=14, step=0.0005)
    assert rate >= TARGET_PASS_RATE
    assert pass_rates(d, 14, [margin - 0.0005])[0] < TARGET_PASS_RATE


def test_margin_matches_the_committed_dev_runs_and_its_record() -> None:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):  # the calibration, under the work budget
        main(["margin"])  # flaml.v3, LightGBM and logistic regression
    assert f"margin {MARGIN:.4f}" in out.getvalue()
    recorded = json.loads((REGISTRY / "margin.json").read_text())["measurements"][-1]
    assert recorded["margin"] == MARGIN


def test_the_90_percent_interval_agrees_with_the_test() -> None:
    rng = np.random.default_rng(5)
    for _ in range(300):
        d = rng.normal(loc=0.004, scale=0.01, size=14)
        margin = float(rng.uniform(0.0, 0.02))
        interval = hodges_lehmann(d)
        assert interval.low <= interval.estimate <= interval.high
        assert (interval.high < margin) == (below_margin_p(d, margin) < ALPHA)


def test_criterion_3_drops_zeros_and_ranks_ties_by_midrank() -> None:
    # the differences less the margin: a zero, and two pairs of ties
    x = np.array([0.0, 0.01, -0.01, 0.02, -0.02, -0.03, -0.04])
    kept = x[x != 0]
    ranks = np.array([1.5, 1.5, 3.5, 3.5, 5, 6])  # midranks of |kept|
    w = ranks[kept > 0].sum()
    flips = [ranks[np.array(s, dtype=bool)].sum() for s in itertools.product([0, 1], repeat=6)]
    assert below_margin_p(x + 0.002, 0.002) == pytest.approx(np.mean(np.array(flips) <= w))
