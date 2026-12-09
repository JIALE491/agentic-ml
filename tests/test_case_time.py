from agentic_ml.evaluation import case_time


def case(laptop: float, container: float) -> dict[str, float]:
    return {"laptop_seconds": laptop, "wall_seconds": container}


def test_with_40_minute_runs_the_pairs_get_72_hours_and_a_case_may_take_21_6_minutes() -> None:
    assert case_time.pair_seconds(40 * 60) == 72 * 3600
    assert case_time.limit_seconds(40 * 60) == 21.6 * 60
    assert case_time.pair_seconds(40 * 60) / (90 * case_time.CASES_PER_PAIR) == 12 * 60  # 90 pairs


def test_longer_runs_leave_the_pairs_less_time() -> None:
    assert case_time.limit_seconds(60 * 60) < case_time.limit_seconds(40 * 60)


def test_gate_runs_count_to_their_commit_plus_the_cases_time_outside_its_container() -> None:
    verdict = case_time.estimate(case(330, 300), [(270.0, 2000.0), (None, 2400.0)])
    assert verdict["case_seconds"] == [330, 300, 2430]  # 30 s outside; no commit counts whole
    assert verdict["mean_case_seconds"] == 1020
    assert verdict["run_seconds"] == 30 + 2200  # v2's runs, taken as long as the gate runs
    assert not verdict["too_slow"]


def test_a_mean_over_the_limit_is_too_slow() -> None:
    run = 40 * 60
    limit = case_time.limit_seconds(run)
    at = case_time.estimate(case(limit, limit - 30), [(limit - 30, run - 30)])
    assert not at["too_slow"]
    assert at["pairs_that_fit"] == case_time.MIN_PAIRS
    over = case_time.estimate(case(limit + 10, limit - 20), [(limit - 20, run - 30)])
    assert over["too_slow"]
