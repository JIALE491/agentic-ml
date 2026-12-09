"""The five criteria's code, on made-up runs."""

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation import criteria


def run(system: str, did: int, seed: int, score: float, estimate: float | None = None,
        failed: bool = False) -> RunRecord:  # fmt: skip
    r = RunRecord(run_id=f"{system}-{did}-s{seed}-a1", system=system, dataset_id=did,
                  role="dev", seed=seed, budget_seconds=7200, work={"configurations": 200},
                  started=f"2026-11-17T00:00:{seed:02d}+00:00")  # fmt: skip
    r.lock_estimate(score if estimate is None else estimate)
    if failed:
        r.status = "failed"
        r.failure = "crashed"
    else:
        r.record_score(score)
    return r


@pytest.mark.parametrize("seed", range(20))
def test_the_one_sided_p_value_is_scipys_exact_wilcoxon(seed: int) -> None:
    d = np.random.default_rng(seed).normal(0.004, 0.01, size=14)
    mine = criteria.signed_rank_p(d)["p"]
    theirs = stats.wilcoxon(d, alternative="greater", method="exact").pvalue
    assert mine == pytest.approx(theirs, abs=1e-4)


def test_six_better_datasets_give_the_smallest_p_value_six_can_give() -> None:
    assert criteria.signed_rank_p([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])["p"] == round(1 / 64, 4)


def test_a_zero_difference_is_dropped() -> None:
    found = criteria.signed_rank_p([0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
    assert (found["n"], found["zeros"], found["p"]) == (5, 1, round(1 / 32, 4))


def test_ties_take_their_midrank_and_the_p_value_counts_every_sign_flip() -> None:
    d = [0.01, 0.01, 0.02, -0.02, 0.04, 0.05, -0.01]
    found = criteria.signed_rank_p(d)
    # |d| ranked: three 0.01s share ranks 1-3 (midrank 2), two 0.02s share 4-5 (4.5)
    ranks = [2, 2, 4.5, 4.5, 6, 7, 2]
    w = sum(r for r, x in zip(ranks, d, strict=True) if x > 0)
    flips = [sum(r for r, s in zip(ranks, signs, strict=True) if s)
             for signs in itertools.product([0, 1], repeat=len(d))]  # fmt: skip
    assert found["w_plus"] == w and found["ties"] == 3
    assert found["p"] == round(sum(f >= w for f in flips) / len(flips), 4)


def test_criterion_4_compares_the_medians_and_only_a_shortfall_counts() -> None:
    # the same scores as FLAML's, on other datasets: the medians agree, so it is within 0.02,
    # though the median of the per-dataset differences is 0.025 below
    mine = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    flaml = [0.65, 0.70, 0.60, 0.75, 0.85, 0.80]
    records = []
    for d in range(6):
        records += [run("v1.v11", d, 0, mine[d]), run("flaml.v3", d, 0, flaml[d]),
                    run("lgbm", d, 0, mine[d] - 0.01 * (d + 1))]  # fmt: skip
    found = criteria.competitive_accuracy(records, "v1.v11", list(range(6)))
    assert found["median_less_flamls"] == 0.0 and found["within_flaml"]
    assert found["against_lgbm"]["p"] == round(1 / 64, 4) and found["meets"]
    # 0.05 above FLAML's median passes; 0.03 below it doesn't
    for shift, within in ((0.05, True), (-0.03, False)):
        moved = [run("v1.v11", d, 0, mine[d] + shift) for d in range(6)]
        moved += [r for r in records if r.system != "v1.v11"]
        assert criteria.competitive_accuracy(moved, "v1.v11", list(range(6)))["within_flaml"] is (
            within
        )


def test_a_failed_run_scores_a_half_in_criterion_4() -> None:
    records = []
    for d in range(6):
        records += [run("v1.v11", d, 0, 0.9, failed=d == 0), run("flaml.v3", d, 0, 0.9),
                    run("lgbm", d, 0, 0.85)]  # fmt: skip
    found = criteria.competitive_accuracy(records, "v1.v11", list(range(6)))
    assert found["median_difference_to_lgbm"] == 0.05
    assert found["against_lgbm"]["w_plus"] == 21 - 6


def test_criterion_1_lists_every_missing_run_and_a_missing_dataset_stops_3_and_4() -> None:
    records = [run("v1.v11", 1, s, 0.9) for s in (0, 1, 2)] + [run("v1.v11", 2, 0, 0.9)]
    records += [run("lgbm", d, s, 0.8) for d in (1, 2) for s in (0, 1, 2)]
    found = criteria.completeness(records, ["v1.v11", "lgbm"], [1, 2], [0, 1, 2], limits)
    assert found["systems"]["v1.v11"]["missing"] == [[2, 1], [2, 2]]
    assert found["systems"]["lgbm"]["final_runs"] == 6 and not found["meets"]
    with pytest.raises(ValueError, match="no final run"):
        criteria.competitive_accuracy(records, "v1.v11", [1, 2])


def limits(commit: str) -> str | None:
    return "THREADS = 4" if commit == "c1" else None


def complete(**changes: object) -> list[RunRecord]:
    records = []
    for system in ("v1.v11", "lgbm"):
        for s in (0, 1, 2):
            r = run(system, 1, s, 0.9)
            r.git_commit, r.image_recipe = "c1", {"base": "b", "lockfile": "l", "libgomp1": "g"}
            if system == "lgbm":
                r.work = None
            else:
                r.model = "lfm3:1.7b"
                r.work = {"configurations": 200, "model_calls": 100}
            records.append(r)
    for field, value in changes.items():
        setattr(records[-1], field, value)  # the last LightGBM run
    return records


def test_criterion_1_needs_the_same_cutoff_work_image_and_limits_in_every_run() -> None:
    args = (["v1.v11", "lgbm"], [1], [0, 1, 2], limits)
    assert criteria.completeness(complete(), *args)["meets"]
    for change, condition in (({"budget_seconds": 900}, "cutoff_seconds"),
                              ({"image_recipe": None}, "image"),
                              ({"git_commit": "c2"}, "sandbox_limits"),
                              ({"work": {"configurations": 100}}, "configurations")):  # fmt: skip
        found = criteria.completeness(complete(**change), *args)
        assert not found["meets"] and not found["same_conditions"][condition]["same"], change


def test_criterion_3_runs_adr_0011s_test() -> None:
    records = []
    for d in range(14):
        records += [run("v1.v11", d, 0, 0.90, 0.901), run("flaml.v3", d, 0, 0.90, 0.903)]
    found = criteria.honest_estimates(records, "v1.v11", list(range(14)))
    assert found["meets"] and found["absolute_difference"]["median"] == -0.002


STEPS = ["t1 training container launched", "t2 model loaded in 4.1 s; the agent ended: finished",
         "t2 training container exited: code 0, 9 s", "t2 estimate locked",
         "t3 scoring container launched with the test features", "t3 scored"]  # fmt: skip


def scanned(tmp_path: Path, calls: str, steps: list[str]) -> dict:
    record = run("v1.v11", 1, 0, 0.9601518327933424)
    record.steps, record.model_calls = list(steps), 1
    (tmp_path / "train").mkdir(exist_ok=True)
    (tmp_path / "agent").mkdir(exist_ok=True)
    (tmp_path / "train" / "trace.jsonl").write_text('{"colsample_bytree": 0.9602771799}\n')
    (tmp_path / "agent" / "calls.jsonl").write_text(calls + "\n")
    (tmp_path / "agent" / "transcript.json").write_text('[{"content": "about 0.960"}]\n')
    return criteria.score_in_prompts(record, tmp_path)


def test_the_scan_finds_the_score_only_as_a_whole_number(tmp_path: Path) -> None:
    assert scanned(tmp_path, '{"reply": "cv 0.9603"}', STEPS)["hits"] == {}
    found = scanned(tmp_path, '{"reply": "cv 0.96015"}', STEPS)
    assert found["hits"] == {"calls.jsonl": ["0.96015"]}
    cut = scanned(tmp_path, '{"reply": "cv 0.9601"}', STEPS)  # cut off, not rounded
    assert cut["hits"] == {"calls.jsonl": ["0.9601"]}
    (tmp_path / "agent" / "transcript.json").unlink()
    with pytest.raises(FileNotFoundError, match="can't say the score is absent"):
        criteria.score_in_prompts(run("v1.v11", 1, 0, 0.96), tmp_path)


def test_a_match_in_prompts_sent_before_scoring_is_a_coincidence_not_a_leak(
    tmp_path: Path,
) -> None:
    found = scanned(tmp_path, '{"reply": "cv 0.96015"}', STEPS)
    assert found["prompts_before_scoring"]["before"]
    assert (found["leaks"], found["coincidences"]) == ([], ["calls.jsonl"])
    # scoring logged before the training ended: the record can't show the prompts came first
    late = scanned(tmp_path, '{"reply": "cv 0.96015"}', [*STEPS[3:], *STEPS[:3]])
    assert late["leaks"] == ["calls.jsonl"] and not late["coincidences"]
    # a call log with more replies than the training stage counted
    extra = scanned(tmp_path, '{"reply": "cv 0.96015"}\n{"reply": "x"}', STEPS)
    assert extra["leaks"] == ["calls.jsonl"]


def test_only_these_runs_test_set_accesses_count() -> None:
    mine = run("v1.v11", 1, 0, 0.9)
    events = [{"run_id": mine.run_id, "event": e} for e in
              ("test_features_mounted", "labels_read", "submission_scored")]  # fmt: skip
    events += [{"run_id": "other-1-s0-a1", "event": "labels_read"}]
    assert criteria.vault_problems(events, [mine]) == []
    assert criteria.vault_problems(events[:2], [mine]) == [
        f"{mine.run_id}: scored without submission_scored in the log"
    ]


def test_a_model_run_without_an_ollama_version_isnt_counted_as_free() -> None:
    local, unknown = run("v1.v11", 1, 0, 0.9), run("v1.v11", 2, 0, 0.9)
    local.model = unknown.model = "lfm3:1.7b"
    local.ollama_version = "0.40.15"
    assert criteria.spend([local])["spend_usd"] == 0.0
    assert criteria.spend([local, unknown])["not_local"] == [unknown.run_id]


def test_the_leak_suite_is_judged_on_its_counts_and_must_cover_every_dataset() -> None:
    suite = json.loads(Path("registry/leak-suite.json").read_text())
    found = criteria.leak_suite(suite, "v1.v8", suite["datasets"])
    assert (found["caught"], found["false_alarms"]) == (40, 5)
    assert found["enough_caught"] and not found["few_enough_false_alarms"] and not found["meets"]
    assert not criteria.leak_suite(suite, "v1.v8", list(range(20)))["whole_suite"]
    with pytest.raises(KeyError):
        criteria.leak_suite(suite, "v1.v99", suite["datasets"])


def test_criterion_5_isnt_met_until_the_ci_replay_passes() -> None:
    rebuild = {"runs": 24, "passed": 24, "table_same": True}
    money = {"spend_usd": 0.0}
    assert not criteria.reproducible(rebuild, None, money)["meets"]
    assert criteria.reproducible(rebuild, {"passed": True}, money)["meets"]
    assert not criteria.reproducible({**rebuild, "passed": 23}, {"passed": True}, money)["meets"]


def test_a_perfect_score_isnt_found_in_every_bound_of_1_0() -> None:
    assert criteria.score_forms(1.0) == {"1.0000", "1.00000", "1.000000"}
    assert repr(0.9601518327933424) in criteria.score_forms(0.9601518327933424)
