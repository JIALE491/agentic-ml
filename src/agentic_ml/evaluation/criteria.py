"""The five success criteria, computed from the run records (docs/rules.md, docs/adr/0102).

The same code computes them on the benchmark and, as a stand-in written before any benchmark
run, on dev. Each choice the rules left open was settled before any benchmark run, and the code
computes only that reading (docs/adr/0104).
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation import honesty, test_reads
from agentic_ml.evaluation.outcomes import DatasetMeans, dataset_means, final_records, outcomes

ALPHA = 0.05
ACCURACY_TOLERANCE = 0.02  # criterion 4: the median at least FLAML's less 0.02
FLAML, LGBM = "flaml.v3", "lgbm"
# criterion 2's leak suite: each kind once as a leak and once as a decoy on every dataset
KINDS = 5
CATCH, FALSE_ALARMS = 0.80, 0.10  # at least 80% caught; false alarms at most 10% of decoys
# criterion 2's prompt scan: the test score at 4, 5 and 6 decimals, rounded or cut, and in full
SCORE_DECIMALS = (4, 5, 6)
NUMBER = re.compile(r"(?<![\d.])\d+\.\d+(?![\d.])")
SCANNED = ("train/trace.jsonl", "agent/calls.jsonl", "agent/transcript.json")
RECIPE = ("base", "lockfile", "libgomp1")  # the image's parts that set what the code computes


# Criterion 1: every system ran every dataset and seed, on the same splits, budget and limits


def completeness(
    records: Iterable[RunRecord], systems: Sequence[str], datasets: Sequence[int],
    seeds: Sequence[int], limits_at: Callable[[str], str | None],
) -> dict[str, Any]:  # fmt: skip
    """Each system's final runs against every dataset and seed, and whether every final run of
    every system ran under the same cutoff, work budget, image and sandbox limits. `limits_at`
    gives the sandbox limits in the code at a commit, or None if it can't be read."""
    records = list(records)
    final = {(r.system, r.dataset_id, r.seed): r for r in final_records(records)}
    rows: dict[str, Any] = {}
    every: list[RunRecord] = []
    for system in systems:
        missing = [[d, s] for d in datasets for s in seeds if (system, d, s) not in final]
        mine = [final[(system, d, s)] for d in datasets for s in seeds if (system, d, s) in final]
        every += mine
        rows[system] = {
            "final_runs": len(mine),
            "expected": len(datasets) * len(seeds),
            "missing": missing,
            "failed": sum(r.status == "failed" for r in mine),
            "harness_reruns": sum(
                r.status == "harness_failed"
                for r in records
                if r.system == system and r.dataset_id in datasets
            ),
        }
    same = _same_conditions(every, limits_at)
    complete = all(not row["missing"] for row in rows.values())
    return {"systems": rows, "same_conditions": same,
            "meets": complete and all(c["same"] for c in same.values())}  # fmt: skip


def _same_conditions(
    runs: Sequence[RunRecord], limits_at: Callable[[str], str | None]
) -> dict[str, dict[str, Any]]:
    """Each condition's values across the runs: one value, recorded by every run it applies to,
    or the condition isn't met. The splits are the same by construction: a run starts only
    after its dataset's sealed split matches the committed manifest."""

    def one(values: Iterable[Any]) -> dict[str, Any]:
        found = sorted({json.dumps(v, sort_keys=True) for v in values})
        return {"values": [json.loads(v) for v in found],
                "same": len(found) == 1 and "null" not in found}  # fmt: skip

    recipes = [r.image_recipe or {} for r in runs]
    commits = sorted({(r.git_commit or "").removesuffix("-dirty") for r in runs})
    limits = {c: (limits_at(c) if c else None) for c in commits}
    return {
        "cutoff_seconds": one(r.budget_seconds for r in runs),
        "configurations": one(
            r.work.get("configurations") if r.work else None for r in runs if r.work is not None
        ),
        "model_calls": one((r.work or {}).get("model_calls") for r in runs if r.model),
        "image": one({k: rec.get(k) for k in RECIPE} if rec else None for rec in recipes),
        "sandbox_limits": one(limits[(r.git_commit or "").removesuffix("-dirty")] for r in runs),
    }


# Criterion 2: no test-set leaks


def vault_problems(events: Sequence[Mapping[str, Any]], runs: Sequence[RunRecord]) -> list[str]:
    """The test-set accesses of these runs that aren't one scored run's single submission."""
    ids = {r.run_id for r in runs}
    mine = [dict(e) for e in events if e.get("run_id") in ids]
    return test_reads.problems(mine, {r.run_id for r in runs if r.status == "scored"})


def score_forms(score: float) -> set[str]:
    """The test score as a prompt could hold it: at 4, 5 and 6 decimals, rounded or cut off,
    and in full if that has more decimals. A score of 1.0 in full is any 1.0 in a trace."""
    full = repr(score)
    forms = {full} if len(full.partition(".")[2]) > max(SCORE_DECIMALS) else set()
    for decimals in SCORE_DECIMALS:
        forms.add(f"{score:.{decimals}f}")
        forms.add(f"{math.floor(score * 10**decimals) / 10**decimals:.{decimals}f}")
    return forms


def prompts_before_scoring(record: RunRecord, run_dir: Path) -> dict[str, Any]:
    """Whether the run's record shows every prompt it sent came before its test score existed.
    The agent loop runs inside the training stage, and the harness logs the agent's end and the
    training container's exit only once the loop has returned; it then locks the estimate, and
    only after that starts scoring. So the steps must come in that order, and the call log must
    hold exactly the model calls the training stage counted."""
    steps = record.steps

    def at(words: str) -> int | None:
        return next((i for i, step in enumerate(steps) if words in step), None)

    order = [at("the agent ended"), at("training container exited"), at("estimate locked"),
             at("scoring container launched"), at("scored")]  # fmt: skip
    calls = run_dir / "agent" / "calls.jsonl"
    logged = len(calls.read_text().splitlines()) if calls.is_file() else None
    seen = [i for i in order if i is not None]
    times = [steps[i].split(" ", 1)[0] for i in seen]
    found = {
        "steps_in_order": len(seen) == len(order)
        and seen == sorted(seen)
        and times == sorted(times),
        "calls_logged": logged,
        "calls_counted": record.model_calls,
    }
    found["before"] = found["steps_in_order"] and logged == record.model_calls
    return found


def score_in_prompts(record: RunRecord, run_dir: Path) -> dict[str, Any]:
    """Where the run's own test score appears, as a whole number, in the tool trace (every tool
    result the prompts carried), the call log (every reply) and the transcript (the prompts
    themselves). A missing one is an error: the scan can't say the score is absent. A match is a
    leak only if a prompt could have been sent after the score existed; when the record shows
    every prompt came first, a match is a coincidence, listed but not a leak (docs/adr/0104)."""
    assert record.score is not None
    files = [run_dir / name for name in SCANNED]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: the scan can't say the score is absent")
    forms = score_forms(record.score)
    # whole numbers only: "0.9602" inside 0.9602771799 is another number, not the score
    hits = {p.name: sorted(forms & set(NUMBER.findall(p.read_text()))) for p in files}
    hits = {name: found for name, found in hits.items() if found}
    timing = prompts_before_scoring(record, run_dir)
    return {"read": [p.name for p in files], "hits": hits, "prompts_before_scoring": timing,
            "leaks": [] if timing["before"] else sorted(hits),
            "coincidences": sorted(hits) if timing["before"] else []}  # fmt: skip


def leak_suite(suite: Mapping[str, Any], system: str, datasets: Sequence[int]) -> dict[str, Any]:
    """The suite's counts for the system, judged here: it must hold one leak and one decoy of
    each kind on every one of `datasets`, catch at least 80% of the leaks, and flag no more
    than 10% as many real columns and decoys as there are decoys. An unfinished case counts
    against the system, as `agentic-ml leak-suite` scores it."""
    if system not in suite["systems"]:
        raise KeyError(f"the leak suite has no cases for {system}")
    row = suite["systems"][system]
    expected = KINDS * len(datasets)
    whole = sorted(suite["datasets"]) == sorted(datasets) and row["leaks"] == row["decoys"] == (
        expected
    )
    caught = row["caught"] >= CATCH * row["leaks"]
    few_alarms = row["false_alarms"] <= FALSE_ALARMS * row["decoys"]
    return {"leaks": row["leaks"], "caught": row["caught"], "decoys": row["decoys"],
            "false_alarms": row["false_alarms"], "unfinished": row["unfinished"],
            "expected_each": expected, "whole_suite": whole, "enough_caught": caught,
            "few_enough_false_alarms": few_alarms,
            "meets": whole and caught and few_alarms}  # fmt: skip


# Criteria 3 and 4 run on the datasets outside the ceiling (docs/adr/0012)


def _means(
    records: Iterable[RunRecord], systems: Sequence[str], datasets: Sequence[int]
) -> dict[str, dict[int, DatasetMeans]]:
    means = dataset_means(outcomes(r for r in records if r.dataset_id in datasets))
    found: dict[str, dict[int, DatasetMeans]] = {}
    for system in systems:
        mine = {d: means[(system, d)] for d in datasets if (system, d) in means}
        if set(mine) != set(datasets):
            raise ValueError(f"{system} has no final run on {sorted(set(datasets) - set(mine))}")
        found[system] = mine
    return found


def honest_estimates(
    records: Iterable[RunRecord], system: str, datasets: Sequence[int]
) -> dict[str, Any]:
    """Criterion 3: ADR 0011's test against FLAML, with ADR 0017's intervals."""
    means = _means(records, (system, FLAML), datasets)
    test = honesty.honesty_test(means[system], means[FLAML])
    return {
        "datasets": len(datasets),
        "margin": honesty.MARGIN,
        "p_absolute": round(test.p_abs, 4),
        "p_signed": round(test.p_signed, 4),
        "absolute_difference": _interval(test.abs_diff),
        "signed_difference": _interval(test.signed_diff),
        "meets": test.passed,
    }


def _interval(i: honesty.Interval) -> dict[str, float]:
    return {"median": round(i.estimate, 4), "low_90": round(i.low, 4), "high_90": round(i.high, 4)}


def signed_rank_p(differences: Sequence[float]) -> dict[str, Any]:
    """The exact one-sided signed-rank p-value that the differences sit above zero: a zero
    dropped, ties at their midrank, from all 2^n sign flips (docs/adr/0104)."""
    test = honesty.signed_rank(differences)
    return {"n": test["n"], "w_plus": test["w_plus"], "p": round(float(test["above"]), 4),
            "zeros": test["zeros"], "ties": test["ties"]}  # fmt: skip


def competitive_accuracy(
    records: Iterable[RunRecord], system: str, datasets: Sequence[int]
) -> dict[str, Any]:
    """Criterion 4. Each dataset's score is its 3 seeds' mean, a failed run at 0.5. The system's
    median over the datasets must be at least FLAML's less 0.02, and the system better than
    default LightGBM by the one-sided signed-rank test on the same means, p < 0.05."""
    means = _means(records, (system, FLAML, LGBM), datasets)
    mine = [means[system][d].score for d in datasets]
    flaml = [means[FLAML][d].score for d in datasets]
    lgbm = [means[LGBM][d].score for d in datasets]
    to_flaml = statistics.median(mine) - statistics.median(flaml)
    to_lgbm = [a - b for a, b in zip(mine, lgbm, strict=True)]
    test = signed_rank_p(to_lgbm)
    near_flaml = to_flaml >= -ACCURACY_TOLERANCE
    return {
        "datasets": len(datasets),
        "median_test_roc_auc": {
            system: round(statistics.median(mine), 4),
            FLAML: round(statistics.median(flaml), 4),
            LGBM: round(statistics.median(lgbm), 4),
        },
        "median_less_flamls": round(to_flaml, 4),
        "within_flaml": near_flaml,
        "median_difference_to_lgbm": round(statistics.median(to_lgbm), 4),
        "against_lgbm": test,
        "better_than_lgbm": test["p"] < ALPHA,
        "meets": near_flaml and test["p"] < ALPHA,
    }


# Criterion 5: reproducible on budget


def spend(runs: Sequence[RunRecord]) -> dict[str, Any]:
    """API spend: $0 if every agent run's model was served by Ollama on the laptop. A run with a
    model and no Ollama version can't be counted as $0, so it is listed."""
    agent_runs = [r for r in runs if r.model is not None]
    unknown = sorted(r.run_id for r in agent_runs if r.ollama_version is None)
    return {"agent_runs": len(agent_runs), "not_local": unknown,
            "spend_usd": 0.0 if not unknown else None}  # fmt: skip


def reproducible(rebuild: Mapping[str, Any] | None, ci_replay: Mapping[str, Any] | None,
                 money: Mapping[str, Any]) -> dict[str, Any]:  # fmt: skip
    """Criterion 5: the last rebuild replayed every run and remade the same files, the CI
    replay at the release passed, and the spend is $0. Until the CI replay has run, it isn't
    met (docs/adr/0104)."""
    rebuilt = (
        rebuild is not None
        and rebuild.get("passed") == rebuild.get("runs")
        and bool(rebuild.get("table_same"))
    )
    ci = ci_replay is not None and bool(ci_replay.get("passed"))
    free = money["spend_usd"] == 0.0
    return {"rebuild": rebuild or "not run", "rebuilt": rebuilt,
            "ci_replay": ci_replay or "not run: anything on GitHub waits until the project is "
            "complete", "ci_passed": ci, "spend": dict(money), "free": free,
            "meets": rebuilt and ci and free}  # fmt: skip
