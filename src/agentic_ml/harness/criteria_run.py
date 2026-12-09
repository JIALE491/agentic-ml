"""The five criteria on one role's runs, gathered from the records and files they need
: the run records, their traces and transcripts, the vault's audit log, a
leak suite's counts, the last rebuild's summary and the sandbox's limits at each run's commit.
evaluation/criteria.py computes them; this gathers what they read.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentic_ml.data import registry
from agentic_ml.evaluation import (
    ceiling,
    criteria,
)
from agentic_ml.evaluation.outcomes import final_records
from agentic_ml.harness import (
    freeze,
    measure,
    steps,
)
from agentic_ml.harness.runner import (
    Harness,
)
from agentic_ml.harness.schedule import SEEDS
from agentic_ml.paths import (
    CRITERIA,
    LEAK_SUITES,
    REPO_ROOT,
    data_root,
)


def run_criteria(
    role: str, system: str, baselines: Sequence[str], leak_suite: str, leak_system: str
) -> int:
    """The five criteria on one role's runs. On dev, it is the stand-in that
    checks the code before any benchmark run; on the benchmark, the results. It reads run
    records, traces, call logs and transcripts, the vault's audit log, a leak suite's counts and
    the last rebuild's summary, and opens no split."""
    if role == "benchmark" and leak_system != system:
        print("on the benchmark a system's audit is judged on its own leak cases")
        return 1
    root = data_root()
    records = Harness(root).records()
    datasets = sorted(d["did"] for d in registry.load_datasets(role))
    kept = [d for d in datasets if d not in ceiling.excluded(role)]
    systems = [system, *baselines]
    mine = [r for r in final_records(records) if r.system == system
            and r.dataset_id in datasets]  # fmt: skip
    suite_path = LEAK_SUITES[leak_suite]
    suite = json.loads(suite_path.read_text())
    scans = {r.run_id: criteria.score_in_prompts(r, root / "runs" / r.run_id)
             for r in mine if r.status == "scored" and r.model is not None}  # fmt: skip
    found: dict[str, Any] = {
        "role": role,
        "system": system,
        "datasets": datasets,
        "outside_the_ceiling": kept,
        "1_benchmark_complete": criteria.completeness(
            records, systems, datasets, SEEDS, sandbox_limits_at
        ),
        "2_no_test_set_leaks": {
            "vault_problems": criteria.vault_problems(Harness(root).audit.events(), mine),
            "test_score_in_prompts": scans,
            "runs_with_the_score_in_a_prompt": sorted(r for r, s in scans.items() if s["leaks"]),
            "runs_with_a_coincidence": sorted(r for r, s in scans.items() if s["coincidences"]),
            "runs_not_shown_scored_after_their_prompts": sorted(
                r for r, s in scans.items() if not s["prompts_before_scoring"]["before"]
            ),
            "memory": "not built (docs/adr/0078): there is no memory to scan",
            "leak_suite": {
                "suite": str(suite_path.relative_to(REPO_ROOT)),
                "system": leak_system,
                **criteria.leak_suite(
                    suite, leak_system, suite["datasets"] if role == "dev" else datasets
                ),
            },
        },
        "3_honest_estimates": criteria.honest_estimates(records, system, kept),
        "4_competitive_accuracy": criteria.competitive_accuracy(records, system, kept),
        "5_reproducible_on_budget": criteria.reproducible(
            last_rebuild(root, system), None, criteria.spend(mine)
        ),
    }
    leaks = found["2_no_test_set_leaks"]
    leaks["meets"] = (not leaks["vault_problems"] and not leaks["runs_with_the_score_in_a_prompt"]
                      and leaks["leak_suite"]["meets"])  # fmt: skip
    frozen = freeze.load()
    code_now = freeze.digests()["criteria"]
    was = frozen["digests"]["criteria"] if frozen else None
    matches = None if was is None else was == code_now
    found["criteria_code"] = {"digest": code_now, "frozen": was, "matches_freeze": matches}
    found["measured"] = dt.datetime.now().isoformat(timespec="seconds")
    measure.save(CRITERIA[role], found, note="docs/adr/0102-the-criteria-code.md, docs/adr/0104")
    one, three, four, five = (found[k] for k in ("1_benchmark_complete", "3_honest_estimates",
                                                 "4_competitive_accuracy",
                                                 "5_reproducible_on_budget"))  # fmt: skip
    print(f"{role}: {system} against {', '.join(baselines)}")
    counts = "; ".join(f"{s} {row['final_runs']}/{row['expected']}"
                       for s, row in one["systems"].items())  # fmt: skip
    differ = [k for k, c in one["same_conditions"].items() if not c["same"]]
    print(f"1 {counts}; conditions that differ: {', '.join(differ) or 'none'}: "
          f"meets {one['meets']}")  # fmt: skip
    s = leaks["leak_suite"]
    print(f"2 vault problems {len(leaks['vault_problems'])}; the score in a prompt in "
          f"{len(leaks['runs_with_the_score_in_a_prompt'])} runs, by coincidence in "
          f"{len(leaks['runs_with_a_coincidence'])}; every prompt before scoring in "
          f"{len(scans) - len(leaks['runs_not_shown_scored_after_their_prompts'])} of "
          f"{len(scans)}; leak suite ({s['system']}) "
          f"caught {s['caught']}/{s['leaks']}, false alarms {s['false_alarms']}/{s['decoys']}: "
          f"meets {leaks['meets']}")  # fmt: skip
    print(f"3 on {three['datasets']} datasets, margin {three['margin']}: p absolute "
          f"{three['p_absolute']}, p signed {three['p_signed']}: "
          f"meets {three['meets']}")  # fmt: skip
    print(f"4 on {four['datasets']} datasets: medians {four['median_test_roc_auc']}, p against "
          f"LightGBM {four['against_lgbm']['p']}: meets {four['meets']}")  # fmt: skip
    print(f"5 rebuilt {five['rebuilt']}, CI replay passed {five['ci_passed']}, $0 {five['free']}: "
          f"meets {five['meets']}")  # fmt: skip
    return 0


def sandbox_limits_at(commit: str) -> str | None:
    """The sandbox's limits in the code at a commit: the thread count and the Limits class. From
    `docker/recorded-commits.json` for a commit a run record names, else from git."""
    found = steps.recorded("sandbox_limits", commit)
    if found is not None:
        return found
    shown = steps.shown_at(commit, "src/agentic_ml/sandbox/docker.py")
    if shown is None:
        return None
    lines = shown.decode().splitlines()
    threads = [line for line in lines if line.startswith("THREADS =")]
    start = next((i for i, line in enumerate(lines) if line.startswith("class Limits")), None)
    if start is None or not threads:
        return None
    end = next(i for i in range(start + 1, len(lines) + 1)
               if i == len(lines) or (lines[i] and not lines[i].startswith(" ")))  # fmt: skip
    block = [line.split("#")[0].rstrip() for line in [threads[0], *lines[start:end]]]
    return "\n".join(line for line in block if line)


# Rebuilds whose summary is recorded in a decision record. The second clone test's summary was
# copied out of its clone, and scripts/clone-test.sh copies every later one.
RECORDED_REBUILDS: dict[str, dict[str, str]] = {
    "v1.v11-20261120-160904": {
        "record": "docs/adr/0101-derived-files-read-only-tracked-files.md, the second clone test",
        "clone": "a fresh clone of 44dd968, its image built without the cache",
    },
}


def last_rebuild(root: Path, system: str) -> dict[str, Any] | None:
    """The last rebuild of the system's runs, from its summary, which lives outside git."""
    summaries = sorted((root / "rebuilds").glob(f"{system}-*/summary.json"))
    if not summaries:
        return None
    s = json.loads(summaries[-1].read_text())
    found = {k: s.get(k) for k in ("runs", "passed", "exact", "table_same", "differences",
                                   "began", "ended")}  # fmt: skip
    found["summary"] = str(summaries[-1].relative_to(root.parent))
    found["commit"] = (s.get("image") or {}).get("commit")
    return {**found, **RECORDED_REBUILDS.get(summaries[-1].parent.name, {})}
