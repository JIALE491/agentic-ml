"""v2's five criteria (docs/adr/0110: criteria 1 to 5 computed for v2 as for v1; docs/adr/0121).

The criteria code is v1's, `evaluation/criteria.py`, frozen with v1. Two of its checks read only
the files a v1 run has, and a v2 run has two more: the auditor's call log, trace and transcript.
This module is v2's version of those two, and calls v1's code for everything else:

- **Every prompt before scoring.** v1's check counts the agent's call log against the record's
  model calls. v2's record counts the auditor's calls too, so here both logs are counted: the
  auditor's and the agent's must hold exactly the record's model calls between them. The steps
  must come in the same order as v1's check asks.
- **The test score in a prompt.** v1's scan reads the agent's trace, call log and transcript.
  Here the auditor's three are read as well.

The auditor's leak suite judges criterion 2's audit, as v1's own suite judges v1's. Every other
part, and every threshold, is v1's.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import registry
from agentic_ml.evaluation import ceiling, criteria
from agentic_ml.evaluation.outcomes import final_records
from agentic_ml.harness import criteria_run, freeze, measure
from agentic_ml.harness.runner import Harness
from agentic_ml.harness.schedule import SEEDS
from agentic_ml.paths import REPO_ROOT, V2_CRITERIA, V2_FREEZE, V2_LEAK_SUITES, data_root

AUDITOR_SCANNED = ("auditor/train/trace.jsonl", "auditor/agent/calls.jsonl",
                   "auditor/agent/transcript.json")  # fmt: skip
LOGS = ("auditor/agent/calls.jsonl", "agent/calls.jsonl")
BASELINES = ("flaml.v3", "lgbm", "logreg")  # as v1's benchmark criteria (registry/criteria.json)


def prompts_before_scoring(record: RunRecord, run_dir: Path) -> dict[str, Any]:
    """v1's check of the steps' order, with both call logs counted against the record's model
    calls: the auditor's, then the agent's, which a v2 run's record counts together."""
    v1s = criteria.prompts_before_scoring(record, run_dir)
    logs = [run_dir / name for name in LOGS]
    counts = [len(p.read_text().splitlines()) if p.is_file() else None for p in logs]
    logged = None if counts[0] is None else counts[0] + (counts[1] or 0)
    found = {"steps_in_order": v1s["steps_in_order"], "calls_logged": logged,
             "auditor_calls_logged": counts[0], "agent_calls_logged": counts[1],
             "calls_counted": record.model_calls}  # fmt: skip
    found["before"] = found["steps_in_order"] and logged == record.model_calls
    return found


def score_in_prompts(record: RunRecord, run_dir: Path) -> dict[str, Any]:
    """v1's scan, over the auditor's files as well as the agent's, judged by v2's prompt check."""
    assert record.score is not None
    files = [run_dir / name for name in (*criteria.SCANNED, *AUDITOR_SCANNED)]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: the scan can't say the score is absent")
    forms = criteria.score_forms(record.score)
    hits = {str(p.relative_to(run_dir)): sorted(forms & set(criteria.NUMBER.findall(p.read_text())))
            for p in files}  # fmt: skip
    hits = {name: found for name, found in hits.items() if found}
    timing = prompts_before_scoring(record, run_dir)
    return {"read": [str(p.relative_to(run_dir)) for p in files], "hits": hits,
            "prompts_before_scoring": timing,
            "leaks": [] if timing["before"] else sorted(hits),
            "coincidences": sorted(hits) if timing["before"] else []}  # fmt: skip


def auditor_suite(role: str) -> dict[str, Any] | None:
    """v2's leak suite of the role, in the form v1's criteria code reads, or None if not run."""
    path = V2_LEAK_SUITES[role]
    if not path.is_file():
        return None
    found = json.loads(path.read_text())
    return {"path": str(path.relative_to(REPO_ROOT)), "datasets": found["datasets"],
            "systems": {"v2": found["result"]}}  # fmt: skip


def run(role: str, system: str = "v2", baselines: Sequence[str] = BASELINES) -> int:
    """The five criteria for v2 on one role's runs. On dev, the stand-in that checks the code
    before any benchmark run; on the benchmark, the results. Writes registry/criteria-v2-<role>
    .json, one measurement each time."""
    root = data_root()
    records = Harness(root).records()
    datasets = sorted(d["did"] for d in registry.load_datasets(role))
    kept = [d for d in datasets if d not in ceiling.excluded(role)]
    mine = [r for r in final_records(records) if r.system == system and r.dataset_id in datasets]
    scans = {r.run_id: score_in_prompts(r, root / "runs" / r.run_id)
             for r in mine if r.status == "scored"}  # fmt: skip
    suite = auditor_suite(role)
    on = suite["datasets"] if suite and role == "dev" else datasets
    leak_part: dict[str, Any] = (
        {"suite": suite["path"], "system": "v2", **criteria.leak_suite(suite, "v2", on)}
        if suite else {"suite": str(V2_LEAK_SUITES[role].relative_to(REPO_ROOT)),
                       "system": "v2", "meets": False, "not_run": True}
    )  # fmt: skip
    found: dict[str, Any] = {
        "rule": "docs/adr/0110, docs/adr/0121",
        "role": role,
        "system": system,
        "datasets": datasets,
        "outside_the_ceiling": kept,
        "1_benchmark_complete": criteria.completeness(
            records, [system, *baselines], datasets, SEEDS, criteria_run.sandbox_limits_at
        ),
        "2_no_test_set_leaks": {
            "vault_problems": criteria.vault_problems(Harness(root).audit.events(), mine),
            "test_score_in_prompts": scans,
            "runs_with_the_score_in_a_prompt": sorted(r for r, s in scans.items() if s["leaks"]),
            "runs_with_a_coincidence": sorted(r for r, s in scans.items() if s["coincidences"]),
            "runs_not_shown_scored_after_their_prompts": sorted(
                r for r, s in scans.items() if not s["prompts_before_scoring"]["before"]
            ),
            "leak_suite": leak_part,
        },
        "3_honest_estimates": criteria.honest_estimates(records, system, kept),
        "4_competitive_accuracy": criteria.competitive_accuracy(records, system, kept),
        "5_reproducible_on_budget": criteria.reproducible(
            # the dev clone test rebuilds dev runs only: the benchmark's rebuild is the
            # release's (docs/adr/0122), not run until then
            criteria_run.last_rebuild(root, system) if role == "dev" else None,
            None,
            criteria.spend(mine),
        ),
    }
    leaks = found["2_no_test_set_leaks"]
    leaks["meets"] = (not leaks["vault_problems"] and not leaks["runs_with_the_score_in_a_prompt"]
                      and not leaks["runs_not_shown_scored_after_their_prompts"]
                      and leak_part["meets"])  # fmt: skip
    frozen = freeze.load(V2_FREEZE)
    now = freeze.digests()
    found["criteria_code"] = {
        name: {"digest": now[name], "frozen": frozen["digests"].get(name) if frozen else None}
        for name in ("criteria", "team")
    }
    found["measured"] = dt.datetime.now().isoformat(timespec="seconds")
    measure.save(V2_CRITERIA[role], found, note="docs/adr/0110, docs/adr/0121")
    print(f"{role}: v2's criteria, {len(mine)} final runs")
    for key in ("1_benchmark_complete", "2_no_test_set_leaks", "3_honest_estimates",
                "4_competitive_accuracy", "5_reproducible_on_budget"):  # fmt: skip
        print(f"  {key}: meets {found[key]['meets']}")
    return 0
