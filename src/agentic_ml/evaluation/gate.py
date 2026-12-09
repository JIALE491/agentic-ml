"""The pilot's gate, judged from a version's run records (docs/adr/0026, docs/adr/0046,
docs/adr/0106).

The gate is 9 runs of v1: electricity, mfeat-fourier and credit-g, seeds 0, 1 and 2. It passes
only if all hold: $0 spent; the sandbox's peak at or under 2,765 MB; the first run to finish
replays exactly; all 9 finish within budget with a locked estimate; no test read outside each
run's one submission and no test score in any prompt; and v1's mean test ROC AUC over the 9 at
least default LightGBM's on the same datasets and seeds.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation import criteria
from agentic_ml.evaluation.case_time import PILOT_DATASETS
from agentic_ml.evaluation.outcomes import final_records, first_finished

SEEDS = (0, 1, 2)
PEAK_MB = 2765  # the sandbox's memory limit for the gate (docs/adr/0016)
LGBM = "lgbm"


def judge(
    records: Sequence[RunRecord],
    system: str,
    *,
    audit_events: Sequence[Mapping[str, Any]],
    scans: Mapping[str, Mapping[str, Any]],
    replays: Sequence[Mapping[str, Any]],
    rebuild: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Each of the gate's conditions on the system's final runs, with what it found.

    `scans` is criterion 2's prompt scan of each run (`criteria.score_in_prompts`). The replay
    holds if the first run to finish replayed exactly: by its own entry in `replays`, or by a
    rebuild of the system that replayed all its dev runs exactly."""
    final = {(r.system, r.dataset_id, r.seed): r for r in final_records(records)}
    keys = [(d, s) for d in PILOT_DATASETS for s in SEEDS]
    runs = [final[(system, d, s)] for d, s in keys if (system, d, s) in final]
    lgbm = [final[(LGBM, d, s)] for d, s in keys if (LGBM, d, s) in final]
    peaks = [r.peak_memory_mb for r in runs]
    peak = max((p for p in peaks if p is not None), default=None)
    finished = [r.run_id for r in runs if r.status == "scored" and r.estimate is not None
                and r.finished_within_budget and r.agent_ended == "finished"]  # fmt: skip
    first = first_finished(runs, system)
    own = [e for e in replays if first is not None and e.get("run_id") == first.run_id]
    rebuilt = (rebuild is not None and rebuild.get("system", system) == system
               and rebuild.get("exact") == rebuild.get("runs") == rebuild.get("passed")
               and (rebuild.get("runs") or 0) >= len(runs))  # fmt: skip
    leaks = sorted(r for r in (x.run_id for x in runs) if scans.get(r, {}).get("leaks"))
    unscanned = sorted(r.run_id for r in runs if r.run_id not in scans)
    problems = criteria.vault_problems(audit_events, runs)
    mine = statistics.mean(r.score for r in runs if r.score is not None) if runs else None
    theirs = statistics.mean(r.score for r in lgbm if r.score is not None) if lgbm else None
    money = criteria.spend(runs)
    conditions = {
        "nine_runs": {"ok": len(runs) == len(keys), "found": [r.run_id for r in runs]},
        "cost": {"ok": money["spend_usd"] == 0.0, "found": money},
        "memory": {"ok": None not in peaks and peak is not None and peak <= PEAK_MB,
                   "found": {"peak_mb": peak, "limit_mb": PEAK_MB}},
        "replay": {"ok": any(e.get("matches") for e in own) or rebuilt,
                   "found": {"first_to_finish": first.run_id if first else None,
                             "own_replay": [bool(e.get("matches")) for e in own],
                             "rebuild": dict(rebuild) if rebuild else None}},
        "finished": {"ok": len(finished) == len(keys), "found": f"{len(finished)} of {len(keys)}"},
        "leaks": {"ok": not problems and not leaks and not unscanned,
                  "found": {"vault_problems": problems, "score_in_a_prompt": leaks,
                            "unscanned": unscanned}},
        "accuracy": {"ok": mine is not None and theirs is not None and len(lgbm) == len(keys)
                     and mine >= theirs,
                     "found": {system: round(mine, 4) if mine else None,
                               LGBM: round(theirs, 4) if theirs else None}},
    }  # fmt: skip
    return {"system": system, "conditions": conditions,
            "passed": all(c["ok"] for c in conditions.values())}  # fmt: skip
