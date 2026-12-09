"""v2's dev pass as a rehearsal (docs/adr/0116): all 24 dev runs of v2 on v1's current version,
through to finish and scoring, before the freeze.

The runs go in their own folder, data/dev-rehearsals/<id>/runs, with run ids that start with the
rehearsal's id, as a freeze check's do (docs/adr/0107), so v2's dev pass, which waits for the
frozen v1, never counts them. The rehearsal is recorded in registry/v2-dev-rehearsals.json: v2's
scores against v1's on the same datasets and seeds, the laptop time, what the auditor dropped,
and every run that broke.
"""

from __future__ import annotations

import datetime as dt
import statistics
from collections.abc import Sequence
from typing import Any

from agentic_ml.agents.systems import memory_mode
from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import registry, split
from agentic_ml.evaluation.outcomes import final_records
from agentic_ml.harness import measure, steps, taken
from agentic_ml.harness.runner import Harness, RunSpec
from agentic_ml.harness.schedule import SEEDS
from agentic_ml.harness.versions import versioned
from agentic_ml.paths import DEV_REHEARSAL_RUNS, DEV_REHEARSALS, data_root
from agentic_ml.team import run_stage  # noqa: F401  registers v2's training stage with the runner


def _mean(values: Sequence[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def final_score(r: RunRecord) -> float:
    """A run's test score, or 0.5 for a failed run (docs/adr/0009)."""
    return r.score if r.status == "scored" and r.score is not None else 0.5


def compare(v2: Sequence[RunRecord], v1: Sequence[RunRecord]) -> dict[str, Any]:
    """v2's final dev runs against v1's on the same datasets and seeds. A failed run scores
    0.5, as in every dev report (docs/adr/0009)."""
    score = {(r.dataset_id, r.seed): final_score(r) for r in v1}
    mine = {(r.dataset_id, r.seed): final_score(r) for r in v2}
    both = sorted(set(mine) & set(score))
    by_dataset = {}
    for did in sorted({d for d, _ in both}):
        keys = [k for k in both if k[0] == did]
        by_dataset[str(did)] = {"v2": _mean([mine[k] for k in keys]),
                                "v1": _mean([score[k] for k in keys])}  # fmt: skip
    differences = [mine[k] - score[k] for k in both]
    return {
        "pairs": len(both),
        "v2_mean": _mean([mine[k] for k in both]),
        "v1_mean": _mean([score[k] for k in both]),
        "mean_difference": _mean(differences),
        "v2_ahead": sum(d > 0 for d in differences),
        "v1_ahead": sum(d < 0 for d in differences),
        "by_dataset": by_dataset,
    }


def drops(final: Sequence[RunRecord]) -> list[dict[str, Any]]:
    """Each run's auditor: what it flagged and what the harness dropped."""
    return [{"run_id": r.run_id, "dataset": r.dataset_id, "seed": r.seed,
             "flagged": (r.auditor or {}).get("flagged"),
             "dropped": (r.auditor or {}).get("dropped"),
             "auditor_calls": (r.auditor or {}).get("model_calls"),
             "auditor_ended": (r.auditor or {}).get("ended")} for r in final]  # fmt: skip


def seconds(r: RunRecord) -> float:
    """An attempt's laptop time: from its start to its scoring, else its training's."""
    if r.scored_at:
        return (dt.datetime.fromisoformat(r.scored_at)
                - dt.datetime.fromisoformat(r.started)).total_seconds()  # fmt: skip
    return r.train_seconds or 0.0


def broke(attempts: Sequence[RunRecord], final: Sequence[RunRecord]) -> list[str]:
    """Every attempt that didn't end as a scored run: a failure, a harness stop, a hang."""
    found = []
    for r in attempts:
        if r.status != "scored":
            why = r.failure or r.status
            found.append(f"{r.run_id}: {why}" + (f", {r.hung}" if r.hung else "")
                         + (f"; {r.agent_ended}" if r.agent_ended else ""))  # fmt: skip
    found += [f"{r.run_id}: kept flagged {', '.join(r.flagged_kept)}" for r in final
              if r.flagged_kept]  # fmt: skip
    return found


def run(given_id: str | None = None) -> int:
    """Run the rehearsal's runs not yet final, two passes as the gate's are, then record it."""
    memory_mode()
    steps.served_as_recorded()
    root = data_root()
    v1 = versioned("v1")
    check_id = given_id or f"rehearsal-dev-v2-on-{v1}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    folder = root / DEV_REHEARSAL_RUNS / check_id
    harness = Harness(root, runs=folder / "runs", prefix=f"{check_id}-")
    dev = sorted(d["did"] for d in registry.load_datasets("dev"))
    manifest = split.load_manifest()
    for entry in registry.load_datasets("dev"):  # a worktree may hold only training files
        steps.restore_split(entry, manifest, root)
    specs = [RunSpec("v2", did, seed) for seed in SEEDS for did in dev]
    with harness.locked():
        for _ in range(2):  # a second pass for the runs the harness stopped (docs/adr/0045)
            for spec in specs:
                if harness.is_done(spec):
                    continue
                if steps.paused(harness):
                    return steps.PAUSED
                record = harness.run(spec, "dev")
                print(f"{record.run_id}: {record.status} {record.score}", flush=True)
    attempts = harness.records()
    final = final_records(attempts)
    dev_runs = final_records(Harness(root).records())
    v1_names = taken.chain(v1, taken.taken_runs(dev_runs))
    v1_final = [r for r in dev_runs if r.system in v1_names and r.dataset_id in dev]
    entry = {
        "id": check_id, "rehearsal": True, "system": "v2", "v1": v1,
        "v1_runs": sorted({r.system for r in v1_final}),
        "runs": len(final), "expected": len(specs),
        "scored": sum(r.status == "scored" for r in final),
        **compare(final, v1_final),
        "laptop_hours": round(sum(seconds(r) for r in attempts) / 3600, 2),
        "auditor": drops(final),
        "broke": broke(attempts, final),
        "measured": dt.datetime.now().isoformat(timespec="seconds"),
    }  # fmt: skip
    measure.save(DEV_REHEARSALS, entry, note="docs/adr/0116: a rehearsal, which sets nothing")
    print(f"v2 on {v1}: {entry['scored']} of {entry['expected']} scored; mean {entry['v2_mean']} "
          f"against {entry['v1_mean']} for v1 ({', '.join(entry['v1_runs'])}), difference "
          f"{entry['mean_difference']}; {len(entry['broke'])} broke")  # fmt: skip
    return 0 if entry["runs"] == entry["expected"] else 1
