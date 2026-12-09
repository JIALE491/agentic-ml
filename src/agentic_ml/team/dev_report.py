"""v2's dev report (docs/adr/0119, step i): v2's 24 final dev runs against the frozen v1's on the
same datasets and seeds, what the auditor dropped, the laptop time and every run that broke.

It reads only the run records, which git tracks, so the quick check regenerates it from a fresh
clone (docs/adr/0101). Writes registry/v2-dev.json, one measurement each time.
"""

from __future__ import annotations

import datetime as dt

from agentic_ml.data import registry
from agentic_ml.evaluation.outcomes import final_records
from agentic_ml.harness import measure, taken
from agentic_ml.harness.runner import Harness
from agentic_ml.harness.schedule import SEEDS
from agentic_ml.harness.versions import versioned
from agentic_ml.paths import V2_DEV, data_root
from agentic_ml.team import dev_rehearsal


def write() -> int:
    records = Harness(data_root()).records()
    dev = sorted(d["did"] for d in registry.load_datasets("dev"))
    attempts = [r for r in records if r.system == "v2" and r.role == "dev" and r.dataset_id in dev]
    final = sorted(final_records(attempts), key=lambda r: (r.dataset_id, r.seed))
    v1 = versioned("v1")
    finals = final_records(records)
    v1_names = taken.chain(v1, taken.taken_runs(finals))
    v1_final = [r for r in finals if r.system in v1_names and r.dataset_id in dev]
    expected = len(dev) * len(SEEDS)
    entry = {
        "rule": "docs/adr/0119, step i", "system": "v2", "v1": v1,
        "v1_runs": sorted({r.system for r in v1_final}),
        "runs": len(final), "expected": expected,
        "scored": sum(r.status == "scored" for r in final),
        "failed": sorted(r.run_id for r in final if r.status == "failed"),
        "harness_reruns": sum(r.status == "harness_failed" for r in attempts),
        **dev_rehearsal.compare(final, v1_final),
        "laptop_hours": round(sum(dev_rehearsal.seconds(r) for r in attempts) / 3600, 2),
        "auditor": dev_rehearsal.drops(final),
        "broke": dev_rehearsal.broke(attempts, final),
        "passes": len(final) == expected and all(r.status == "scored" for r in final),
        "measured": dt.datetime.now().isoformat(timespec="seconds"),
    }  # fmt: skip
    measure.save(V2_DEV, entry, note="docs/adr/0119: v2's dev pass")
    print(f"v2's dev pass: {entry['scored']} of {expected} scored, {len(entry['failed'])} failed; "
          f"mean {entry['v2_mean']} against {entry['v1_mean']} for v1; "
          f"passes {entry['passes']}")  # fmt: skip
    return 0  # the pass is in the file: the quick check counts a failing command as a difference
