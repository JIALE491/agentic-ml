"""Whether every test-set read belongs to one run's one submission, from the vault's audit log
(docs/adr/0006, 0102). The log is written by the harness (harness/audit.py) and judged here, so
the criteria read it without reaching into the harness.
"""

from __future__ import annotations

from typing import Any

EXPECTED_PER_RUN = ("test_features_mounted", "labels_read", "submission_scored")


def problems(events: list[dict[str, Any]], scored_runs: set[str]) -> list[str]:
    """Every test-set access must belong to exactly one scored run's single submission."""
    found: list[str] = []
    seen: dict[str, list[str]] = {}
    for event in events:
        seen.setdefault(event["run_id"], []).append(event["event"])
    for run_id, kinds in seen.items():
        accesses = [k for k in kinds if k in EXPECTED_PER_RUN]
        if run_id not in scored_runs and "labels_read" in accesses:
            found.append(f"{run_id}: labels read but the run was not scored")
        for kind in ("labels_read", "submission_scored"):
            if accesses.count(kind) > 1:
                found.append(f"{run_id}: {kind} {accesses.count(kind)} times")
    for run_id in scored_runs:
        missing = [k for k in EXPECTED_PER_RUN if k not in seen.get(run_id, [])]
        if missing:
            found.append(f"{run_id}: scored without {', '.join(missing)} in the log")
    return found
