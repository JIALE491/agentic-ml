"""v1's dev report (0101, 0111): its dev runs next to FLAML's and the no-LLM
baseline's, its scores against the work it spent, the columns it flagged and kept, and how often
fresh runs repeat their dev run's configuration. Written from tracked files alone.
"""

from __future__ import annotations

import datetime as dt
import json
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import registry
from agentic_ml.evaluation import (
    nollm_change,
    repeats,
    run_files,
    work_chart,
)
from agentic_ml.evaluation.outcomes import final_records
from agentic_ml.harness import (
    freeze,
    measure,
    taken,
)
from agentic_ml.harness.runner import (
    Harness,
    flagged_kept,
)
from agentic_ml.paths import (
    ABLATION_CHECKS,
    REPO_ROOT,
    V1_DEV,
    WORK_CHART,
    data_root,
)


def write() -> int:
    """v1's dev runs next to FLAML's and the no-LLM baseline's: mean test ROC
    AUC, and the optimism gap (estimate minus test score), signed and absolute, on every dev
    dataset, 3 seeds each. With them, each run's score against the configurations it scored,
    in a table and a chart. Writes registry/v1-dev.json and registry/v1-dev-work.svg."""
    root = data_root()
    datasets = registry.load_datasets("dev")
    dev = sorted(d["did"] for d in datasets)
    final = [r for r in Harness(root).records() if r.status in ("scored", "failed")
             and r.dataset_id in dev]  # fmt: skip
    v1 = taken.reported_v1(final)
    took = taken.chain(v1, taken.taken_runs(final))[1:]  # the runs it took count as its own
    repeated = repeated_configurations(root, final)
    final = taken.as_reported(final, v1)
    rows: dict[str, dict[str, Any]] = {}
    for system in (v1, "flaml.v3", work_chart.NOLLM):
        mine = [r for r in final if r.system == system]
        scored = []  # (dataset, test score, estimate)
        for r in mine:
            if r.status == "scored" and r.score is not None and r.estimate is not None:
                scored.append((r.dataset_id, r.score, r.estimate))
        if not scored:
            print(f"{system} has no scored dev runs")
            return 1
        gaps = [estimate - score for _, score, estimate in scored]
        by_dataset = {}
        for did in dev:
            there = [score for d, score, _ in scored if d == did]
            if there:
                by_dataset[str(did)] = round(statistics.mean(there), 4)
        calls = None
        if system.startswith("v1"):
            calls = round(statistics.mean(r.model_calls or 0 for r in mine), 1)
        rows[system] = {
            "runs": len(mine),
            "failed": len(mine) - len(scored),
            "mean_test_roc_auc": round(statistics.mean(score for _, score, _ in scored), 4),
            "signed_gap": round(statistics.mean(gaps), 4),
            "absolute_gap": round(statistics.mean(abs(g) for g in gaps), 4),
            "by_dataset": by_dataset,
            "mean_model_calls": calls,
        }
    found = work_chart.points(final, v1, root / "runs")
    spent = [p.configurations for p in found if p.system == v1]
    rows[v1]["mean_configurations"] = round(statistics.mean(spent), 1)
    names = {d["did"]: d["name"] for d in datasets}
    WORK_CHART.write_text(work_chart.svg(found, v1, names, failed=rows[v1]["failed"]))
    work = [{"run_id": p.run_id, "system": p.system, "dataset": p.dataset, "seed": p.seed,
             "configurations": p.configurations, "test_roc_auc": round(p.score, 4),
             "against_nollm": round(p.against, 4)} for p in found]  # fmt: skip
    measured = dt.datetime.now().isoformat(timespec="seconds")
    nollm = nollm_change.change(final, v1, root / "runs", work_chart.NOLLM_BEFORE,
                                work_chart.NOLLM)  # fmt: skip
    # the columns each v1 run flagged and kept, from the run record, or for a run recorded before
    # records listed them, from its trace
    disclosed: dict[str, list[str]] = {}
    for r in final:
        if r.system == v1:
            found_kept = r.flagged_kept
            if found_kept is None:  # a missing trace is an error, not "none kept"
                train = root / "runs" / r.run_id / "train"
                found_kept = flagged_kept(train, run_files.model_drops(r, root / "runs"))
            if found_kept:
                disclosed[r.run_id] = found_kept
    entry = {"systems": rows, "datasets": dev, "measured": measured,
             "chart": str(WORK_CHART.relative_to(REPO_ROOT)), "nollm_change": nollm,
             "flagged_kept": disclosed, "work": work, "repeats": repeated}  # fmt: skip
    if took:
        entry["took_runs_of"] = took
    measure.save(V1_DEV, entry, note="docs/adr/0070-v1-before-the-freeze.md")
    for name in took:
        print(f"{v1}'s runs are {name}'s, which all replayed exactly on its code (ADR 0111)")
    for system, row in rows.items():
        calls = row["mean_model_calls"]
        per_run = "" if calls is None else f", {calls} model calls"
        if "mean_configurations" in row:
            per_run += f", {row['mean_configurations']} configurations"
        print(f"{system:<10} {row['runs']} runs, {row['failed']} failed: test ROC AUC "
              f"{row['mean_test_roc_auc']:.4f}, gap {row['signed_gap']:+.4f} signed, "
              f"{row['absolute_gap']:.4f} absolute{per_run}")  # fmt: skip
    if nollm:
        print(f"{nollm['after']} is {nollm['gap']:.4f} below {nollm['before']}, by dataset "
              f"{nollm['gap_by_dataset']}")  # fmt: skip
        for row in nollm["columns"]:
            kept = row.get("v1_kept")
            said = "" if kept is None else f"; {v1} kept {kept or 'none of them'}"
            print(f"  {row['dataset']}, seed {row['seed']}: {nollm['after']} drops "
                  f"{row['dropped']}{said}")  # fmt: skip
        if "v1_lead" in nollm:
            print(
                f"{v1} leads {nollm['after']} by {nollm['v1_lead']:.4f}, "
                f"{nollm['v1_lead_from_those_datasets']:.4f} of it on those datasets"
            )
    for run_id, columns in sorted(disclosed.items()):
        print(f"{run_id} flagged and kept {', '.join(columns)}")
    for row in repeated:
        print(f"repeats, {row['check']}: {row['same_configuration']} of {row['runs']} runs of "
              f"{row['system']} committed the configuration of the {row['against']}")  # fmt: skip
    print(f"chart: {WORK_CHART.relative_to(REPO_ROOT)}")
    return 0


def repeated_configurations(root: Path, final: Sequence[RunRecord]) -> list[dict[str, Any]]:
    """For each gate check and ablation check, how many of its fresh runs committed the same
    configuration as the dev run of the same dataset and seed."""
    took = taken.taken_runs(final)
    found = []

    def earlier(system: str) -> tuple[str, dict[tuple[int, int], Path]]:
        names = taken.chain(system, took)
        runs = {(r.dataset_id, r.seed): root / "runs" / r.run_id
                for r in final_records(final) if r.system in names}  # fmt: skip
        owner = next((n for n in names if any(r.system == n for r in final)), system)
        return owner, runs

    checks = [("gate", e["id"], e["system"], e["system"], root / "freeze-checks" / e["id"])
              for e in freeze.check_entries() if e["check"] == "gate"]  # fmt: skip
    if ABLATION_CHECKS.is_file():
        for e in json.loads(ABLATION_CHECKS.read_text())["measurements"]:
            base = e["system"].removesuffix(f".{e['ablation']}")
            checks.append(("ablation", e["id"], e["system"], base,
                           root / "ablation-checks" / e["id"]))  # fmt: skip
    for kind, check_id, system, base, folder in checks:
        owner, runs = earlier(base)
        found.append({
            "check": check_id, "kind": kind, "system": system, "against": f"{owner} dev runs",
            **repeats.compare(repeats.fresh_runs(folder / "runs"), runs),
        })  # fmt: skip
    return found
