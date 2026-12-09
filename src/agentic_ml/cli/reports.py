"""The reports, from records alone: the results table, v1's dev report, the baselines' dev results
and criterion 3's margin, and the five criteria.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import registry
from agentic_ml.evaluation import (
    ceiling,
    honesty,
    results,
)
from agentic_ml.evaluation.outcomes import dataset_means, final_records, outcomes
from agentic_ml.harness import (
    criteria_run,
    dev_report,
    measure,
)
from agentic_ml.harness.runner import (
    Harness,
)
from agentic_ml.paths import (
    DEV_RESULTS,
    MARGIN,
    REPO_ROOT,
    RESULTS,
    data_root,
    shown,
)


def cmd_dev_results(args: argparse.Namespace) -> int:
    """Copy the final dev baseline runs into the registry, so the margin can be rechecked."""
    final = [r for r in final_records(Harness(data_root()).records()) if r.role == "dev"]
    payload = {
        "note": "Final dev baseline runs (docs/adr/0011-criterion-3-test.md)",
        "runs": [r.model_dump() for r in sorted(final, key=lambda r: r.run_id)],
    }
    DEV_RESULTS.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{len(final)} runs written to {DEV_RESULTS.relative_to(REPO_ROOT)}")
    return 0


def cmd_margin(args: argparse.Namespace) -> int:
    """Criterion 3's margin, from the committed dev runs.
    With --save, the result goes to registry/margin.json."""
    runs = [RunRecord.model_validate(r) for r in json.loads(DEV_RESULTS.read_text())["runs"]]
    means = dataset_means(outcomes(runs))
    left_out = ceiling.excluded("dev")
    dev = [d["did"] for d in registry.load_datasets("dev") if d["did"] not in left_out]
    n = 20 - len(ceiling.excluded("benchmark"))
    differences = honesty.equal_honesty_differences(means, tuple(args.systems), dev)
    margin, rate = honesty.calibrate(differences, n)
    print(f"{len(dev)} dev datasets, benchmark n = {n}, systems {', '.join(args.systems)}: "
          f"margin {margin:.4f}, an equally honest system passes {rate:.1%}")  # fmt: skip
    if args.save:
        entry = {"systems": list(args.systems), "dev_datasets": dev, "benchmark_n": n,
                 "margin": margin, "equal_honesty_pass_rate": rate,
                 "computed": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
        note = "docs/adr/0011-criterion-3-test.md, rerun under 0045 and 0104"
        measure.save(MARGIN, entry, note=note)
    return 0


def cmd_results_table(args: argparse.Namespace) -> int:
    """The results table of each role's final runs: registry/results-dev.json
    and registry/results-benchmark.json, from the run records alone."""
    records = Harness(data_root()).records()
    for role in args.roles:
        datasets = [d["did"] for d in registry.load_datasets(role)]
        found = results.table(records, role, datasets)
        RESULTS[role].write_text(json.dumps(found, indent=2) + "\n")
        print(f"{shown(RESULTS[role])}: {len(found['runs'])} final {role} runs of "
              f"{len(found['systems'])} systems")  # fmt: skip
    return 0


def cmd_v1_dev(args: argparse.Namespace) -> int:
    """v1's dev runs next to FLAML's and the no-LLM baseline's: mean test ROC
    AUC, and the optimism gap (estimate minus test score), signed and absolute, on every dev
    dataset, 3 seeds each. With them, each run's score against the configurations it scored,
    in a table and a chart. Writes registry/v1-dev.json and registry/v1-dev-work.svg."""
    return dev_report.write()


def cmd_criteria(args: argparse.Namespace) -> int:
    """The five criteria on one role's runs. On dev, it is the stand-in that
    checks the code before any benchmark run; on the benchmark, the results. It reads run
    records, traces, call logs and transcripts, the vault's audit log, a leak suite's counts and
    the last rebuild's summary, and opens no split."""
    return criteria_run.run_criteria(args.role, args.system, args.baselines, args.leak_suite,
                                     args.leak_system)  # fmt: skip
