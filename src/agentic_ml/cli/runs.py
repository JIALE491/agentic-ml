"""Running systems: one run, the dev baselines, the leak suites, a benchmark week's runs, and v1's
ablation check.
"""

from __future__ import annotations

import argparse
import sys

from agentic_ml.agents.systems import (
    AGENTS,
    memory_mode,
)
from agentic_ml.baselines.systems import SYSTEMS
from agentic_ml.data import registry
from agentic_ml.harness import (
    checks,
    leak_suite,
    schedule,
    steps,
)
from agentic_ml.harness.runner import (
    TEAMS,
    TOOL_JOBS,
    Harness,
    RunSpec,
    interleaved,
)
from agentic_ml.harness.versions import (
    ABLATIONS,
)
from agentic_ml.paths import (
    data_root,
)
from agentic_ml.team import leak_suite as team_leak_suite

# the systems criterion 3's margin is calibrated on, under the work budget
BASELINES = ("flaml.v3", "lgbm", "logreg")


SYSTEM_NAMES = [*SYSTEMS, *TOOL_JOBS]  # the baselines


RUNNABLE = [*SYSTEM_NAMES, *AGENTS, *TEAMS]


def prepare_run(spec: RunSpec) -> None:
    """The checks before one run, the CLI's and the API's alike: raises if the
    run can't start."""
    _ = spec.name  # an ablation of anything but v1 is refused
    if spec.system not in RUNNABLE:
        raise ValueError(f"no system {spec.system!r}; the systems are {', '.join(RUNNABLE)}")
    if spec.seed not in schedule.SEEDS:  # a run off the schedule would still read the test split
        raise ValueError(f"seed {spec.seed} is not one of the plan's {schedule.SEEDS}")
    if spec.system in AGENTS:
        memory_mode()  # an agent's run waits for the memory test's decision
    if spec.system in AGENTS or spec.system in TEAMS:  # v2 runs v1's model too
        steps.served_as_recorded()


def cmd_run(args: argparse.Namespace) -> int:
    harness = Harness(data_root())
    spec = RunSpec(args.system, args.dataset, args.seed, ablation=args.ablation)
    try:
        prepare_run(spec)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    with harness.locked():
        if harness.is_done(spec):
            print("this run already has a final result, and runs are never repeated")
            return 0
        record = harness.run(spec, steps.roles()[args.dataset])
    print(record.model_dump_json(indent=2))
    if record.status == "scored":
        return 0
    return steps.RECORDED if harness.is_done(spec) else steps.RUNS_AGAIN


def cmd_dev_baselines(args: argparse.Namespace) -> int:
    harness = Harness(data_root())
    dev = [d["did"] for d in registry.load_datasets("dev")]
    if args.datasets:
        if not set(args.datasets) <= set(dev):
            print(f"not dev datasets: {sorted(set(args.datasets) - set(dev))}")
            return 1
        dev = [did for did in dev if did in args.datasets]
    specs = interleaved(args.systems, dev, args.seeds)
    with harness.locked():
        todo = [s for s in specs if not harness.is_done(s)]
        print(f"{len(specs) - len(todo)} of {len(specs)} runs already final; running {len(todo)}")
        for n, spec in enumerate(todo, 1):
            if steps.paused(harness):
                return steps.PAUSED
            record = harness.run(spec, "dev")
            print(f"[{n}/{len(todo)}] {record.run_id}: {record.status} score={record.score}",
                  flush=True)  # fmt: skip
    return 0


def cmd_leak_suite(args: argparse.Namespace) -> int:
    """The dev leak suite: every case for v1, under its
    version and on its model, and for the no-LLM baseline's fixed rule, then
    criterion 2's thresholds for each. A case that stopped for the harness runs
    once more. Resumable. `--suite validation` runs the same cases on the validation datasets,
    which judge what was tuned on dev. `--suite benchmark` is criterion 2's
    suite: the same cases on the 20 benchmark datasets, 100 leaks and 100 decoys,
    refused before v1's freeze like every benchmark run. Writes
    registry/leak-suite.json, registry/leak-suite-validation.json or
    registry/leak-suite-benchmark.json. `--systems v2` runs v2's auditor on the same cases,
    into registry/leak-suite-v2-<suite>.json."""
    if "v2" in args.systems:
        return team_leak_suite.run_suite(args.suite)
    return leak_suite.run_suite(args.suite, args.systems)


def cmd_ablation_check(args: argparse.Namespace) -> int:
    """One ablation of v1 on the gate's 9 pilot runs, unscored for any decision:
    each run must end, and with feedback off no fix may reach the agent. The runs go in their
    own folder, data/ablation-checks/<id>/runs, and the check in registry/ablation-checks.json.
    Their scores are reported and change nothing."""
    return checks.ablation_check(args.ablation, args.id)


def cmd_week_plan(args: argparse.Namespace) -> int:
    """A benchmark week's runs in the schedule's order, one per line: system, ablation (or -),
    dataset, seed. The batch script runs them in this order."""
    try:
        planned = schedule.plan(args.week, registry.load_datasets("benchmark"), list(ABLATIONS))
    except ValueError as error:
        print(error)
        return 1
    for run in planned:
        print(run.line())
    return 0
