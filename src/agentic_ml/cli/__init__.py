"""Command-line entry point: `agentic-ml <command>`."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from typing import NoReturn

from agentic_ml.agents import ollama
from agentic_ml.agents.systems import ModelSettings, NoMemoryMode, NoModel
from agentic_ml.cli.checks import (
    cmd_derived_check,
    cmd_freeze,
    cmd_freeze_check,
    cmd_freeze_digests,
    cmd_gate,
    cmd_rebuild,
    cmd_replay,
    cmd_verify_audit,
)
from agentic_ml.cli.history import (
    MEMORY_TEST_MODEL,
    PROBE_BUDGET,
    PROBE_DATASETS,
    PROBE_LEARNERS,
    WORK_TEST,
    cmd_agent_check,
    cmd_flaml_repeats,
    cmd_memory_mode,
    cmd_memory_probe,
    cmd_model_checks,
    cmd_ollama_probe,
    cmd_phase2_case,
    cmd_pick_model,
    cmd_summary,
    cmd_work_check,
    cmd_work_compare,
)
from agentic_ml.cli.reports import (
    cmd_criteria,
    cmd_dev_results,
    cmd_margin,
    cmd_results_table,
    cmd_v1_dev,
)
from agentic_ml.cli.runs import (
    BASELINES,
    RUNNABLE,
    SYSTEM_NAMES,
    cmd_ablation_check,
    cmd_dev_baselines,
    cmd_leak_suite,
    cmd_run,
    cmd_week_plan,
)
from agentic_ml.cli.setup import (
    cmd_batch_claim,
    cmd_build_sandbox,
    cmd_ceiling,
    cmd_draw,
    cmd_draw_validation,
    cmd_record_v1_version,
    cmd_split,
    cmd_take_runs,
)
from agentic_ml.harness import leak_suite, schedule, steps
from agentic_ml.harness.runner import TEAMS, HarnessBusy
from agentic_ml.harness.versions import ABLATIONS, WrongVersion, versioned
from agentic_ml.paths import CRITERIA, LEAK_SUITES, RESULTS
from agentic_ml.platform import cli as platform_cli
from agentic_ml.sandbox import docker
from agentic_ml.team import cli as team_cli


def cmd_serve(args: argparse.Namespace) -> int:
    """The local API (docs/api.md), on this machine only."""
    import uvicorn

    from agentic_ml import api

    # 127.0.0.1 unless a container binds its own address, published on the host's 127.0.0.1
    # only (compose.yaml)
    host = os.environ.get("AGENTIC_ML_API_BIND", api.HOST)
    uvicorn.run(api.create_app(approval=args.approval), host=host, port=args.port)
    return 0


COMMANDS: dict[str, tuple[str, Callable[[argparse.Namespace], int]]] = {
    "draw": ("Run the seeded dataset draw and write registry/datasets.json", cmd_draw),
    "draw-validation": (
        "Draw the validation leak suite's datasets",
        cmd_draw_validation,
    ),
    "split": ("Seal the test split of every drawn dataset (or verify it)", cmd_split),
    "build-sandbox": ("Export pinned requirements and build the sandbox image", cmd_build_sandbox),
    "run": ("Run one baseline on one dataset", cmd_run),
    "serve": ("Serve the local API on 127.0.0.1 (docs/api.md)", cmd_serve),
    "dev-baselines": ("Score the baselines on every dev dataset (resumable)", cmd_dev_baselines),
    "summary": ("Print every final run and the per-system gaps", cmd_summary),
    "ceiling": ("Find ceiling datasets from LightGBM CV on training splits", cmd_ceiling),
    "dev-results": ("Copy the final dev baseline runs into the registry", cmd_dev_results),
    "margin": ("Compute criterion 3's margin from the dev runs", cmd_margin),
    "memory-probe": ("Fit each learner's largest configuration under 3 GB", cmd_memory_probe),
    "agent-check": ("Run an agent on a dev training split, unscored", cmd_agent_check),
    "model-checks": ("Run and score the agent checks for every candidate", cmd_model_checks),
    "pick-model": ("Pick the agents' model by the committed rule", cmd_pick_model),
    "ollama-probe": ("Send Ollama the same request twice: the same reply?", cmd_ollama_probe),
    "memory-mode": (
        "Time unloading against paging the model, and keep the faster",
        cmd_memory_mode,
    ),
    "replay": ("Run a recorded agent run again from its cache, and compare", cmd_replay),
    "phase2-case": ("Time one pair-test case: v1 until it commits its features", cmd_phase2_case),
    "work-check": ("Run the no-LLM baseline on a fixed trial budget, unscored", cmd_work_check),
    "work-compare": ("Compare two work checks: the same results?", cmd_work_compare),
    "flaml-repeats": ("Measure how much FLAML's results move with load", cmd_flaml_repeats),
    "criteria": ("Compute the five criteria on one role's runs", cmd_criteria),
    "gate": ("Judge the pilot's gate from a version's run records", cmd_gate),
    "freeze": ("Check v1's freeze checklist, or freeze it with --confirm", cmd_freeze),
    "freeze-check": ("Run one of the three checks before the freeze", cmd_freeze_check),
    "freeze-digests": ("Print the digests the freeze records", cmd_freeze_digests),
    "verify-audit": (
        "Check that every test-set access belongs to one submission",
        cmd_verify_audit,
    ),
    "leak-suite": ("Run the dev leak suite, and its rule for v1's model", cmd_leak_suite),
    "v1-dev": ("v1's dev results next to FLAML's and the no-LLM baseline's", cmd_v1_dev),
    "derived-check": (
        "Regenerate every derived file from the tracked run files and compare it with the copy",
        cmd_derived_check,
    ),
    "rebuild": (
        "Rebuild one role's results in a fresh clone: replay every run, 0 model calls",
        cmd_rebuild,
    ),
    "results-table": ("Write the results table of each role's final runs", cmd_results_table),
    "week-plan": ("Print a benchmark week's runs in the schedule's order", cmd_week_plan),
    "ablation-check": ("Run an ablation of v1 on the gate's 9 pilot runs", cmd_ablation_check),
    **team_cli.COMMANDS,  # v2's
    **platform_cli.COMMANDS,  # the platform track's
    "batch-claim": ("Claim the laptop for this checkout's batch, or release it", cmd_batch_claim),
    "take-runs": (
        "Let v1's current version take an older version's exactly replayed dev runs",
        cmd_take_runs,
    ),
    "record-v1-version": (
        "Run ruff and the unit tests, then record v1's next version and its digest",
        cmd_record_v1_version,
    ),
}


def _add_arguments(name: str, parser: argparse.ArgumentParser) -> None:
    team_cli.add_arguments(name, parser)
    platform_cli.add_arguments(name, parser)
    if name == "serve":
        parser.add_argument("--port", type=int, default=8000)
        parser.add_argument("--approval", action="store_true",
                            help="start only runs the owner approved")  # fmt: skip
    if name == "run":
        parser.add_argument("--system", choices=sorted(RUNNABLE), required=True)
        parser.add_argument("--dataset", type=int, required=True, help="OpenML data id")
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--ablation", choices=sorted(ABLATIONS),
                            help="v1 with this switch off")  # fmt: skip
    if name == "results-table":
        parser.add_argument("--roles", nargs="+", choices=sorted(RESULTS), default=list(RESULTS))
    if name == "week-plan":
        parser.add_argument("--week", type=int, required=True, choices=sorted(schedule.WEEKS))
    if name == "batch-claim":
        parser.add_argument("--pid", type=int, required=True, help="the batch's process")
        parser.add_argument("--release", action="store_true")
    if name == "take-runs":
        parser.add_argument("--of", required=True, help="the older version, as v1.v11")
        parser.add_argument("--rebuild", help="its on-current-code rebuild; default the latest")
    if name == "ablation-check":
        parser.add_argument("--ablation", choices=sorted(ABLATIONS), required=True)
        parser.add_argument("--id", help="resume the check of this id")
    if name == "memory-probe":
        parser.add_argument("--datasets", nargs="+", type=int, default=list(PROBE_DATASETS))
        parser.add_argument(
            "--families", nargs="+", choices=list(PROBE_LEARNERS), default=list(PROBE_LEARNERS)
        )
        parser.add_argument("--budget", type=int, default=PROBE_BUDGET)
    if name == "agent-check":
        parser.add_argument("--model", required=True, help="an Ollama tag")
        parser.add_argument("--dataset", type=int, required=True, help="a dev dataset's OpenML id")
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--role", default="v1")
        parser.add_argument("--context", type=int, default=ModelSettings.context)
        parser.add_argument("--think", action="store_true")
        parser.add_argument("--temperature", type=float, default=ModelSettings.temperature)
        parser.add_argument("--memory", choices=["unload", "page"], default="unload")
    if name == "memory-mode":
        parser.add_argument("--model", default=MEMORY_TEST_MODEL, help="an Ollama tag")
    if name == "margin":
        parser.add_argument("--systems", nargs="+", default=list(BASELINES))
        parser.add_argument("--save", action="store_true", help="add it to registry/margin.json")
    if name == "leak-suite":
        parser.add_argument("--suite", choices=sorted(LEAK_SUITES), default="dev")
        parser.add_argument(
            "--systems",
            nargs="+",
            choices=(*leak_suite.LEAK_SYSTEMS, *TEAMS),
            default=list(leak_suite.LEAK_SYSTEMS),
        )
    if name == "build-sandbox":
        parser.add_argument("--no-cache", action="store_true",
                            help="build every layer afresh, pulling the pinned base")  # fmt: skip
    if name == "criteria":
        parser.add_argument("--role", choices=sorted(CRITERIA), required=True)
        parser.add_argument("--system", required=True, help="the agent system judged")
        parser.add_argument("--baselines", nargs="+", required=True,
                            help="the systems criterion 1 counts beside it")  # fmt: skip
        parser.add_argument("--leak-suite", choices=sorted(LEAK_SUITES), required=True)
        parser.add_argument(
            "--leak-system", required=True, help="the system whose cases judge the audit"
        )
    if name == "gate":
        parser.add_argument("--system", default=versioned("v1"), help="default: v1's version")
    if name == "freeze":
        parser.add_argument("--confirm", action="store_true", help="write the freeze")
    if name == "freeze-check":
        parser.add_argument("check", choices=("gate", "leak-suite", "clone"))
        parser.add_argument("--system", choices=("v1", *TEAMS), default="v1")
        parser.add_argument("--rehearsal", action="store_true",
                            help="a rehearsal: it doesn't count at the freeze")  # fmt: skip
        parser.add_argument("--id", help="resume the check of this id")
    if name == "rebuild":
        parser.add_argument("--system", default=versioned("v1"), help="default: v1's version")
        parser.add_argument("--role", choices=("dev", "benchmark"), default="dev")
        parser.add_argument("--on-current-code", action="store_true",
                            help="an earlier version's runs on this version's v1 code: every "
                            "request must be the recorded one")  # fmt: skip
    if name == "replay":
        parser.add_argument("--run", help="a run id; default: the first v1 run that finished")
    if name == "phase2-case":  # the pilot's case: credit-g, the "after" half, seed 0
        parser.add_argument("--dataset", type=int, default=31, help="a dev dataset's OpenML id")
        parser.add_argument("--half", choices=["before", "after"], default="after")
        parser.add_argument("--seed", type=int, default=0)
    if name == "work-check":  # the test's settings
        did, seed, trials = WORK_TEST
        parser.add_argument("--dataset", type=int, default=did, help="a dev dataset's OpenML id")
        parser.add_argument("--seed", type=int, default=seed)
        parser.add_argument("--trials", type=int, default=trials)
        parser.add_argument(
            "--label", required=True, help="what the laptop was doing: in-use, idle"
        )
    if name == "work-compare":
        parser.add_argument("checks", nargs=2, help="two folder names in data/checks")
    if name == "record-v1-version":
        parser.add_argument("--about", required=True, help="what changed, ending with a period")
    if name == "dev-baselines":
        parser.add_argument(
            "--systems", nargs="+", choices=sorted(SYSTEM_NAMES), default=SYSTEM_NAMES
        )
        parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
        parser.add_argument("--datasets", nargs="+", type=int, help="dev ids; default all")


class _Parser(argparse.ArgumentParser):
    """argparse, but a usage error exits with steps.USAGE, never 2, which means RECORDED."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(steps.USAGE, f"{self.prog}: error: {message}\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _Parser(prog="agentic-ml")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (help_text, _) in COMMANDS.items():
        _add_arguments(name, sub.add_parser(name, help=help_text))
    args = parser.parse_args(argv)
    # Refusals go to stderr, so a command whose output is data never prints one into it.
    try:
        return COMMANDS[args.command][1](args)
    except HarnessBusy as busy:
        print(f"{busy}; wait for it to finish", file=sys.stderr)
        return 1
    except docker.ContainerBusy as busy:
        print(f"{busy}; wait for it to finish", file=sys.stderr)
        return 1
    except docker.DockerUnreachable as gone:  # the harness's failure: a run runs again (0014)
        print(gone, file=sys.stderr)
        return steps.RUNS_AGAIN if args.command == "run" else 1
    except docker.StaleImage as stale:
        print(stale, file=sys.stderr)
        return 1
    except (NoMemoryMode, NoModel) as missing:
        print(missing, file=sys.stderr)
        return 1
    except ollama.ModelChanged as changed:
        print(f"refused: {changed} (docs/adr/0066)", file=sys.stderr)
        return 1
    except WrongVersion as wrong:
        print(f"refused: {wrong}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
