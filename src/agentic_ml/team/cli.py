"""v2's commands (docs/adr/0110, 0114): each parses its arguments, calls one function in `team`,
and returns its exit code. `agentic-ml` lists them with the rest."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from agentic_ml.team import criteria as team_criteria
from agentic_ml.team import (
    dev_rehearsal,
    dev_report,
    flag_drops,
    freeze_v2,
    pairs,
    run_stage,  # noqa: F401  registers v2's training stage with the runner
    stages,
)


def cmd_pair_stage(args: argparse.Namespace) -> int:
    """Phase 2's pairs (docs/adr/0110). `calibrate`: the dev calibration, on the frozen v1 and
    the v2 built on it, by the rule written before its first run: levels from the easiest, one
    at a time, until one qualifies. Writes registry/pair-calibration.json. `week11`: the pair
    count's benchmark pairs, under v2's freeze record, then the analysis, in
    registry/pairs-week11.json. `rehearse`: the easiest level's 18 pairs per system on v1's
    current version, before the freeze, recorded as a rehearsal in registry/pair-rehearsals.json
    (docs/adr/0116). Resumable: a case already run isn't run again; --id resumes a rehearsal."""
    if args.stage == "rehearse":
        return stages.rehearse(args.id)
    if args.stage == "calibrate" and args.from_rehearsal:
        return stages.calibration_from_rehearsal(args.from_rehearsal)
    return stages.calibrate() if args.stage == "calibrate" else stages.week11()


def cmd_v2_dev(args: argparse.Namespace) -> int:
    """v2's dev report: its 24 final dev runs against the frozen v1's. Writes
    registry/v2-dev.json."""
    return dev_report.write()


def cmd_v2_criteria(args: argparse.Namespace) -> int:
    """v2's five criteria on one role's runs: v1's criteria code, with v2's two checks that
    read the auditor's files too (docs/adr/0121). Writes registry/criteria-v2-<role>.json."""
    return team_criteria.run(args.role)


def cmd_pair_count(args: argparse.Namespace) -> int:
    """The pair count, from the calibration's rates at its chosen level and the case time, as
    the charter says (docs/adr/0110): the smallest count with 80% power for the exact McNemar
    test that fits week 11's hours, or the count the hours allow, reported with a confidence
    interval. Writes registry/pair-count.json."""
    return stages.pair_count(args.hours, args.case_minutes)


def cmd_freeze_v2(args: argparse.Namespace) -> int:
    """v2's freeze (docs/adr/0110, 0113). Without --confirm it shows what is missing and writes
    nothing. With --confirm it writes registry/v2-freeze.json, once and final, only if v1 is
    frozen, v1's agent here is its frozen one, the commit is clean and the image built from it,
    and v2's three checks passed on exactly the digests it records."""
    return freeze_v2.freeze_v2(args.confirm)


def cmd_flag_drops(args: argparse.Namespace) -> int:
    """Whether v1 ever drops a column it flags, over every dev and Phase 2 run of v1 on record
    (docs/adr/0110): its dev runs of every version, the gate checks' and ablation checks' runs,
    the pilot's Phase 2 cases and v1's dev trials of the pairs. Writes registry/v1-flag-drops.json
    from tracked traces alone."""
    return flag_drops.write()


def cmd_dev_rehearsal(args: argparse.Namespace) -> int:
    """v2's 24 dev runs on v1's current version, through to finish and scoring, before the
    freeze (docs/adr/0116): in their own folder, recorded as a rehearsal in
    registry/v2-dev-rehearsals.json against v1's dev runs. --id resumes one that stopped."""
    return dev_rehearsal.run(args.id)


def cmd_pair_case(args: argparse.Namespace) -> int:
    """One half of one Phase 2 pair, for v1 or v2, on a dev training split, until the run
    commits its feature set (docs/adr/0110). Nothing is scored and no test file is touched.
    These are trials of v2's code: the difficulty calibration runs only on the frozen v1 and the
    v2 built on it, so their outcomes set nothing. Each case goes in data/v2-trials/."""
    return stages.trial(args.system, args.dataset, args.half, args.seed, args.level, args.wording)


COMMANDS: dict[str, tuple[str, Callable[[argparse.Namespace], int]]] = {
    "pair-stage": ("Run Phase 2's calibration or week 11's pairs", cmd_pair_stage),
    "pair-count": ("Set the pair count from the calibration", cmd_pair_count),
    "freeze-v2": ("Check v2's freeze, or write it with --confirm", cmd_freeze_v2),
    "flag-drops": ("Write whether v1 ever drops a column it flags", cmd_flag_drops),
    "pair-case": ("Run one half of one Phase 2 pair on dev, for v1 or v2 (trials)", cmd_pair_case),
    "dev-rehearsal": ("Rehearse v2's dev pass on v1's current version", cmd_dev_rehearsal),
    "v2-dev": ("Write v2's dev report from its dev runs (ADR 0119)", cmd_v2_dev),
    "v2-criteria": ("Compute v2's five criteria on one role's runs (ADR 0121)", cmd_v2_criteria),
}


def add_arguments(name: str, parser: argparse.ArgumentParser) -> None:
    if name == "pair-stage":
        parser.add_argument("--stage", choices=("calibrate", "week11", "rehearse"), required=True)
        parser.add_argument("--id", help="resume the rehearsal of this id")
        parser.add_argument(
            "--from-rehearsal",
            metavar="ID",
            help="calibrate: count this rehearsal's pairs, if its checks hold",
        )
    if name == "dev-rehearsal":
        parser.add_argument("--id", help="resume the rehearsal of this id")
    if name == "v2-criteria":
        parser.add_argument("--role", choices=("dev", "benchmark"), required=True)
    if name == "pair-count":
        parser.add_argument("--hours", type=float, required=True, help="week 11's hours for pairs")
        parser.add_argument("--case-minutes", type=float, help="default: twice the dev mean")
    if name == "freeze-v2":
        parser.add_argument("--confirm", action="store_true", help="write the record, once")
    if name == "pair-case":
        parser.add_argument("--system", choices=("v1", "v2"), required=True)
        parser.add_argument("--dataset", type=int, required=True, help="a dev OpenML data id")
        parser.add_argument("--half", choices=("before", "after"), required=True)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--level", type=float, choices=pairs.LEVELS, default=0.5,
                            help="a share of the best real column's signal")  # fmt: skip
        parser.add_argument("--wording", type=int, choices=range(len(pairs.WORDINGS)),
                            default=0, help="the description level")  # fmt: skip
