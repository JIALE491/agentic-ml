"""The checks: the gate, v1's freeze and its three checks, the vault's audit log, the replay, the
rebuild, and the quick check of the derived files.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections.abc import Callable
from pathlib import Path

from agentic_ml.agents import ollama
from agentic_ml.cli.reports import cmd_margin, cmd_results_table, cmd_v1_dev
from agentic_ml.evaluation import (
    case_time,
    criteria,
    gate,
    test_reads,
)
from agentic_ml.evaluation.outcomes import final_records, first_finished
from agentic_ml.harness import (
    checks,
    derived,
    freeze,
    measure,
    rebuild,
    replay,
    steps,
)
from agentic_ml.harness.runner import (
    TEAMS,
    Harness,
)
from agentic_ml.harness.versions import (
    v1_code_digest,
    versioned,
)
from agentic_ml.paths import (
    CALIBRATION,
    DATA_MANIFEST,
    FLAG_DROPS,
    GATE,
    MARGIN,
    PAIR_COUNT,
    REPLAYS,
    RESULTS,
    V1_DEV,
    V2_CRITERIA,
    V2_DEV,
    WEEK11_PAIRS,
    WORK_CHART,
    data_root,
    shown,
)
from agentic_ml.sandbox import docker
from agentic_ml.team import checks as team_checks
from agentic_ml.team import criteria as team_criteria
from agentic_ml.team import dev_report, flag_drops, stages


def cmd_replay(args: argparse.Namespace) -> int:
    """One recorded agent run again, from its call log, in the same image.
    No model is called, and no test file is touched. A v2
    run replays through v2's own replayer, its auditor's call log then its agent's (0110)."""
    root = data_root()
    harness = Harness(root)
    records = harness.records()
    if args.run:
        record = next((r for r in records if r.run_id == args.run), None)
    else:
        record = first_finished(records, versioned("v1"))
    if record is None:
        print(f"no run {args.run}" if args.run else "no v1 run has reached finish yet")
        return 1
    out = root / "replays" / f"{record.run_id}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    with harness.locked():
        ollama.unload_all()
        try:
            replayer = rebuild.REPLAYERS.get(record.system.partition(".")[0], replay.replay)
            report = replayer(
                record, root / "runs" / record.run_id, out, root,
                replay.run_recipe(record, steps.lockfile_at), docker.recipe(), v1_code_digest(),
            )  # fmt: skip
        except replay.CannotReplay as reason:
            print(f"can't replay: {reason}")
            return 1
    report["replayed"] = dt.datetime.now().isoformat(timespec="seconds")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    measure.save(REPLAYS, report, note="docs/adr/0037-local-replay.md")
    print(json.dumps(report, indent=2))
    return 0 if report["matches"] else steps.RECORDED


def _gate_again() -> int:
    """The gate's last verdict again, from the tracked files."""
    system = json.loads(GATE.read_text())["measurements"][-1]["system"]
    return cmd_gate(argparse.Namespace(system=system))


def _margin_again() -> int:
    systems = json.loads(MARGIN.read_text())["measurements"][-1]["systems"]
    return cmd_margin(argparse.Namespace(systems=systems, save=True))


def _calibration_again() -> int:
    """The calibration from the rehearsal it names."""
    return stages.calibration_from_rehearsal(json.loads(CALIBRATION.read_text())["from_rehearsal"])


def _pair_count_again() -> int:
    found = json.loads(PAIR_COUNT.read_text())
    return stages.pair_count(found["hours"], None)


def derived_files() -> list[tuple[str, tuple[Path, ...], Callable[[], int]]]:
    return [
        (
            "results table",
            tuple(RESULTS.values()),
            lambda: cmd_results_table(argparse.Namespace(roles=list(RESULTS))),
        ),
        ("dev report", (V1_DEV, WORK_CHART), lambda: cmd_v1_dev(argparse.Namespace())),
        ("margin", (MARGIN,), _margin_again),
        ("gate", (GATE,), _gate_again),
        ("v1's flags and drops", (FLAG_DROPS,), flag_drops.write),
        ("the pairs' calibration", (CALIBRATION,), _calibration_again),
        ("the pair count", (PAIR_COUNT,), _pair_count_again),
        ("v2's dev report", (V2_DEV,), dev_report.write),
        ("v2's dev criteria", (V2_CRITERIA["dev"],), lambda: team_criteria.run("dev")),
        # week 11's, once they exist
        *(
            [("the pairs' analysis", (WEEK11_PAIRS,), stages.week11_report)]
            if WEEK11_PAIRS.is_file()
            else []
        ),
        *(
            [
                (
                    "v2's benchmark criteria",
                    (V2_CRITERIA["benchmark"],),
                    lambda: team_criteria.run("benchmark"),
                )
            ]
            if V2_CRITERIA["benchmark"].is_file()
            else []
        ),
        ("run-file manifest", (DATA_MANIFEST,), derived.write_manifest),
    ]


def cmd_derived_check(args: argparse.Namespace) -> int:
    """Regenerate every derived file from the tracked run files, replaying no run, and compare
    each with the copy on disk. Puts every file back as it was, so it changes
    nothing. scripts/derived-check.sh runs it in a fresh clone before every results commit."""
    groups = derived_files()
    kept = {p: p.read_bytes() for _, paths, _ in groups for p in paths if p.is_file()}
    try:
        differences = derived.regenerate_and_compare(groups)
    finally:
        for path, content in kept.items():
            path.write_bytes(content)
    checked = [shown(p) for _, paths, _ in groups for p in paths]
    for name in checked:
        print(f"{name}: {differences.get(name, 'the same')}")
    print(f"{len(checked) - len(differences)} of {len(checked)} derived files are the same")
    reads = derived.vault_check(data_root())
    for problem in reads["problems"]:
        print(problem)
    print(f"the vault's audit log: {reads['runs']} runs' test reads checked, "
          f"{len(reads['problems'])} problems; {reads['checks']} model checks' reads left to "
          f"verify-audit, which has their summaries")  # fmt: skip
    return 0 if not differences and not reads["problems"] else 1


def cmd_rebuild(args: argparse.Namespace) -> int:
    """Criterion 5's rebuild, for a fresh clone:
    check the run files against the manifest, restore the dev splits from OpenML, replay every
    final dev run of the system in this image, which must be built from each run's recipe, and
    rebuild the dev report from the records. No model is called: the call logs answer."""
    return rebuild.rebuild(args.system, args.role, args.on_current_code, derived_files())


def cmd_gate(args: argparse.Namespace) -> int:
    """The pilot's gate, judged from a version's run records:
    its 9 runs on electricity, mfeat-fourier and credit-g, the audit log, the prompt scan, and
    the replays and the last rebuild. It runs nothing, and adds its verdict to
    registry/gate.json."""
    root = data_root()
    harness = Harness(root)
    records = harness.records()
    mine = [r for r in final_records(records) if r.system == args.system
            and r.dataset_id in case_time.PILOT_DATASETS and r.seed in gate.SEEDS]  # fmt: skip
    scans = {r.run_id: criteria.score_in_prompts(r, root / "runs" / r.run_id)
             for r in mine if r.status == "scored"}  # fmt: skip
    summaries = sorted((root / "rebuilds").glob(f"{args.system}-*/summary.json"))
    rebuild = json.loads(summaries[-1].read_text()) if summaries else None
    replays = json.loads(REPLAYS.read_text())["measurements"] if REPLAYS.is_file() else []
    found = gate.judge(records, args.system, audit_events=harness.audit.events(), scans=scans,
                       replays=replays, rebuild=rebuild)  # fmt: skip
    if rebuild is not None:
        found["conditions"]["replay"]["found"]["rebuild_summary"] = str(
            summaries[-1].relative_to(root.parent)
        )
    found["measured"] = dt.datetime.now().isoformat(timespec="seconds")
    measure.save(GATE, found, note="docs/adr/0026-pilot-gate.md, docs/adr/0106")
    for name, c in found["conditions"].items():
        print(f"{'ok ' if c['ok'] else 'NO '} {name}: {json.dumps(c['found'])[:160]}")
    print(f"{args.system}: the gate {'passes' if found['passed'] else 'FAILS'}")
    return 0 if found["passed"] else steps.RECORDED


def cmd_freeze(args: argparse.Namespace) -> int:
    """v1's freeze. Without --confirm it runs the checklist's
    automated items and shows which of the three freeze checks passed on the current digests,
    and writes nothing. With --confirm, it writes registry/v1-freeze.json, once and final, only
    if every item passed and all three checks passed on exactly the digests it records."""
    return checks.freeze_v1(args.confirm)


def cmd_freeze_digests(args: argparse.Namespace) -> int:
    """The digests of everything that runs or scores the benchmark, as JSON."""
    print(json.dumps(freeze.digests(), indent=2))
    return 0


def cmd_freeze_check(args: argparse.Namespace) -> int:
    """One of the three checks a version passes before it is frozen, recorded
    in registry/freeze-checks.json with the digests it ran on. `gate`: the pilot's 9 runs again
    under the current harness, in their own folder, then the replay of the first to finish, all
    judged as the gate. `leak-suite`: v1's 80 dev leak cases again, in their own folder, as a
    breakage check: every case must run and end at its audit; the counts change nothing.
    `clone`: the last clone test's summary and the digests it ran on. `--system v2` runs v2's
    three checks, for v2's freeze record. --rehearsal marks a run
    that doesn't count at the freeze. --id resumes one that stopped."""
    root = data_root()
    system = versioned(args.system)
    team = args.system in TEAMS
    if args.check == "clone":
        return checks.clone_check(root, system, args.rehearsal, args.id)
    now = freeze.digests()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    check_id = args.id or "-".join(
        [*(["rehearsal"] if args.rehearsal else []), args.check, system, stamp]
    )
    folder = root / "freeze-checks" / check_id
    if args.check == "gate":
        result = (team_checks if team else checks).gate_check(root, folder, check_id, system)
    else:
        result = (team_checks if team else checks).leak_check(root, folder, system)
    if result is None:
        return steps.PAUSED
    after = freeze.digests()
    if after != now:
        result["passed"] = False
        result["digests_changed"] = freeze.changed(after, {"digests": now})
    entry = {"check": args.check.replace("-", "_"), "id": check_id, "system": system,
             "rehearsal": args.rehearsal, "digests": now, "commit": Harness(root).git_commit,
             "passed": result["passed"], "result": result,
             "measured": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    measure.save(freeze.CHECKS, entry, note="docs/adr/0107")
    kind = "rehearsal of the " if args.rehearsal else ""
    print(f"{system}: {kind}{args.check} check {'passed' if result['passed'] else 'FAILED'}")
    return 0 if result["passed"] else steps.RECORDED


def cmd_verify_audit(args: argparse.Namespace) -> int:
    root = data_root()
    harness = Harness(root)
    # every folder of runs, as the quick check's vault check reads them
    scored = {r.run_id for r in derived.all_records(root) if r.status == "scored"}
    checks = steps.scored_checks(root)
    found = test_reads.problems(harness.audit.events(), scored | checks)
    for problem in found:
        print(problem)
    print(f"{len(scored)} scored runs and {len(checks)} scored checks checked, "
          f"{len(found)} problems")  # fmt: skip
    return steps.RECORDED if found else 0
