"""Phase 2's pairs, run (docs/adr/0110): the dev calibration, the pair count, week 11's pairs,
and the dev trials of v2's code.

- **The calibration** runs on the frozen v1 and the v2 built on it, by the rule written before
  its first run: levels from the easiest, one at a time, until one qualifies.
- **The pair count** comes from the calibration's rates at its chosen level and the case time.
- **Week 11** runs the count's benchmark pairs under v2's freeze record, then the analysis.
- **A trial** is one half of one pair on dev. Its outcome sets nothing.
- **A rehearsal** runs one level's 18 pairs per system on dev, on v1's current version, before
  the freeze, in its own folder (docs/adr/0116). It is recorded as a rehearsal and sets nothing.

Each stage is resumable: a case already run isn't run again.
"""

from __future__ import annotations

import datetime as dt
import json
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentic_ml.agents import ollama
from agentic_ml.agents.systems import agent, memory_mode
from agentic_ml.data import registry, split
from agentic_ml.data.pairs import Half
from agentic_ml.evaluation import ceiling
from agentic_ml.harness import freeze, measure, steps
from agentic_ml.harness.runner import Harness
from agentic_ml.harness.versions import versioned
from agentic_ml.paths import (
    CALIBRATION,
    PAIR_COUNT,
    PAIR_REHEARSALS,
    PAIRS,
    V2_TRIALS,
    WEEK11_PAIRS,
    data_root,
)
from agentic_ml.team import analysis, cases, pairs, plan


def hosts_of(role: str) -> list[int]:
    """The pairs' hosts: the role's datasets outside the ceiling (docs/adr/0015)."""
    return [
        d["did"] for d in registry.load_datasets(role) if d["did"] not in ceiling.excluded(role)
    ]


def summaries(folder: Path) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Each case run in `folder`, by its key."""
    found = {}
    for path in sorted(folder.glob("*/summary.json")):
        s = json.loads(path.read_text())
        found[(s["system"], s["dataset"], s["seed"], s["level"], s.get("wording", 0),
               s["half"])] = s  # fmt: skip
    return found


def run_pairs(harness: Harness, planned: Sequence[plan.PairCase], folder: Path,
              root: Path) -> bool:  # fmt: skip
    """Run the cases not yet run, in order. False if a pause stopped them."""
    settings = agent("v1").model
    done = summaries(folder)
    for case in planned:
        if case.key() in done:
            continue
        if steps.paused(harness):
            return False
        stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
        name = f"{case.system}-{case.did}-s{case.seed}-l{case.level}-w{case.wording}-{case.half}"
        ollama.unload_all()
        found = cases.run_case(case.system, settings, did=case.did, half=case.half,
                               seed=case.seed, level=case.level, wording=case.wording,
                               root=root, out=folder / f"{name}-{stamp}",
                               memory=memory_mode())  # fmt: skip
        by_auditor, by_agent = cases.flags(found)
        print(f"{name}: handled {found['handled']}, auditor flagged {by_auditor}, agent "
              f"flagged {by_agent}, kept {found['kept']}, {found['laptop_seconds']:.0f} s",
              flush=True)  # fmt: skip
    return True


def report(found: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The pair scores, each half's rate, the hosts, the tests and v1's failures."""
    by_system = {s: [c for c in found if c["system"] == s] for s in plan.SYSTEMS}
    outcomes = {s: analysis.handled_pairs(c) for s, c in by_system.items()}
    hosts = analysis.by_host(found)
    failed = [c for c in by_system["v1"] if c["half"] == "after" and c["handled"] is False]
    v1_flagged = [c for c in by_system["v1"] if c["flagged"]]
    return {
        "systems": {s: analysis.rates(c) for s, c in by_system.items()},
        # a pair with a half missing or never committed isn't scored (analysis.handled_pairs)
        "unscored_pairs": {s: len({analysis.pair_key(c) for c in by_system[s]})
                           - len(outcomes[s]) for s in plan.SYSTEMS},
        # v1's flags drop nothing (docs/adr/0097): any flagged column it left out is counted
        "v1_drops_a_flagged_column": {
            "cases": sorted(c["case_id"] for c in v1_flagged if c.get("kept") is False),
            "of_flagged": len(v1_flagged)},
        "mcnemar": analysis.mcnemar(outcomes["v1"], outcomes["v2"]),
        # beside it, not instead: a half that ended uncommitted counts as not handled
        "mcnemar_unfinished_as_misses": analysis.mcnemar(
            *(analysis.handled_pairs(by_system[s], unfinished_as_misses=True)
              for s in ("v1", "v2"))),
        "hosts": hosts, "sign_test": analysis.sign_test(hosts),
        "v1_after_failures": {"misses": sum(not c["flagged"] for c in failed),
                              "reversals": sum(bool(c["reversal"]) for c in failed)},
        "flags": {s: {"auditor": sum(cases.flags(c)[0] is True for c in by_system[s]),
                      "agent": sum(cases.flags(c)[1] is True for c in by_system[s]),
                      "cases": len(by_system[s])} for s in plan.SYSTEMS},
        "masked": {"cases": sum(bool(c.get("masked")) for c in found), "of": len(found)},
        "mean_case_seconds": round(statistics.mean(c["laptop_seconds"] for c in found), 1)
        if found else None,
    }  # fmt: skip


def calibrate() -> int:
    """The dev calibration, level by level, until one qualifies. Writes
    registry/pair-calibration.json."""
    root = data_root()
    steps.served_as_recorded()
    harness = Harness(root)
    folder = root / PAIRS / "calibrate"
    if freeze.load() is None:
        print("the calibration runs only on the frozen v1 (docs/adr/0110)")
        return 1
    hosts = hosts_of("dev")
    manifest = split.load_manifest()
    for did in hosts:
        steps.restore_train(next(d for d in registry.load_datasets("dev") if d["did"] == did),
                            manifest, root)  # fmt: skip
    while True:
        found = list(summaries(folder).values())
        by_level: dict[tuple[float, int], dict[str, float | None]] = {}
        for level in pairs.LEVELS:
            for wording in range(len(pairs.WORDINGS)):
                mine = [c for c in found if (c["level"], c.get("wording", 0)) == (level, wording)]
                if len(mine) == 4 * len(hosts) * len(plan.CALIBRATION_SEEDS):
                    by_level[(level, wording)] = {s: analysis.rates(
                        [c for c in mine if c["system"] == s])["handled"]
                        for s in plan.SYSTEMS}  # fmt: skip
        chosen = analysis.calibrate(by_level, pairs.LEVELS, len(pairs.WORDINGS))
        if "next" not in chosen:
            break
        level, wording = chosen["next"]
        print(f"calibration: level {level}, description level {wording}", flush=True)
        with harness.locked():
            if not run_pairs(harness, plan.calibration(hosts, level, wording), folder, root):
                return steps.PAUSED
    pick = [c for c in found if (c["level"], c.get("wording", 0))
            == (chosen["level"], chosen["wording"])]  # fmt: skip
    entry = {"rule": "docs/adr/0110", "hosts": hosts, "chosen": chosen,
             "by_level": {f"{k[0]}/{k[1]}": v for k, v in by_level.items()},
             "at_the_chosen_level": report(pick)}  # fmt: skip
    CALIBRATION.write_text(json.dumps(entry, indent=2) + "\n")
    print(f"chose signal level {chosen['level']}, description level {chosen['wording']}"
          + ("" if chosen["qualified"] else f": {chosen['note']}"))  # fmt: skip
    return 0


def rehearsal_checks(folder: Path) -> dict[str, list[str]]:
    """The two checks that let a rehearsal's pairs count as the calibration (docs/adr/0119,
    step g), as the cases that break each, from their traces:

    - the auditor's flag and the flag of v1's agent inside v2 are recorded apart: each case's
      record of them is what the auditor's trace and the agent's trace each show;
    - where the auditor kept the planted column, v1's agent ran past its baseline model until it
      committed its features."""
    apart, past = [], []
    for path in sorted(folder.glob("*/summary.json")):
        s = json.loads(path.read_text())
        if s["system"] != "v2":
            continue
        case = path.parent
        audit = cases.last_audit(case / "auditor" / "train" / "trace.jsonl")
        by_auditor = None if audit is None else s["column"] in audit["result"]["flagged"]
        own = cases.last_audit(case / "train" / "trace.jsonl")
        by_agent = None if by_auditor or own is None else s["column"] in own["result"]["flagged"]
        if cases.flags(s) != (by_auditor, by_agent):
            apart.append(case.name)
        if by_auditor is False:
            trace = (case / "train" / "trace.jsonl").read_text().splitlines()
            tools = [json.loads(line)["tool"] for line in trace]
            if not (s["committed"] and "baseline" in tools and cases.STOP in tools
                    and tools.index("baseline") < tools.index(cases.STOP)):  # fmt: skip
                past.append(case.name)
    return {"flags_apart": apart, "agent_past_baseline": past}


def calibration_from_rehearsal(rehearsal_id: str) -> int:
    """The rehearsal's pairs at the easiest level as the calibration (docs/adr/0119, step g):
    only if both checks hold on every case, every case of the level is there, and the level
    qualifies by the calibration's rule. Runs nothing. Writes registry/pair-calibration.json."""
    folder = data_root() / PAIRS / rehearsal_id
    found = list(summaries(folder).values())
    hosts = hosts_of("dev")
    expected = 4 * len(hosts) * len(plan.CALIBRATION_SEEDS)
    level = (pairs.LEVELS[0], 0)
    mine = [c for c in found if (c["level"], c.get("wording", 0)) == level]
    if len(mine) != expected:
        print(f"{rehearsal_id} has {len(mine)} of the easiest level's {expected} cases")
        return 1
    broken = rehearsal_checks(folder)
    if any(broken.values()):
        print(f"the rehearsal can't count as the calibration: {json.dumps(broken)}")
        return 1
    by_level: dict[tuple[float, int], dict[str, float | None]] = {
        level: {s: analysis.rates([c for c in mine if c["system"] == s])["handled"]
                for s in plan.SYSTEMS}}  # fmt: skip
    chosen = analysis.calibrate(by_level, pairs.LEVELS, len(pairs.WORDINGS))
    if not chosen.get("qualified"):
        print(f"the easiest level doesn't qualify: {json.dumps(chosen)}; run the calibration")
        return 1
    entry = {"rule": "docs/adr/0110", "from_rehearsal": rehearsal_id,
             "why": "docs/adr/0120", "checks": broken, "hosts": hosts, "chosen": chosen,
             "by_level": {f"{k[0]}/{k[1]}": v for k, v in by_level.items()},
             "at_the_chosen_level": report(mine)}  # fmt: skip
    CALIBRATION.write_text(json.dumps(entry, indent=2) + "\n")
    print(f"the calibration is {rehearsal_id}'s: signal level {chosen['level']}, description "
          f"level {chosen['wording']}; handled {json.dumps(by_level[level])}")  # fmt: skip
    return 0


def week11() -> int:
    """The pair count's benchmark pairs, under v2's freeze record, then the analysis. Writes
    registry/pairs-week11.json."""
    root = data_root()
    steps.served_as_recorded()
    harness = Harness(root)
    folder = root / PAIRS / "week11"
    try:
        freeze.require("benchmark", freeze.digests(), system="pairs-v1")  # v2's record (0113)
    except freeze.NotFrozen as refused:
        print(refused)
        return 1
    if not PAIR_COUNT.is_file():
        print("no pair count: run pair-count after the calibration (docs/adr/0110)")
        return 1
    count = json.loads(PAIR_COUNT.read_text())
    hosts = hosts_of("benchmark")
    planned = plan.week11(hosts, count["pairs"], count["level"], count["wording"])
    with harness.locked():
        if not run_pairs(harness, planned, folder, root):
            return steps.PAUSED
    return week11_report()


def week11_report() -> int:
    """The analysis of week 11's pairs, from their tracked summaries alone, so the quick check
    regenerates it (docs/adr/0119, section 4). Writes registry/pairs-week11.json, one
    measurement each time."""
    count = json.loads(PAIR_COUNT.read_text())
    found = list(summaries(data_root() / PAIRS / "week11").values())
    entry = {"rule": "docs/adr/0110", "count": count, "hosts": hosts_of("benchmark"),
             **report(found),
             "measured": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    measure.save(WEEK11_PAIRS, entry, note="docs/adr/0110, docs/adr/0119: week 11's pairs")
    print(json.dumps(entry["mcnemar"]), json.dumps(entry["sign_test"]))
    return 0


def pair_count(hours: float, case_minutes: float | None) -> int:
    """The smallest count with 80% power for the exact McNemar test that fits week 11's hours,
    or the count the hours allow, reported with a confidence interval, as the charter says.
    Writes registry/pair-count.json."""
    if not CALIBRATION.is_file():
        print("no calibration yet: run pair-stage --stage calibrate")
        return 1
    calibration = json.loads(CALIBRATION.read_text())
    at = calibration["at_the_chosen_level"]
    p1, p2 = at["systems"]["v1"]["handled"], at["systems"]["v2"]["handled"]
    minutes = case_minutes or 2 * at["mean_case_seconds"] / 60  # a benchmark case: twice
    hours_per_pair = 4 * minutes / 60
    found = analysis.pair_count(p1, p2, hours_per_pair, hours)
    entry = {**found, "level": calibration["chosen"]["level"],
             "wording": calibration["chosen"]["wording"], "dev_rates": {"v1": p1, "v2": p2},
             "case_minutes": round(minutes, 2), "hours": hours}  # fmt: skip
    PAIR_COUNT.write_text(json.dumps(entry, indent=2) + "\n")
    print(json.dumps(entry))
    return 0


def trial(system: plan.System, did: int, half: Half, seed: int, level: float,
          wording: int) -> int:  # fmt: skip
    """One half of one pair, for v1 or v2, on a dev training split, until the run commits its
    feature set. Nothing is scored and no test file is touched. Each case goes in
    data/v2-trials/."""
    model = agent("v1").model
    hosts = {d["did"] for d in registry.load_datasets("dev")} - ceiling.excluded("dev")
    if did not in hosts:
        print(f"the dev pairs go in the dev datasets outside the ceiling (ADR 0015): "
              f"{sorted(hosts)}")  # fmt: skip
        return 1
    steps.served_as_recorded()
    root = data_root()
    entry = next(d for d in registry.load_datasets("dev") if d["did"] == did)
    steps.restore_train(entry, split.load_manifest(), root)
    now = dt.datetime.now()
    case = f"{system}-{did}-s{seed}-l{level}-w{wording}-{half}"
    out = root / V2_TRIALS / f"{case}-{now:%Y%m%d-%H%M%S}"
    with Harness(root).locked():
        ollama.unload_all()
        try:
            summary = cases.run_case(
                system, model, did=did, half=half, seed=seed, level=level,
                wording=wording, root=root, out=out, memory=memory_mode(),
            )  # fmt: skip
        except pairs.NoRoom as error:
            print(f"not planted: {error}")
            return 1
    print(json.dumps(summary, indent=2))
    return 0


def rehearse(given_id: str | None = None) -> int:
    """The pairs at the easiest level, signal 0.5 and description 0: 3 pairs on each dev host
    outside the ceiling, 18 per system, on v1's current version and the v2 built on it. Its own
    folder, data/pairs/<id>, so the calibration never counts it. Resumable with its id. Recorded
    in registry/pair-rehearsals.json as a rehearsal (docs/adr/0116)."""
    root = data_root()
    steps.served_as_recorded()
    v1 = versioned("v1")
    level, wording = pairs.LEVELS[0], 0
    check_id = given_id or f"rehearsal-{v1}-l{level}-w{wording}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    folder = root / PAIRS / check_id
    hosts = hosts_of("dev")
    manifest = split.load_manifest()
    for did in hosts:
        steps.restore_train(next(d for d in registry.load_datasets("dev") if d["did"] == did),
                            manifest, root)  # fmt: skip
    harness = Harness(root)
    with harness.locked():
        if not run_pairs(harness, plan.calibration(hosts, level, wording), folder, root):
            return steps.PAUSED
    found = list(summaries(folder).values())
    entry = {"id": check_id, "rehearsal": True, "v1": v1, "v2_on": v1, "level": level,
             "wording": wording, "hosts": hosts, "cases": len(found), **report(found),
             "laptop_hours": round(sum(c["laptop_seconds"] for c in found) / 3600, 2),
             "measured": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    if PAIR_REHEARSALS.is_file():  # run again, it replaces its own entry (ADR 0116)
        kept = [e for e in json.loads(PAIR_REHEARSALS.read_text())["measurements"]
                if e["id"] != check_id]  # fmt: skip
        PAIR_REHEARSALS.write_text(json.dumps({"measurements": kept}) + "\n")
    measure.save(PAIR_REHEARSALS, entry, note="docs/adr/0116: a rehearsal, which sets nothing")
    for system, r in entry["systems"].items():
        print(f"{system}: {r['pairs']} pairs, handled {r['handled']}, before {r['before']}, "
              f"after {r['after']}")  # fmt: skip
    print(f"v1's failures after: {entry['v1_after_failures']}; masked {entry['masked']}")
    print(f"flags on the planted column (only the auditor's bind): {entry['flags']}")
    return 0
