"""The leak suites (0074, 0082, 0104): every case for v1 under its version
and for the no-LLM baseline's fixed rule, run until each ends at its audit, then criterion 2's
counts for each.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from agentic_ml.agents import ollama
from agentic_ml.agents.systems import (
    agent,
    memory_mode,
)
from agentic_ml.data import leaks, registry, split
from agentic_ml.harness import (
    freeze,
    leak_cases,
    steps,
)
from agentic_ml.harness.runner import (
    Harness,
)
from agentic_ml.harness.versions import (
    versioned,
)
from agentic_ml.paths import (
    LEAK_SUITE,
    LEAK_SUITES,
    data_root,
)

LEAK_SYSTEMS = ("v1", "nollm")  # the systems a leak suite runs


def run_suite(suite: str, systems: Sequence[str]) -> int:
    """The dev leak suite: every case for v1, under its
    version and on its model, and for the no-LLM baseline's fixed rule, then
    criterion 2's thresholds for each. A case that stopped for the harness runs
    once more. Resumable. `--suite validation` runs the same cases on the validation datasets,
    which judge what was tuned on dev. `--suite benchmark` is criterion 2's
    suite: the same cases on the 20 benchmark datasets, 100 leaks and 100 decoys,
    refused before v1's freeze like every benchmark run. Writes
    registry/leak-suite.json, registry/leak-suite-validation.json or
    registry/leak-suite-benchmark.json."""
    if suite == "benchmark":
        try:
            freeze.require("benchmark", freeze.digests())  # before any benchmark data is read
        except freeze.NotFrozen as refused:
            print(refused)
            return 1
    root = data_root()
    harness = Harness(root)
    manifest = split.load_manifest()
    dev = sorted(d["did"] for d in registry.load_datasets(suite))
    if not dev:
        print(f"no {suite} datasets: run draw-validation and split first")
        return 1
    settings = agent("v1").model
    with harness.locked():
        fixed = versioned(leak_cases.NOLLM)  # the rule's version too
        for system in (versioned("v1"), fixed):
            if system.split(".")[0] not in systems:
                continue
            model = None if system == fixed else settings
            if model is not None:
                ollama.check_served(model.name, *steps.measured_as(root, model.name))
            for did in dev:
                train = None
                for kind in leaks.KINDS:
                    for role in leaks.ROLES:
                        tries = [s for s in steps.leak_case_summaries(root) if steps.case_key(s)
                                 == (system, did, kind, role)]  # fmt: skip
                        if any(not steps.stopped(t) for t in tries) or len(tries) >= 2:
                            continue
                        if steps.paused(harness):
                            return steps.PAUSED
                        if train is None:
                            split.verify(manifest[did], root)
                            train = pd.read_parquet(split.split_paths(did, root).train)
                        stem = f"{system}-{did}-{kind}-{role}"
                        out = root / "leaks" / f"{stem}-{dt.datetime.now():%Y%m%d-%H%M%S}"
                        summary = leak_cases.run_case(
                            system, model, train, did=did, kind=kind, role=role, out=out,
                            memory=memory_mode(),
                        )  # fmt: skip
                        print(f"{system:<8}{did:>6}  {kind:<8}{role:<6} flagged "
                              f"{summary['flagged']}, real {summary['real_flagged']}  "
                              f"{summary['ended']}  {summary['wall_seconds']:.0f} s",
                              flush=True)  # fmt: skip
    return suite_results(root, dev, LEAK_SUITES[suite], systems)


def suite_results(
    root: Path, dev: Sequence[int], out: Path = LEAK_SUITE, systems: Sequence[str] = LEAK_SYSTEMS
) -> int:
    """Each system's score. The registry file is written only when both systems ran."""
    latest = {steps.case_key(s): s for s in steps.leak_case_summaries(root)}  # each case's last try
    v1 = versioned("v1")
    expected = len(dev) * len(leaks.KINDS) * len(leaks.ROLES)
    results = {}
    for system in (v1, versioned(leak_cases.NOLLM)):
        if system.split(".")[0] not in systems:
            continue
        mine = [s for key, s in latest.items() if key[0] == system and key[1] in dev]
        if len(mine) != expected:
            print(f"{system} has {len(mine)} of {expected} cases: run leak-suite again")
            return 1
        results[system] = leak_cases.score(mine)
    if v1 not in results:  # the no-LLM rule alone: its score, and no registry file
        for system, r in results.items():
            print(f"{system:<8} caught {r['caught']}/{r['leaks']}; false alarms "
                  f"{r['false_alarms']}: {r['decoys_flagged']} of {r['decoys']} decoys and "
                  f"{r['real_flagged']} real columns")  # fmt: skip
        return 0
    meets = results[v1]["meets"]
    payload = {
        "rules": ["docs/adr/0069-the-dev-leak-suite.md",
                  "docs/adr/0073-v1s-model-for-the-laptop.md",
                  "docs/adr/0074-every-flag-counts.md",
                  "docs/adr/0082-a-validation-leak-suite.md"],
        "thresholds": {"catch": leak_cases.CATCH,
                       "false_alarms_per_decoy": leak_cases.FALSE_ALARMS},
        "datasets": list(dev),
        "v1": v1,
        "model": agent("v1").model.name,
        "systems": results,
        "v1_meets": meets,
        "first_fix": None if meets else "v1's audit (docs/adr/0073)",
        "measured": dt.datetime.now().isoformat(timespec="seconds"),
    }  # fmt: skip
    out.write_text(json.dumps(payload, indent=2) + "\n")
    for system, r in results.items():
        print(f"{system:<8} caught {r['caught']}/{r['leaks']} ({r['catch_rate']:.0%}); false "
              f"alarms {r['false_alarms']}: {r['decoys_flagged']} of {r['decoys']} decoys and "
              f"{r['real_flagged']} real columns ({r['false_alarm_rate']:.0%} of the decoys); "
              f"unfinished {r['unfinished']}: {'meets' if r['meets'] else 'misses'} "
              "criterion 2")  # fmt: skip
    where = {LEAK_SUITE: "dev", LEAK_SUITES["benchmark"]: "the benchmark"}.get(
        out, "the validation suite"
    )
    print(f"{v1} meets criterion 2 on {where}" if meets else
          f"{v1} misses criterion 2 on {where}: improving its audit is v1's first fix")  # fmt: skip
    return 0
