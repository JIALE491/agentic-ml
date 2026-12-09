"""v2's leak suite: its auditor on the same cases as v1's (docs/adr/0110).

Its flags are v2's audit, which the harness enforces, so criterion 2 counts them as v1's are
counted. The benchmark suite waits for v2's freeze.
"""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from agentic_ml.agents import ollama
from agentic_ml.agents.systems import agent
from agentic_ml.data import leaks, registry, split
from agentic_ml.harness import freeze, leak_cases, steps
from agentic_ml.harness.runner import Harness
from agentic_ml.paths import V2_LEAK_SUITES, data_root
from agentic_ml.team import leak_cases as team_leaks


def run_suite(suite: str) -> int:
    """Run v2's cases of `suite` not yet run, then score them. Writes
    registry/leak-suite-v2-<suite>.json."""
    if suite == "benchmark":
        try:
            freeze.require("benchmark", freeze.digests(), system="v2")
        except freeze.NotFrozen as refused:
            print(refused)
            return 1
    root = data_root()
    harness = Harness(root)
    manifest = split.load_manifest()
    datasets = sorted(d["did"] for d in registry.load_datasets(suite))
    settings = agent("v1").model
    if not datasets:
        print(f"the {suite} suite has no datasets")
        return 1
    ollama.check_served(settings.name, *steps.measured_as(root, settings.name))
    with harness.locked():
        for _ in range(2):  # a case the harness stopped gets its second try (ADR 0122)
            for did in datasets:
                train = None
                for kind in leaks.KINDS:
                    for role in leaks.ROLES:
                        tries = [t for t in steps.leak_case_summaries(root)
                                 if steps.case_key(t) == ("v2", did, kind, role)]  # fmt: skip
                        if any(not steps.stopped(t) for t in tries) or len(tries) >= 2:
                            continue
                        if steps.paused(harness):
                            return steps.PAUSED
                        if train is None:
                            split.verify(manifest[did], root, only=("train",))
                            train = pd.read_parquet(split.split_paths(did, root).train)
                        out = (
                            root
                            / "leaks"
                            / f"v2-{did}-{kind}-{role}-{dt.datetime.now():%Y%m%d-%H%M%S}"
                        )
                        found = team_leaks.run_case(settings, train, did=did, kind=kind, role=role,
                                                    out=out)  # fmt: skip
                        print(f"v2 {did:>6}  {kind:<8}{role:<6} flagged {found['flagged']}, real "
                              f"{found['real_flagged']}  {found['ended']}", flush=True)  # fmt: skip
    latest = [t for k, t in {steps.case_key(t): t for t in steps.leak_case_summaries(root)}.items()
              if k[0] == "v2" and k[1] in datasets]  # fmt: skip
    expected = len(datasets) * len(leaks.KINDS) * len(leaks.ROLES)
    if len(latest) != expected:
        print(f"v2 has {len(latest)} of {expected} cases: run leak-suite again")
        return 1
    result = leak_cases.score(latest)
    V2_LEAK_SUITES[suite].write_text(json.dumps({
        "rules": ["docs/adr/0074-every-flag-counts.md", "docs/adr/0110"], "datasets": datasets,
        "system": "v2", "result": result,
        "measured": dt.datetime.now().isoformat(timespec="seconds")}, indent=2) + "\n")  # fmt: skip
    print(f"v2 caught {result['caught']}/{result['leaks']}; false alarms "
          f"{result['false_alarms']}")  # fmt: skip
    return 0
