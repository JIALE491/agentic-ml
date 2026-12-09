"""A version takes an older version's runs only when all of them replay exactly on its code.

An exact replay means every request the newer code sent was the one the older code sent, so
the model's replies come from the same distribution, and the older runs are a fair sample of
the newer version. The evidence is an `agentic-ml rebuild --on-current-code` folder: its summary
names the older system, the newer code's digest, and every final dev run of the older system,
each replayed exactly with no reply given by order.

The version file records what a version took, with the rebuild folder that shows it. Every
reader checks that folder again, so a hand edit of the version file can't make runs count.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import registry
from agentic_ml.evaluation.outcomes import final_records
from agentic_ml.harness.runner import Harness
from agentic_ml.harness.versions import name, v1_code_digest, versioned
from agentic_ml.paths import GATE, REPO_ROOT, V1_VERSIONS, data_root, shown


class NotTaken(RuntimeError):
    """A version's record says it took runs that its evidence doesn't show replaying exactly."""


def problems(
    version: Mapping[str, Any], older: str, folder: Path, records: Sequence[RunRecord],
    dev_datasets: Sequence[int],
) -> list[str]:  # fmt: skip
    """Why `version` can't take `older`'s dev runs, from the rebuild in `folder`; none if it
    can."""
    path = folder / "summary.json"
    if not path.is_file():
        return [f"no rebuild summary in {folder}"]
    s = json.loads(path.read_text())
    found = []
    on = s.get("on_code") or {}
    if s.get("system") != older or s.get("role") != "dev":
        found.append(f"the rebuild is of {s.get('system')}'s {s.get('role')} runs, not {older}'s "
                     "dev runs")  # fmt: skip
    if on.get("code_digest") != version["code_digest"]:
        found.append(f"the rebuild ran on code {str(on.get('code_digest'))[:8]}, not "
                     f"{name(version)}'s {version['code_digest'][:8]}")  # fmt: skip
    ids = sorted(r.run_id for r in final_records(records)
                 if r.system == older and r.dataset_id in dev_datasets)  # fmt: skip
    if not ids:
        found.append(f"{older} has no final dev runs")
    if not s.get("runs") == s.get("passed") == s.get("exact") == len(ids):
        found.append(f"{s.get('exact')} of {s.get('runs')} replays exact, {s.get('passed')} "
                     f"passed, for {len(ids)} final dev runs")  # fmt: skip
    missing = [i for i in ids if not (folder / i).is_dir()]
    if missing:
        found.append(f"not replayed: {', '.join(missing)}")
    return found


def taken(
    versions: Sequence[Mapping[str, Any]], records: Sequence[RunRecord],
    dev_datasets: Sequence[int], root: Path,
) -> dict[str, str]:  # fmt: skip
    """Each version that took an older one's runs, by name: {"v1.v12": "v1.v11"}. Raises
    NotTaken if a version's evidence doesn't hold."""
    found = {}
    for version in versions:
        took = version.get("takes_runs_of")
        if not took:
            continue
        folder = root.parent / took["rebuild"]
        wrong = problems(version, took["system"], folder, records, dev_datasets)
        if wrong:
            raise NotTaken(f"{name(version)} can't take {took['system']}'s runs: "
                           + "; ".join(wrong))  # fmt: skip
        found[name(version)] = took["system"]
    return found


def chain(system: str, took: Mapping[str, str]) -> list[str]:
    """The names whose runs count as `system`'s: its own, then those it took, oldest last."""
    names = [system]
    while names[-1] in took:
        names.append(took[names[-1]])
    return names


def taker(system: str, versions: Sequence[Mapping[str, Any]], took: Mapping[str, str]) -> str:
    """The newest version whose runs include `system`'s: `system` itself if none took them."""
    for version in reversed(versions):
        if system in chain(name(version), took):
            return name(version)
    return system


def taken_runs(records: Sequence[RunRecord]) -> dict[str, str]:
    """Each v1 version that took an older one's dev runs, checked again against its rebuild."""
    dev = [d["did"] for d in registry.load_datasets("dev")]
    versions = json.loads(V1_VERSIONS.read_text())["versions"]
    return taken(versions, records, dev, data_root())


def reported_v1(final: Sequence[RunRecord]) -> str:
    """The v1 version the dev report shows: the latest one with dev runs of its own, or taken
    from an older version whose runs all replayed exactly on its code."""
    versions = json.loads(V1_VERSIONS.read_text())["versions"]
    systems = {r.system for r in final}
    took = taken_runs(final)
    for version in reversed(versions):
        if systems & set(chain(name(version), took)):
            return name(version)
    return versioned("v1")


def as_reported(final: Sequence[RunRecord], system: str) -> list[RunRecord]:
    """The records, with the runs `system` took recorded under its name."""
    names = chain(system, taken_runs(final))[1:]
    return [r.model_copy(update={"system": system}) if r.system in names else r for r in final]


def gate_fallback() -> dict[str, Any] | None:
    """The freeze's fallback: the last version whose gate passed in
    registry/gate.json, or the newest version that took its runs and its gate verdict with
    them, with its code digest and model from registry/v1-versions.json."""
    if not GATE.is_file():
        return None
    passed = [m for m in json.loads(GATE.read_text())["measurements"] if m["passed"]]
    if not passed:
        return None
    judged = passed[-1]["system"]
    versions = json.loads(V1_VERSIONS.read_text())["versions"]
    system = taker(judged, versions, taken_runs(Harness(data_root()).records()))
    version = next((v for v in versions if name(v) == system), None)
    if version is None:
        return None
    evidence = f"registry/gate.json, {passed[-1]['measured']}"
    if system != judged:
        evidence += f", {judged}'s verdict, taken with its runs (docs/adr/0111)"
    return {
        "system": system,
        "version": int(version["version"]),
        "model": version["model"],
        "code_digest": version["code_digest"],
        "gate": {"passed": True, "evidence": evidence},
    }


def take_runs(of: str, rebuild: str | None = None) -> int:
    """Record that v1's current version takes an older version's dev runs, and its gate verdict
    with them. Only when every final dev run of the older version replayed
    exactly on the current code, as an `agentic-ml rebuild --on-current-code` folder shows, and
    the current version has no dev runs of its own."""
    root = data_root()
    records = Harness(root).records()
    entry = json.loads(V1_VERSIONS.read_text())
    current = entry["versions"][-1]
    system = name(current)
    dev = [d["did"] for d in registry.load_datasets("dev")]
    if v1_code_digest() != current["code_digest"]:
        print(f"the working tree's v1 code isn't {system}'s")
        return 1
    own = [r.run_id for r in final_records(records) if r.system == system and r.dataset_id in dev]
    if own:
        print(f"{system} has dev runs of its own: {', '.join(own[:3])}...")
        return 1
    folders = sorted((root / "rebuilds").glob(f"on-{system}-{of}-*"))
    folder = Path(rebuild) if rebuild else (folders[-1] if folders else None)
    if folder is None:
        print(f"no rebuild of {of}'s runs on {system}'s code: run `agentic-ml rebuild "
              f"--system {of} --on-current-code` first")  # fmt: skip
        return 1
    folder = folder if folder.is_absolute() else REPO_ROOT / folder
    wrong = problems(current, of, folder, records, dev)
    if wrong:
        for problem in wrong:
            print(f"NO  {problem}")
        print(f"{system} can't take {of}'s runs")
        return 1
    current["takes_runs_of"] = {"system": of, "rebuild": str(folder.relative_to(REPO_ROOT)),
                                "rule": "docs/adr/0111"}  # fmt: skip
    V1_VERSIONS.write_text(json.dumps(entry, indent=2) + "\n")
    print(f"{system} takes {of}'s dev runs and its gate verdict: every one replayed exactly "
          f"on its code ({shown(folder)})")  # fmt: skip
    return 0
