"""The rebuild (0108): a system's final runs replayed on this checkout's
image, then the reports they feed regenerated and compared with their committed copies. With
on_current_code, an earlier version's runs replayed on this version's v1 code, each of which
must be the recorded request exactly.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from agentic_ml.data import registry, split
from agentic_ml.harness import (
    derived,
    replay,
    steps,
)
from agentic_ml.harness.runner import (
    Harness,
)
from agentic_ml.harness.versions import (
    v1_code_digest,
    v1_version,
    versioned,
)
from agentic_ml.paths import (
    DATA_MANIFEST,
    REPO_ROOT,
    V1_VERSIONS,
    data_root,
)
from agentic_ml.sandbox import docker

# A team's replay, by system: team/replay.py registers v2's, so the harness imports nothing
# from `team` (docs/conventions.md). Every other system replays with v1's.
REPLAYERS: dict[str, Callable[..., dict[str, Any]]] = {}


def rebuild(
    system: str, role: str, on_current_code: bool,
    derived_files: Sequence[tuple[str, tuple[Path, ...], Callable[[], int]]],
) -> int:  # fmt: skip
    """Criterion 5's rebuild, for a fresh clone:
    check the run files against the manifest, restore the dev splits from OpenML, replay every
    final dev run of the system in this image, which must be built from each run's recipe, and
    rebuild the dev report from the records. No model is called: the call logs answer."""
    root = data_root()
    problems = derived.manifest_problems(root)
    if problems:
        print(f"{len(problems)} run files don't match {DATA_MANIFEST.name}: {problems[:5]}")
        return 1
    print(f"every file in {DATA_MANIFEST.name} matches")
    datasets = registry.load_datasets(role)
    manifest = split.load_manifest()
    for entry in datasets:
        if role == "dev":
            steps.restore_split(entry, manifest, root)
        else:  # a replay reads no test file, so the benchmark's never come back
            steps.restore_train(entry, manifest, root)
    docker.check_image()
    harness = Harness(root)
    dev = {d["did"] for d in datasets}
    runs = sorted((r for r in harness.records() if r.system == system and r.role == role
                   and r.status in ("scored", "failed") and r.dataset_id in dev),
                  key=lambda r: (r.started, r.run_id))  # fmt: skip
    if not runs:
        print(f"{system} has no final {role} runs")
        return 1
    image, here = docker.recipe(), v1_code_digest()
    stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    on_code = None
    if on_current_code:  # an earlier version's runs on this version's code
        current = v1_version(V1_VERSIONS)
        if here != current["code_digest"]:
            print(f"v1's code here is {here[:8]}, not version {current['version']}'s")
            return 1
        on_code = {"system": versioned("v1"), "code_digest": here}
    name = f"on-{on_code['system']}-{system}-{stamp}" if on_code else f"{system}-{stamp}"
    out_root = root / "rebuilds" / name
    began, reports = dt.datetime.now(), []
    with harness.locked():
        for i, record in enumerate(runs, 1):
            out = out_root / record.run_id
            recipe = replay.run_recipe(record, steps.lockfile_at)
            lockfile_by = None
            if on_code:  # the run's own recipe, but for v1's code, which is this version's
                recipe, lockfile_by = replay.on_current_code(
                    record, recipe, here, image, steps.sandbox_requirements_at,
                    steps.sandbox_requirements_digest())  # fmt: skip
            docker.clear_failure()
            try:
                replayer = REPLAYERS.get(record.system.partition(".")[0], replay.replay)
                report = replayer(record, root / "runs" / record.run_id, out, root, recipe,
                                  image, here)  # fmt: skip
                if on_code:  # every request must be the recorded one: nothing changed
                    report["runs_code"] = record.code_digest
                    report["lockfile_by"] = lockfile_by
                    report["matches"] = bool(report["matches"] and report["exact"]
                                             and report["answered_by_order"] == 0)  # fmt: skip
            except replay.CannotReplay as reason:
                report = {"run_id": record.run_id, "matches": False, "refused": str(reason)}
                out.mkdir(parents=True, exist_ok=True)
            except Exception as error:  # the harness's or Docker's, not the run's: recorded as
                # that run's failure, loudly, and the rebuild goes on
                report = {"run_id": record.run_id, "matches": False,
                          "refused": f"harness error: {error!r}"}  # fmt: skip
                out.mkdir(parents=True, exist_ok=True)
            report.setdefault("container", docker.last_failure())  # v2's replay doesn't add it
            (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            reports.append(report)
            said = report.get("refused") or (
                f"exact {report['exact']}, largest difference {report['largest_difference']:.2g}, "
                f"{report['answered_by_order']} replies by order"
            )
            print(f"[{i}/{len(runs)}] {record.run_id}: "
                  f"{'passes' if report['matches'] else 'FAILS'}; {said}", flush=True)  # fmt: skip
    passed = sum(bool(r["matches"]) for r in reports)
    # every file the rebuild regenerates, whole, against its committed copy
    wanted = ("dev report", "results table") if role == "dev" else ("results table",)
    report_files = [g for g in derived_files if g[0] in wanted]
    differences = derived.regenerate_and_compare(report_files)
    for name, said in differences.items():
        print(f"{name}: {said}")
    table_same = not differences
    summary = {
        "system": system,
        "role": role,
        **({"on_code": on_code} if on_code else {}),
        "runs": len(reports),
        "passed": passed,
        "exact": sum(bool(r.get("exact")) for r in reports),
        "evidence": all(r.get("recipe", {}).get("evidence") for r in reports),
        "table_same": table_same,
        "files": [str(p.relative_to(REPO_ROOT)) for _, paths, _ in report_files for p in paths],
        "differences": differences,
        "image": image,
        "began": began.isoformat(timespec="seconds"),
        "ended": dt.datetime.now().isoformat(timespec="seconds"),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{passed} of {len(reports)} runs replay; the dev report "
          f"{'files are the same' if table_same else 'files DIFFER'}; {out_root}")  # fmt: skip
    return 0 if passed == len(reports) and table_same else steps.RECORDED
