"""The release rebuild's work inside its fresh clone; scripts/release.sh runs it.

    uv run python scripts/release_rebuild.py --originals <the checkout's data/runs> --out <folder>
    uv run python scripts/release_rebuild.py ... --only v2-40983-s0-a1   # a dry run on one run

1. **The records:** every table, criterion and figure both write-ups quote, regenerated from the
   tracked records and compared with its committed copy: the quick check's derived files, v1's
   v1's benchmark criteria, and the pair test's tables. And every test read in the vault's
   audit log against the one submission per run.
2. **The replays:** seed 0 of v1 (v1.v13) and v2 on all 20 benchmark datasets, on this clone's
   image, each judged by scripts/compare_runs.py under the exact rule against the run's folder
   in the checkout, which still holds its model file: the same calls in the same order, the same
   tool outputs and scores, and the model file byte for byte. No model is called: the call logs
   answer every request.

It writes <out>/summary.json: the digests it ran on, each file's verdict, each replay's verdict
with the comparison's first difference, and the counts.

Exit codes: 0 every file is the same and every replay passes, 2 a file or a replay differs, 1 it
couldn't run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
SYSTEMS = ("v1.v13", "v2")
SEED = 0
V1_CRITERIA = ("benchmark", "v1.v13", ["flaml.v3", "lgbm", "logreg"], "benchmark", "v1.v13")


def _why(entry: dict[str, Any]) -> list[str]:
    """For a replay that didn't pass: how it ended, and the failed container's evidence."""
    if entry["passes"]:
        return []
    lines = []
    ended = entry.get("ended") or {}
    if isinstance(ended, dict) and ended.get("replay"):
        lines.append(f"the replay ended: {ended['replay']}")
    if entry.get("refused"):
        lines.append(f"refused: {entry['refused']}")
    box = entry.get("container")
    if box:
        lines.append(
            f"container {box['container']}: exit code {box['exit_code']}, started "
            f"{box['started']}, run as {box['run_as']}, host user {box['host_user']}"
        )
        for mount in box["mounts"]:
            lines.append(
                f"  {'rw' if mount['writable'] else 'ro'} {mount['target']}: "
                f"{mount['owner']} {mount['mode']}"
            )
        lines += [f"  stderr: {line}" for line in box["stderr_tail"][-8:]]
    return lines


def log(text: str) -> None:
    print(f"{dt.datetime.now():%m-%d %H:%M:%S} {text}", flush=True)


def records_part() -> dict[str, Any]:
    from agentic_ml.cli.checks import derived_files
    from agentic_ml.harness import criteria_run, derived
    from agentic_ml.paths import CRITERIA, data_root

    groups = [
        *derived_files(),
        (
            "v1's benchmark criteria (Phase 1)",
            (CRITERIA["benchmark"],),
            lambda: criteria_run.run_criteria(*V1_CRITERIA),
        ),
    ]
    files = [derived.shown(p) for _, paths, _ in groups for p in paths]
    # the pair test's tables first, on the committed files, before the writers below add to them
    tables = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "phase2_tables.py"), "--check"],
        capture_output=True,
        text=True,
    )
    differences = derived.regenerate_and_compare(groups)
    files.append("registry/phase2-tables.json")
    if tables.returncode != 0:
        differences["registry/phase2-tables.json"] = tables.stdout.strip() or tables.stderr[-300:]
    vault = derived.vault_check(data_root())
    for name in files:
        log(f"{name}: {differences.get(name, 'the same')}")
    log(
        f"the vault's audit log: {vault['runs']} runs' test reads, {len(vault['problems'])} "
        "problems"
    )
    return {
        "files": files,
        "differences": differences,
        "same": not differences,
        "vault_runs": vault["runs"],
        "vault_problems": vault["problems"],
    }


def replays_part(originals: Path, out: Path, only: list[str]) -> dict[str, Any]:
    import agentic_ml.team.replay  # noqa: F401  registers v2's replay
    from agentic_ml.data import registry, split
    from agentic_ml.harness import rebuild, replay, steps
    from agentic_ml.harness.runner import Harness
    from agentic_ml.harness.versions import V1_VERSIONS, v1_code_digest, v1_version
    from agentic_ml.paths import data_root
    from agentic_ml.sandbox import docker

    root = data_root()
    datasets = registry.load_datasets("benchmark")
    manifest = split.load_manifest()
    for entry in datasets:  # the training files only: a replay reads no test file
        steps.restore_train(entry, manifest, root)
    log(f"the training splits of {len(datasets)} benchmark datasets, from OpenML, as sealed")
    docker.check_image()
    harness = Harness(root)
    wanted = {d["did"] for d in datasets}
    runs = sorted(
        (
            r
            for r in harness.records()
            if r.system in SYSTEMS
            and r.role == "benchmark"
            and r.seed == SEED
            and r.status in ("scored", "failed")
            and r.dataset_id in wanted
            and (not only or r.run_id in only)
        ),
        key=lambda r: (SYSTEMS.index(r.system), r.started, r.run_id),
    )
    image, here = docker.recipe(), v1_code_digest()
    # a run recorded on another v1 version replays on this one's code, as `agentic-ml rebuild
    # --on-current-code` does, and only if this code is v1's current version
    current = v1_version(V1_VERSIONS)["code_digest"]
    found = []
    with harness.locked():
        for i, record in enumerate(runs, 1):
            began = time.monotonic()
            folder = out / "replays" / record.run_id
            recipe = replay.run_recipe(record, steps.lockfile_at)
            on_code, lockfile_by = recipe["v1_code"] != here, None
            if on_code:
                if here != current:
                    raise SystemExit(f"v1's code here is {here[:8]}, not its current version's")
                recipe, lockfile_by = replay.on_current_code(
                    record, recipe, here, image, steps.sandbox_requirements_at,
                    steps.sandbox_requirements_digest())  # fmt: skip
            replayer = rebuild.REPLAYERS.get(record.system.partition(".")[0], replay.replay)
            docker.clear_failure()
            try:
                report = replayer(
                    record, root / "runs" / record.run_id, folder, root, recipe, image, here
                )
            except replay.CannotReplay as reason:
                report = {"refused": str(reason)}
            except Exception as error:  # the harness's or Docker's, not the run's: recorded as
                # that run's failure, loudly, and the rebuild goes on
                report = {"refused": f"harness error: {error!r}"}
            report.setdefault("container", docker.last_failure())  # v2's replay doesn't add it
            compared = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "scripts" / "compare_runs.py"),
                    str(originals / record.run_id),
                    str(folder),
                ],
                capture_output=True,
                text=True,
            )
            said = (compared.stdout.strip() or compared.stderr.strip()).splitlines()
            entry = {
                "run": record.run_id,
                # on another version's code, every reply must also be found by its request
                "passes": compared.returncode == 0
                and not (on_code and report.get("answered_by_order")),
                "compare_exit": compared.returncode,
                "compare": said[-1] if compared.returncode == 0 else "\n".join(said[:12]),
                "model_file_compared": (
                    originals / record.run_id / "train" / "model.joblib"
                ).is_file()
                and (folder / "train" / "model.joblib").is_file(),
                "replies_by_order": report.get("answered_by_order"),
                "on_current_code": on_code,
                "lockfile_by": lockfile_by,
                "refused": report.get("refused"),
                "ended": report.get("ended"),
                "container": report.get("container"),
                "laptop_seconds": round(time.monotonic() - began, 1),
            }
            found.append(entry)
            why = _why(entry)
            log(
                f"[{i}/{len(runs)}] {record.run_id}: {'PASS' if entry['passes'] else 'DIFFERS'}"
                f"{'' if entry['passes'] else ': ' + entry['compare'].splitlines()[0]}"
            )
            for line in why:
                log(f"    {line}")
    return {
        "systems": list(SYSTEMS),
        "seed": SEED,
        "runs": len(found),
        "passed": sum(e["passes"] for e in found),
        "replays": found,
        "image": image,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--originals", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--skip-records", action="store_true", help="for a dry run")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(REPO / "src"))
    from agentic_ml.harness import freeze
    from agentic_ml.paths import FREEZE, V2_FREEZE

    args.out.mkdir(parents=True, exist_ok=True)
    began = dt.datetime.now()
    digests = freeze.digests()
    frozen = {
        name: (freeze.load(path) or {}).get("digests")
        for name, path in (("v1", FREEZE), ("v2", V2_FREEZE))
    }
    summary: dict[str, Any] = {
        "rule": "docs/adr/0124",
        "commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO
        ).stdout.strip(),
        "digests": digests,
        "digests_as_v2s_freeze": digests == frozen["v2"],
        "began": began.isoformat(timespec="seconds"),
    }
    summary["records"] = None if args.skip_records else records_part()
    summary["replay"] = replays_part(args.originals, args.out, args.only)
    summary["ended"] = dt.datetime.now().isoformat(timespec="seconds")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "digests.json").write_text(json.dumps(digests, indent=2) + "\n")
    rep, rec = summary["replay"], summary["records"]
    log(
        f"replays: {rep['passed']} of {rep['runs']} pass; records: "
        f"{'not checked' if rec is None else ('the same' if rec['same'] else 'DIFFER')}"
    )
    records_ok = rec is None or (rec["same"] and not rec["vault_problems"])
    ok = rep["runs"] > 0 and rep["passed"] == rep["runs"] and records_ok
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
