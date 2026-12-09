"""Setting up: drawing the datasets, splitting them, building the sandbox's image, counting the
ceiling, claiming the laptop for a batch, and recording v1's versions.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from agentic_ml.agents.systems import agent
from agentic_ml.data import registry, split
from agentic_ml.data.draw import draw, validation
from agentic_ml.data.openml_api import fetch_description, fetch_suite
from agentic_ml.evaluation import (
    ceiling,
)
from agentic_ml.harness import (
    machine,
    steps,
    taken,
)
from agentic_ml.harness.runner import (
    Harness,
)
from agentic_ml.harness.versions import (
    v1_code_digest,
    v1_version,
)
from agentic_ml.paths import (
    REPO_ROOT,
    V1_VERSIONS,
    data_root,
)
from agentic_ml.sandbox import docker

REQUIREMENTS = REPO_ROOT / "docker" / "requirements-sandbox.txt"


def cmd_draw(args: argparse.Namespace) -> int:
    if not registry.SNAPSHOT.exists():
        registry.save_snapshot(fetch_suite(), retrieved=dt.date.today().isoformat())
    metas = registry.load_snapshot()
    result = draw(metas)
    drawn = (*result.benchmark, *result.dev)
    descriptions = {did: fetch_description(did) for did in drawn}
    registry.write_draw(registry.draw_payload(result, metas, descriptions))
    print(f"base pool {len(result.base_pool)}, benchmark-eligible {len(result.benchmark_eligible)}")
    for role in ("benchmark", "dev"):
        names = ", ".join(d["name"] for d in registry.load_datasets(role))
        print(f"{role}: {names}")
    return 0


def cmd_draw_validation(args: argparse.Namespace) -> int:
    """The validation leak suite's datasets, by the suite's draw rule. Written once."""
    if registry.VALIDATION.exists():
        print(f"{registry.VALIDATION.relative_to(REPO_ROOT)} already holds the draw")
        return 0
    metas = registry.load_snapshot()
    chosen = validation(metas, [d["did"] for d in registry.load_datasets()])
    payload = registry.validation_payload(chosen, metas, {did: fetch_description(did)
                                                          for did in chosen})  # fmt: skip
    registry.VALIDATION.write_text(json.dumps(payload, indent=2) + "\n")
    print("validation:", ", ".join(d["name"] for d in payload["validation"]))
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    """Seal each drawn dataset's split, or verify it. A sealed split whose files are missing, as
    in a fresh clone, is split again from OpenML, and kept only if every file comes out byte for
    byte as sealed."""
    root = data_root()
    manifest = split.load_manifest()
    for entry in [*registry.load_datasets(), *registry.load_datasets("validation")]:
        did = entry["did"]
        if did in manifest:
            steps.restore_split(entry, manifest, root)
            continue
        features, labels = split.load_openml(did, entry["target"], root / "openml-cache")
        manifest[did] = {"name": entry["name"], **split.seal(did, features, labels, root)}
        split.save_manifest(manifest)
        sealed = manifest[did]
        print(f"sealed {entry['name']}: {sealed['n_train']} train, {sealed['n_test']} test")
    print(f"{len(manifest)} splits sealed and verified")
    return 0


def _build_commit() -> str:
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True, cwd=REPO_ROOT).stdout.strip()  # fmt: skip
    paths = ["src", "docker", "uv.lock"]
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *paths], capture_output=True,
                           text=True, cwd=REPO_ROOT).stdout.strip()  # fmt: skip
    return head + ("-dirty" if dirty else "")


def cmd_build_sandbox(args: argparse.Namespace) -> int:
    """Build the image, with its recipe in its labels: the commit, v1's code
    digest, the lockfile's SHA-256, the base by digest, and the libgomp1 Debian installed."""
    # a relative path: the file's header names it, so it comes out the same in any clone
    subprocess.run(
        ["uv", "export", "--quiet", "--no-default-groups", "--no-emit-project",
         "--format", "requirements-txt", "--output-file",
         str(REQUIREMENTS.relative_to(REPO_ROOT))],
        check=True, cwd=REPO_ROOT,
    )  # fmt: skip
    dockerfile = REPO_ROOT / "docker" / "sandbox.Dockerfile"
    base = next(line.split()[1] for line in dockerfile.read_text().splitlines()
                if line.startswith("FROM "))  # fmt: skip
    labels = {
        docker.SOURCE_LABEL: docker.source_digest(),  # what run-time checks compare
        "agentic.commit": _build_commit(),
        "agentic.v1_code": v1_code_digest(),
        "agentic.lockfile": hashlib.sha256((REPO_ROOT / "uv.lock").read_bytes()).hexdigest(),
        "agentic.base": base,
    }
    flags = [part for name, value in labels.items() for part in ("--label", f"{name}={value}")]
    fresh = ["--no-cache", "--pull"] if args.no_cache else []
    subprocess.run(["docker", "build", *fresh, "-f", str(dockerfile), "-t", docker.IMAGE,
                    *flags, str(REPO_ROOT)], check=True)  # fmt: skip
    libgomp = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "--entrypoint", "dpkg-query",
         docker.IMAGE, "-W", "-f", "${Version}", "libgomp1"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    subprocess.run(["docker", "build", "-t", docker.IMAGE, "--label",
                    f"agentic.libgomp1={libgomp}", "-"], input=f"FROM {docker.IMAGE}\n",
                   text=True, check=True)  # fmt: skip
    print(f"built {docker.IMAGE}: {json.dumps(docker.recipe())}")
    return 0


def cmd_ceiling(args: argparse.Namespace) -> int:
    """Default LightGBM's CV ROC AUC on every training split; no test file is touched."""
    root = data_root()
    with Harness(root).locked():  # no timed run may share the laptop with it
        return _ceiling(root)


def _ceiling(root: Path) -> int:
    manifest = split.load_manifest()
    found: dict[str, dict[str, object]] = {}
    for entry in registry.load_datasets():
        did = entry["did"]
        paths = split.split_paths(did, root)
        if split.sha256_file(paths.train) != manifest[did]["sha256"]["train"]:
            raise RuntimeError(f"training split changed: dataset {did}")
        out = root / "ceiling" / str(did)
        out.mkdir(parents=True, exist_ok=True)
        command = [
            "python", "-m", "agentic_ml.sandbox.jobs.cv_estimate",
            "--seeds", *map(str, ceiling.SEEDS), "--threads", str(docker.THREADS),
        ]  # fmt: skip
        done = docker.run(
            command,
            mounts=[
                docker.Mount(paths.train, "/data/train.parquet"),
                docker.Mount(out, "/out", writable=True),
            ],
            timeout_seconds=1800,
        )
        if not done.ok:
            raise RuntimeError(f"{entry['name']}: {done.stderr[-1000:]}")
        cv = json.loads((out / "cv.json").read_text())
        found[str(did)] = {
            "name": entry["name"],
            "role": entry["role"],
            "classes": entry["classes"],
            "cv_roc_auc": [round(v, 6) for v in cv["estimates"]],
            "mean": round(cv["mean"], 6),
            "at_ceiling": cv["mean"] >= ceiling.CEILING_AUC,
        }
        mark = "  ceiling" if cv["mean"] >= ceiling.CEILING_AUC else ""
        print(f"{entry['role']:<10}{entry['name'][:34]:<35}{cv['mean']:.5f}{mark}", flush=True)
    payload = {
        "rule": "docs/adr/0012-ceiling-datasets.md",
        "threshold": ceiling.CEILING_AUC,
        "seeds": list(ceiling.SEEDS),
        "image_id": Harness(root).image_id,
        "datasets": found,
    }
    ceiling.CEILING.write_text(json.dumps(payload, indent=2) + "\n")
    benchmark = ceiling.at_ceiling("benchmark")
    print(f"{len(benchmark)} of 20 benchmark datasets at the ceiling")
    return 0


def cmd_batch_claim(args: argparse.Namespace) -> int:
    """Claim the laptop for a batch of this checkout, or release it. Refused
    while another checkout's batch or harness has it."""
    if args.release:
        machine.release_batch(args.pid)
        return 0
    try:
        machine.claim_batch(REPO_ROOT, args.pid)
    except machine.Busy as busy:
        print(f"not claimed: {busy}")
        return 1
    print(f"the laptop is this checkout's batch's, process {args.pid}")
    return 0


# The test that checks the recorded digest: it fails until the new version is recorded
DIGEST_TEST = "tests/test_runner.py::test_v1s_code_and_model_are_its_current_versions"


CHECKS = (  # ruff, then the unit tests, as CI runs them
    ("ruff", "check", "."),
    ("ruff", "format", "--check", "."),
    ("pytest", "-q", "--deselect", DIGEST_TEST),
)


def cmd_take_runs(args: argparse.Namespace) -> int:
    """Record that v1's current version takes an older version's dev runs, and its gate verdict
    with them. Only when every final dev run of the older version replayed
    exactly on the current code, as an `agentic-ml rebuild --on-current-code` folder shows, and
    the current version has no dev runs of its own."""
    return taken.take_runs(args.of, args.rebuild)


def cmd_record_v1_version(args: argparse.Namespace) -> int:
    """Record v1's next version in registry/v1-versions.json. The digest
    is recorded only after ruff and the unit tests pass, so it is always that of the formatted,
    tested code. Then the digest test runs on what was recorded."""
    for check in CHECKS:
        print("$", " ".join(check), flush=True)
        if subprocess.run([sys.executable, "-m", *check], cwd=REPO_ROOT).returncode != 0:
            print("not recorded: fix this first")
            return 1
    current, digest = v1_version(V1_VERSIONS), v1_code_digest()
    if digest == current["code_digest"]:
        print(f"v1's code is version {current['version']}'s: nothing to record")
        return 1
    model = agent("v1").model
    entry = json.loads(V1_VERSIONS.read_text())
    day = dt.date.today()
    entry["versions"].append({
        "version": int(current["version"]) + 1,
        "model": model.name,
        "code_digest": digest,
        "about": f"{args.about} Set on {day.day} {day:%b}.",
    })  # fmt: skip
    V1_VERSIONS.write_text(json.dumps(entry, indent=2) + "\n")
    print(f"recorded v1.v{current['version'] + 1}, code_digest {digest}")
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", DIGEST_TEST], cwd=REPO_ROOT
    ).returncode
