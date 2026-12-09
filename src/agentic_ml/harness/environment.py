"""What a batch runs beside, recorded at its start and after each step: the
freeze records' digests and the code's, the image, Ollama's version, the model's digest and the
server's settings, and Docker's engine, memory, CPUs and settings. A difference during a batch is
flagged at once, and the preflight refuses settings other than the benchmark runs'.

    python -m agentic_ml.harness.environment snapshot            # JSON on stdout
    python -m agentic_ml.harness.environment compare <a> <b>     # exit 1 if they differ
    python -m agentic_ml.harness.environment check               # exit 1 if not the benchmark runs'
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentic_ml.harness import freeze
from agentic_ml.paths import FREEZE, V2_FREEZE
from agentic_ml.sandbox import docker

OLLAMA = "http://127.0.0.1:11434"
# the benchmark runs', as the environment record has them
PHASE1: dict[str, Any] = {
    "ollama_version": "0.40.15",
    "ollama_settings": {"OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_NUM_PARALLEL": "1",
                        "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_FLASH_ATTENTION": "1",
                        "OLLAMA_KV_CACHE_TYPE": "q8_0"},
    "docker_engine": "29.1.3",
    "docker_memory_mib": 4096,
}  # fmt: skip
SETTINGS_STORE = (Path.home() / "Library" / "Group Containers" / "group.com.docker"
                  / "settings-store.json")  # fmt: skip


def _run(*args: str) -> str | None:
    try:
        done = subprocess.run(list(args), capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _get(path: str) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(OLLAMA + path, timeout=10) as answer:
            found: dict[str, Any] = json.loads(answer.read())
            return found
    except (OSError, ValueError):
        return None


def ollama_settings() -> dict[str, str] | None:
    """The OLLAMA_ variables of the process that listens on Ollama's port."""
    pid = _run("lsof", "-nP", "-iTCP:11434", "-sTCP:LISTEN", "-t")
    if not pid:
        return None
    text = _run("ps", "eww", "-o", "command=", "-p", pid.splitlines()[0])
    if text is None:
        return None
    return dict(sorted(word.split("=", 1) for word in text.split()
                       if word.startswith("OLLAMA_") and "=" in word))  # fmt: skip


def snapshot() -> dict[str, Any]:
    tags = _get("/api/tags") or {}
    info = _run("docker", "info", "--format", "{{.ServerVersion}} {{.NCPU}} {{.MemTotal}}")
    engine, cpus, memory = info.split() if info else [None, None, None]
    store = json.loads(SETTINGS_STORE.read_text()) if SETTINGS_STORE.is_file() else {}
    records = {name: (freeze.load(path) or {}).get("digests") for name, path in
               (("v1", FREEZE), ("v2", V2_FREEZE))}  # fmt: skip
    return {
        "digests_now": freeze.digests(),
        "freeze_records": records,
        "image": {"name": docker.IMAGE, "id": docker.inspect("{{.Id}}"),
                  "recipe": docker.recipe()},
        "ollama_version": (_get("/api/version") or {}).get("version"),
        "models": {m["name"]: m.get("digest") for m in tags.get("models", [])},
        "ollama_settings": ollama_settings(),
        "docker_engine": engine,
        "docker_cpus": int(cpus) if cpus else None,
        "docker_memory_bytes": int(memory) if memory else None,
        "docker_memory_mib": store.get("MemoryMiB", 2048 if store else None),
        "docker_settings_sha256": hashlib.sha256(
            json.dumps(store, sort_keys=True).encode()).hexdigest() if store else None,
    }  # fmt: skip


def differences(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    """What changed between two snapshots. v2's freeze record may appear once: it is written
    by `freeze-v2 --confirm` between batches, never inside one."""
    return [f"{k}: {json.dumps(before.get(k))[:160]} -> {json.dumps(after.get(k))[:160]}"
            for k in sorted({*before, *after}) if before.get(k) != after.get(k)]  # fmt: skip


def against_phase1(now: Mapping[str, Any]) -> list[str]:
    found = []
    for key, value in PHASE1.items():
        if now.get(key) != value:
            found.append(f"{key} is {json.dumps(now.get(key))}, Phase 1's {json.dumps(value)}")
    return found


def main(argv: list[str]) -> int:
    if argv[:1] == ["snapshot"]:
        print(json.dumps(snapshot(), indent=1, sort_keys=True))
        return 0
    if argv[:1] == ["compare"] and len(argv) == 3:
        found = differences(*(json.loads(Path(p).read_text()) for p in argv[1:]))
        for line in found:
            print(line)
        return 1 if found else 0
    if argv[:1] == ["check"]:
        found = against_phase1(snapshot())
        for line in found:
            print(line)
        return 1 if found else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
