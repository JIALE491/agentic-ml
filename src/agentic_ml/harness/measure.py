"""What the measurements share: the Ollama server's settings, and the registry files that
collect them. The memory-fit and heat tests are retired: under the work budget, memory and heat
can only slow a run down.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

from agentic_ml.agents.ollama import HOST

# How the Ollama server runs for every measurement and agent run: one model and one request at a
# time, flash attention and an 8-bit KV cache. Start it with these in its environment.
SERVER_ENV = {
    "OLLAMA_NUM_PARALLEL": "1",
    "OLLAMA_MAX_LOADED_MODELS": "1",
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",
}


def server() -> dict[str, Any]:
    """The server's version, and the settings it is meant to run with."""
    with urllib.request.urlopen(f"{HOST}/api/version", timeout=10) as response:
        version = json.loads(response.read())["version"]
    return {"ollama": version, **SERVER_ENV}


def save(path: Path, entry: dict[str, Any], note: str = "docs/adr/0025-local-model.md") -> None:
    """Adds one measurement to a registry file of them."""
    entries = json.loads(path.read_text())["measurements"] if path.exists() else []
    payload = {"note": note, "measurements": [*entries, entry]}
    path.write_text(json.dumps(payload, indent=2) + "\n")
