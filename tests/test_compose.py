"""The API's Compose file and its bind, read as text: no Docker needed."""

import argparse
from typing import Any

import pytest

from agentic_ml import cli
from agentic_ml.paths import REPO_ROOT

COMPOSE = (REPO_ROOT / "compose.yaml").read_text()


def test_the_api_is_published_on_127_0_0_1_only() -> None:
    assert '"127.0.0.1:${AGENTIC_ML_API_PORT:-8000}:8000"' in COMPOSE
    assert "0.0.0.0:" not in COMPOSE and "restart:" not in COMPOSE


def test_the_checkout_is_mounted_at_its_own_path_with_the_socket_and_the_forward() -> None:
    for line in (
        "working_dir: ${PWD}",
        "- ${PWD}:${PWD}",
        "- /var/run/docker.sock:/var/run/docker.sock",
        "OLLAMA_UPSTREAM: ${OLLAMA_UPSTREAM:-host.docker.internal:11434}",
        "TMPDIR: ${PWD}/.container-tmp",
    ):
        assert line in COMPOSE, line
    ignored = (REPO_ROOT / ".gitignore").read_text()
    assert "/.container-tmp/" in ignored


def test_the_api_image_builds_from_the_lockfile_alone() -> None:
    dockerfile = (REPO_ROOT / "docker" / "api.Dockerfile").read_text()
    assert "uv sync --locked --no-install-project --no-dev" in dockerfile
    ignore = (REPO_ROOT / "docker" / "api.Dockerfile.dockerignore").read_text().split()
    assert "*" in ignore and "!data/" not in ignore


@pytest.mark.parametrize(("bind", "expected"), [(None, "127.0.0.1"), ("0.0.0.0", "0.0.0.0")])
def test_serve_binds_127_0_0_1_unless_a_container_says_otherwise(
    bind: str | None, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn

    if bind is None:
        monkeypatch.delenv("AGENTIC_ML_API_BIND", raising=False)
    else:
        monkeypatch.setenv("AGENTIC_ML_API_BIND", bind)
    seen: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: seen.update(host=host, port=port))
    assert cli.cmd_serve(argparse.Namespace(approval=False, port=8123)) == 0
    assert seen == {"host": expected, "port": 8123}
