"""The harness finds the sandbox's containers by their exact names: the API's own container,
which Compose names after the checkout's folder, `agentic-ml-api-1`, is never
taken for a leftover sandbox, nor for one running. Run with `pytest -m docker`."""

import subprocess
import uuid

import pytest

from agentic_ml.sandbox import docker

pytestmark = pytest.mark.docker


def names() -> set[str]:
    listed = subprocess.run(["docker", "ps", "--all", "--format", "{{.Names}}"],
                            capture_output=True, text=True, check=True)  # fmt: skip
    return set(listed.stdout.split())


def test_only_the_sandboxs_own_containers_are_removed_or_waited_for() -> None:
    sandbox = f"agentic-ml-{uuid.uuid4().hex[:12]}"
    api = f"agentic-ml-api-{uuid.uuid4().hex[:6]}"
    for name, command in ((sandbox, "true"), (api, "sleep 120")):
        subprocess.run(["docker", "create", "--name", name, docker.IMAGE, *command.split()],
                       capture_output=True, check=True)  # fmt: skip
    try:
        subprocess.run(["docker", "start", api], capture_output=True, check=True)
        docker._alone()  # the API's running container is not a sandbox's
        docker.remove_leftovers()
        assert sandbox not in names() and api in names()
    finally:
        subprocess.run(["docker", "rm", "--force", sandbox, api], capture_output=True)
