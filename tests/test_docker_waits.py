"""Docker's waits: a docker command that only asks a question has a time limit, and the watcher
can end `docker.run`'s client, not only the container."""

import subprocess
import sys
import threading
from typing import Any

import pytest

from agentic_ml import cli
from agentic_ml.harness import steps
from agentic_ml.harness.runner import Harness
from agentic_ml.sandbox import docker


def _hung(*args: Any, **kwargs: Any) -> Any:
    assert kwargs["timeout"] == docker.DOCKER_QUERY_SECONDS
    raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])


def test_the_two_questions_have_a_limit_far_past_any_legitimate_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert docker.DOCKER_QUERY_SECONDS >= 10 * docker.DOCKER_CALL_SECONDS
    monkeypatch.setattr(docker.subprocess, "run", _hung)
    with pytest.raises(docker.DockerUnreachable, match="no answer"):
        docker.check_image()
    with pytest.raises(docker.DockerUnreachable):
        docker.remove_leftovers()
    with pytest.raises(docker.DockerUnreachable):
        docker.recipe()


def test_a_run_docker_never_answered_runs_again_as_the_harnesss_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unreachable(self: Harness, *args: Any, **kwargs: Any) -> None:
        raise docker.DockerUnreachable("`docker image inspect` got no answer")

    monkeypatch.setattr(Harness, "__init__", unreachable)
    code = cli.main(["run", "--system", "logreg", "--dataset", "31", "--seed", "0"])
    assert code == steps.RUNS_AGAIN  # the batch runs it again once
    assert "no answer" in capsys.readouterr().err


class _Watcher:
    """Stops the client a moment after the start, as a watcher that found the run hung does."""

    def __init__(self, client: subprocess.Popen[str]) -> None:
        self.timer = threading.Timer(0.3, client.kill)
        self.timer.start()

    def stop(self) -> bool:
        self.timer.cancel()
        return True


def test_the_watcher_ends_docker_runs_client_not_only_at_its_time_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given: list[Any] = []

    def watcher(name: str, client: subprocess.Popen[str] | None = None) -> Any:
        given.append(client)
        return _Watcher(client) if client is not None else None

    hangs = [sys.executable, "-c", "import time; time.sleep(60)"]
    monkeypatch.setattr(docker, "_alone", lambda: None)
    monkeypatch.setattr(docker, "_args", lambda *a, **k: hangs)
    monkeypatch.setattr(docker, "_watcher", watcher)
    monkeypatch.setattr(docker, "_state", lambda name: (True, False))
    monkeypatch.setattr(docker, "_remove", lambda name: None)
    result = docker.run(["x"], mounts=[], timeout_seconds=600)
    assert isinstance(given[0], subprocess.Popen)
    assert result.timed_out and result.seconds < 10  # not the 600 s time limit


def test_a_container_that_finishes_gives_its_code_and_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writes = [sys.executable, "-c", "import sys; sys.stderr.write('done'); sys.exit(3)"]
    monkeypatch.setattr(docker, "_alone", lambda: None)
    monkeypatch.setattr(docker, "_args", lambda *a, **k: writes)
    monkeypatch.setattr(docker, "_watcher", lambda name, client=None: None)
    monkeypatch.setattr(docker, "_state", lambda name: (True, False))
    monkeypatch.setattr(docker, "_remove", lambda name: None)
    result = docker.run(["x"], mounts=[], timeout_seconds=60)
    assert (result.returncode, result.stderr, result.timed_out) == (3, "done", False)
