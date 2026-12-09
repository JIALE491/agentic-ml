import subprocess
from typing import Any

import pytest

from agentic_ml.sandbox import docker


def test_a_passing_no_such_image_error_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter([
        subprocess.CompletedProcess([], 1, "", "No such image: agentic-ml-sandbox:dev"),
        subprocess.CompletedProcess([], 0, "95790058\n", ""),
    ])  # fmt: skip

    def run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return next(answers)

    monkeypatch.setattr(docker.subprocess, "run", run)
    monkeypatch.setattr(docker.time, "sleep", lambda seconds: None)
    assert docker.image_source() == "95790058"


def answer(monkeypatch: pytest.MonkeyPatch, done: subprocess.CompletedProcess[str]) -> list[Any]:
    asked: list[Any] = []

    def run(command: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        asked.append(command)
        return done

    monkeypatch.setattr(docker.subprocess, "run", run)
    monkeypatch.setattr(docker.time, "sleep", lambda seconds: None)
    return asked


def test_an_image_docker_cant_find_is_reported_as_missing_not_as_other_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = 'Error response from daemon: {"message":"No such image: agentic-ml-sandbox:dev"}'
    asked = answer(monkeypatch, subprocess.CompletedProcess([], 1, "", error))
    with pytest.raises(docker.ImageNotFound, match=r"^Docker can't find the image ") as missing:
        docker.check_image()
    assert docker.IMAGE in str(missing.value) and error in str(missing.value)
    assert len(asked) == 3  # tried three times first
    assert all(command[-1] == docker.IMAGE for command in asked)


def test_an_image_with_another_label_holds_other_code(monkeypatch: pytest.MonkeyPatch) -> None:
    answer(monkeypatch, subprocess.CompletedProcess([], 0, "0123abcd\n", ""))
    with pytest.raises(docker.StaleImage, match="holds other code") as stale:
        docker.check_image()
    assert not isinstance(stale.value, docker.ImageNotFound)
