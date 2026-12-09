"""How a container is run on Linux, and what a failed one leaves behind: no Docker needed."""

import os
import stat
from pathlib import Path

import pytest

from agentic_ml.sandbox import docker


def test_on_linux_the_container_runs_as_the_host_user(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker.sys, "platform", "linux")
    args = docker._args("agentic-ml-000000000000", ["true"], [], "img", docker.Limits())
    i = args.index("--user")
    assert args[i + 1] == f"{os.getuid()}:{os.getgid()}"
    assert args.index("--user") < args.index("img")


def test_on_a_mac_the_images_user_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker.sys, "platform", "darwin")
    args = docker._args("agentic-ml-000000000000", ["true"], [], "img", docker.Limits())
    assert "--user" not in args


def test_a_failed_container_leaves_its_exit_code_stderr_and_folders(tmp_path: Path) -> None:
    docker.clear_failure()
    out = tmp_path / "train"
    out.mkdir()
    lines = "".join(f"line {i}\n" for i in range(30)) + "PermissionError: [Errno 13]\n"
    result = docker.Result(1, False, 0.4, lines)
    docker._note_failure("agentic-ml-0123456789ab", result, [docker.Mount(out, "/out", True)])
    found = docker.last_failure()
    assert found is not None
    assert found["exit_code"] == 1 and found["container"] == "agentic-ml-0123456789ab"
    assert found["stderr_tail"][-1] == "PermissionError: [Errno 13]"
    assert len(found["stderr_tail"]) == 20
    (mount,) = found["mounts"]
    assert mount["writable"] and mount["target"] == "/out"
    assert mount["owner"] == f"{out.stat().st_uid}:{out.stat().st_gid}"
    assert mount["mode"] == stat.filemode(out.stat().st_mode)
    docker.clear_failure()
    assert docker.last_failure() is None


def test_a_container_that_ended_well_leaves_nothing(tmp_path: Path) -> None:
    docker.clear_failure()
    docker._note_failure("agentic-ml-0123456789ab", docker.Result(0, False, 0.1, ""), [])
    assert docker.last_failure() is None


def test_a_root_host_keeps_the_images_user_and_gives_it_only_the_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(docker.sys, "platform", "linux")
    monkeypatch.setattr(docker.os, "getuid", lambda: 0)
    args = docker._args("agentic-ml-000000000000", ["true"], [], "img", docker.Limits())
    assert "--user" not in args  # never root: the image's own user, uid 10001
    given: list[tuple[Path, int, int]] = []
    monkeypatch.setattr(docker.os, "chown", lambda p, u, g: given.append((Path(p), u, g)))
    out, data = tmp_path / "out", tmp_path / "train.parquet"
    out.mkdir()
    data.write_text("x")
    docker._give_writable(
        [docker.Mount(data, "/data/train.parquet"), docker.Mount(out, "/out", True)]
    )
    assert given == [(out, docker.SANDBOX_UID, docker.SANDBOX_UID)]


def test_a_non_root_host_changes_no_owner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(docker.sys, "platform", "linux")
    monkeypatch.setattr(docker.os, "getuid", lambda: 1001)
    called: list[object] = []
    monkeypatch.setattr(docker.os, "chown", lambda *a: called.append(a))
    docker._give_writable([docker.Mount(tmp_path, "/out", True)])
    assert called == []


def test_the_sandbox_uid_is_the_images_user() -> None:
    from agentic_ml.paths import REPO_ROOT

    dockerfile = (REPO_ROOT / "docker" / "sandbox.Dockerfile").read_text()
    assert f"--uid {docker.SANDBOX_UID} " in dockerfile
