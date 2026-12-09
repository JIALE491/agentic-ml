"""Run a command in a locked-down container: no network, read-only root, capped resources."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import queue
import stat
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

# The image's full name, wherever it is built, checked or run. Docker Desktop's image store has
# twice failed to find it by its short name, agentic-ml-sandbox:dev, while still listing it.
# A rebuild may build and use another tag, so a fresh clone's image never replaces this one.
IMAGE = os.environ.get("AGENTIC_ML_IMAGE", "docker.io/library/agentic-ml-sandbox:dev")
# The sandbox's containers, by their exact names (`agentic-ml-` and 12 hex digits): not the API's
# own container, which Compose names after the checkout's folder, `agentic-ml-api-1`
SANDBOX_NAMES = "name=^agentic-ml-[0-9a-f]{12}$"
THREADS = 4  # the CPU count of GitHub's public arm64 runners, used everywhere
SOURCE_LABEL = "agentic.source"  # the image's label: a digest of the code it holds
# The image's recipe, in labels written at build: the commit it was built from,
# v1's code digest at that commit, the lockfile's SHA-256, the base image pinned by digest, and
# the libgomp1 Debian installed
RECIPE = ("agentic.commit", "agentic.v1_code", "agentic.lockfile", "agentic.base",
          "agentic.libgomp1")  # fmt: skip
PACKAGE = Path(__file__).resolve().parents[1]


class StaleImage(RuntimeError):
    """The image holds other code than the working tree, so a run would not run this code."""


class ImageNotFound(StaleImage):
    """Docker can't find the image, so the code it holds can't be checked."""


class DockerUnreachable(RuntimeError):
    """A docker command that only asks a question got no answer in DOCKER_QUERY_SECONDS: the
    daemon is gone or stuck. The harness's failure, never the system's."""


# A docker command that only asks (image inspect, ps) answers in under a second, and in a minute
# while Docker Desktop starts. Ten minutes is far past any legitimate wait; a run's own length is
# the watcher's to limit, not this.
DOCKER_QUERY_SECONDS = 600


def _query(args: list[str]) -> subprocess.CompletedProcess[str]:
    """A docker command that asks a question, with DOCKER_QUERY_SECONDS to answer it."""
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=DOCKER_QUERY_SECONDS)
    except subprocess.TimeoutExpired:
        raise DockerUnreachable(
            f"`{' '.join(args[:3])}` got no answer in {DOCKER_QUERY_SECONDS} s: is Docker running?"
        ) from None


def source_digest(package: Path = PACKAGE) -> str:
    """A digest of the package's files, as the image build copies them in."""
    digest = hashlib.sha256()
    for path in sorted(p for p in package.rglob("*") if p.is_file()):
        if "__pycache__" not in path.parts:
            digest.update(f"{path.relative_to(package)}\0".encode() + path.read_bytes() + b"\0")
    return digest.hexdigest()


def recipe(image: str = IMAGE) -> dict[str, str] | None:
    """The image's recipe labels, by their short names, or None if Docker can't find it. An
    image built before the recipe has none of them."""
    text = inspect("{{json .Config.Labels}}", image)
    if text is None:
        return None
    try:
        labels = json.loads(text) or {}
    except json.JSONDecodeError:
        return None
    return {name.partition(".")[2]: labels[name] for name in RECIPE if name in labels}


def inspect(field: str, image: str = IMAGE, tries: int = 3) -> str | None:
    """One field of the image, or None if Docker can't find the image or it has no such field."""
    found, text = _inspect(field, image, tries)
    return text if found and text not in ("", "<no value>") else None


def _inspect(field: str, image: str, tries: int) -> tuple[bool, str]:
    """Whether Docker found the image, with the field, or else Docker's error. Docker Desktop
    sometimes says an image it lists doesn't exist, and finds it a moment later, so a failure is
    tried again before it counts."""
    error = ""
    for attempt in range(tries):
        done = _query(["docker", "image", "inspect", "--format", field, image])
        if done.returncode == 0:
            return True, done.stdout.strip()
        error = done.stderr.strip()
        if attempt < tries - 1:
            time.sleep(2)
    return False, error


SOURCE_FIELD = '{{index .Config.Labels "' + SOURCE_LABEL + '"}}'


def image_source(image: str = IMAGE) -> str | None:
    return inspect(SOURCE_FIELD, image)


def check_image() -> None:
    """Refuse to run on an image Docker can't find, or one built from other code."""
    found, label = _inspect(SOURCE_FIELD, IMAGE, tries=3)
    if not found:
        raise ImageNotFound(
            f"Docker can't find the image {IMAGE} ({label or 'no error given'}): "
            "rebuild it with `uv run agentic-ml build-sandbox`"
        )
    if label != source_digest():
        raise StaleImage(
            "the sandbox image holds other code than src/agentic_ml: "
            "rebuild it with `uv run agentic-ml build-sandbox`"
        )


@dataclass(frozen=True)
class Mount:
    source: Path
    target: str
    writable: bool = False

    def args(self) -> list[str]:
        spec = f"type=bind,source={self.source.resolve()},target={self.target}"
        return ["--mount", spec if self.writable else spec + ",readonly"]


@dataclass(frozen=True)
class Limits:
    memory: str = "3g"
    cpus: int = THREADS
    pids: int = 512


# Progress: a container that writes nothing to its run's folder and uses less
# than a tenth of a core for the whole idle cutoff is stuck, and is stopped. One that is still
# working is stopped only at the run-time limit, if one is set. Nothing here
# changes what the container computes: the watcher only reads file sizes and times and Docker's
# CPU figure.
BUSY_CPU_PERCENT = 10.0
WATCH_POLL_SECONDS = 60.0


@dataclass
class Watch:
    """What counts as progress for one run's containers, and how long without it is a hang."""

    paths: tuple[Path, ...]  # folders whose files the run writes as it goes
    idle_seconds: float
    limit_seconds: float | None = None  # from the container's start, working or not
    poll_seconds: float = WATCH_POLL_SECONDS
    on_hang: Callable[[], None] | None = None  # also stop what the host waits on: the model
    cancel: Path | None = None  # a file whose presence stops the run, as a hang does
    hung: bool = field(default=False, init=False)
    over_limit: bool = field(default=False, init=False)
    cancelled: bool = field(default=False, init=False)  # stays set for the run's later containers


_watch: Watch | None = None


@contextlib.contextmanager
def watching(watch: Watch) -> Iterator[Watch]:
    """Every container started inside the block is watched for progress."""
    global _watch
    before, _watch = _watch, watch
    try:
        yield watch
    finally:
        _watch = before


def _files(paths: Sequence[Path]) -> frozenset[tuple[str, int, int]]:
    found = set()
    for root in paths:
        for path in root.rglob("*") if root.is_dir() else []:
            with contextlib.suppress(OSError):  # written or removed while we look
                if path.is_file():
                    stat = path.stat()
                    found.add((str(path), stat.st_size, stat.st_mtime_ns))
    return frozenset(found)


def cpu_percent(name: str) -> float | None:
    """The container's CPU use, as Docker measures it, in percent of one core; None if Docker
    can't say."""
    try:
        done = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.CPUPerc}}", name],
                              capture_output=True, text=True, timeout=60)  # fmt: skip
        return float(done.stdout.strip().rstrip("%")) if done.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


class Watcher(threading.Thread):
    """Stops a container once `watch.idle_seconds` pass with no file written under its paths
    and no poll finding it busy, once it has run for `watch.limit_seconds`, or once the
    `watch.cancel` file exists."""

    def __init__(self, watch: Watch, cpu: Callable[[], float | None],
                 kill: Callable[[], None]) -> None:  # fmt: skip
        super().__init__(daemon=True)
        self.watch, self.cpu, self.kill = watch, cpu, kill
        self.done = threading.Event()

    def run(self) -> None:
        seen = _files(self.watch.paths)
        start = progress = time.monotonic()
        limit = self.watch.limit_seconds
        while True:
            if self._cancelled():  # checked before the first wait: a cancelled run's later
                return self._end()  # containers stop at once
            if self.done.wait(self.watch.poll_seconds):
                return
            if limit is not None and time.monotonic() - start >= limit:
                self.watch.over_limit = True
                return self._end()
            now_seen = _files(self.watch.paths)
            busy = (self.cpu() or 0.0) >= BUSY_CPU_PERCENT
            if now_seen != seen or busy:
                seen, progress = now_seen, time.monotonic()
            elif time.monotonic() - progress >= self.watch.idle_seconds:
                self.watch.hung = True
                return self._end()

    def _cancelled(self) -> bool:
        cancel = self.watch.cancel
        if cancel is not None and cancel.exists():
            self.watch.cancelled = True
        return self.watch.cancelled

    def _end(self) -> None:
        self.kill()
        if self.watch.on_hang is not None:
            self.watch.on_hang()

    def stop(self) -> bool:
        """Stop watching; whether the container was stopped: as hung, at the limit or
        cancelled."""
        self.done.set()
        self.join(timeout=120)
        return self.watch.hung or self.watch.over_limit or self.watch.cancelled


DOCKER_CALL_SECONDS = 60  # a docker command that acts on one container, when no daemon answers


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    """A docker command with a time limit: with Docker gone, the CLI can wait on its socket
    for good. Timed out, it counts as failed."""
    try:
        return subprocess.run(["docker", *args], capture_output=True, text=True,
                              timeout=DOCKER_CALL_SECONDS)  # fmt: skip
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(["docker", *args], -1, "", "timed out")


def _watcher(name: str, client: subprocess.Popen[str] | None = None) -> Watcher | None:
    """The watch on one container. Stopping it stops the container, and the docker client
    that waits on it too, which a dead daemon would leave waiting."""
    if _watch is None:
        return None
    _watch.hung = _watch.over_limit = False

    def kill() -> None:
        _docker("kill", name)
        if client is not None and client.poll() is None:
            client.kill()

    watcher = Watcher(_watch, lambda: cpu_percent(name), kill)
    watcher.start()
    return watcher


class ContainerBusy(RuntimeError):
    """Another sandbox container is still running."""


def _alone() -> None:
    """Containers run one at a time, so the training and scoring containers never share the
    Docker VM's 4 GB."""
    running = _docker(
        "ps", "--quiet", "--filter", SANDBOX_NAMES, "--filter", "status=running"
    ).stdout.split()
    if running:
        raise ContainerBusy(f"another sandbox container is running: {running[0]}")


@dataclass(frozen=True)
class Result:
    returncode: int
    timed_out: bool
    seconds: float
    stderr: str
    oom_killed: bool = False
    started: bool = True  # False if Docker never started the container: the harness's failure

    @property
    def ok(self) -> bool:
        return self.started and self.returncode == 0 and not self.timed_out and not self.oom_killed


SANDBOX_UID = 10001  # the image's own user, `runner` in docker/sandbox.Dockerfile


def _as_host_user() -> list[str]:
    """On Linux, the container runs as the host's user, so it can write to the folders the host
    mounts for it, which that user owns. The image's own user (uid 10001) can't, and a tool
    server that can't write its trace never answers. Docker Desktop on a Mac maps a bind mount's
    ownership itself, so there the image's user stays, as in every recorded run. A root host
    never runs the sandbox as root: the image's user stays, and `_give_writable` hands it the
    run's output folders."""
    if not sys.platform.startswith("linux") or os.getuid() == 0:
        return []
    return ["--user", f"{os.getuid()}:{os.getgid()}"]


def _give_writable(mounts: Sequence[Mount]) -> None:
    """On a Linux host running as root, the image's user gets the run's writable folders, and
    only those: every other mount stays read-only and root's."""
    if not sys.platform.startswith("linux") or os.getuid() != 0:
        return
    for mount in mounts:
        if mount.writable:
            os.chown(mount.source, SANDBOX_UID, SANDBOX_UID)


# The last container that ended badly: its exit code, its last lines of stderr, and the owner and
# mode of every folder mounted into it. Nothing that fails in a container may fail silently: a
# caller that only sees "no reply" reads this to say why.
_last_failure: dict[str, object] | None = None


def last_failure() -> dict[str, object] | None:
    """The last container that ended badly since `clear_failure`, or None."""
    return _last_failure


def clear_failure() -> None:
    global _last_failure
    _last_failure = None


def _note_failure(name: str, result: Result, mounts: Sequence[Mount]) -> None:
    """Keep a failed container's evidence, for `last_failure`."""
    global _last_failure
    if result.ok:
        return
    folders = []
    for mount in mounts:
        try:
            info = mount.source.stat()
            owner, mode = f"{info.st_uid}:{info.st_gid}", stat.filemode(info.st_mode)
        except OSError as error:
            owner, mode = "unknown", f"can't stat: {error.strerror}"
        folders.append({"source": str(mount.source), "target": mount.target,
                        "writable": mount.writable, "owner": owner, "mode": mode})  # fmt: skip
    _last_failure = {
        "container": name,
        "exit_code": result.returncode,
        "started": result.started,
        "timed_out": result.timed_out,
        "oom_killed": result.oom_killed,
        "stderr_tail": result.stderr.strip().splitlines()[-20:],
        "host_user": f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else None,
        "run_as": (_as_host_user() or ["", "the image's user"])[1],
        "mounts": folders,
    }


def _args(
    name: str,
    command: Sequence[str],
    mounts: Sequence[Mount],
    image: str,
    limits: Limits,
    interactive: bool = False,
) -> list[str]:
    threads = str(limits.cpus)
    # No --rm: the container is inspected for an out-of-memory kill, then removed.
    args = [
        "docker", "run", "--name", name, *(["--interactive"] if interactive else []),
        "--network", "none",
        "--memory", limits.memory, "--memory-swap", limits.memory,
        "--cpus", threads, "--pids-limit", str(limits.pids),
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--read-only", "--tmpfs", "/tmp:rw,size=1g",
        "-e", f"OMP_NUM_THREADS={threads}",
        "-e", f"OPENBLAS_NUM_THREADS={threads}",
        "-e", f"MKL_NUM_THREADS={threads}",
        *_as_host_user(),
    ]  # fmt: skip
    for mount in mounts:
        args += mount.args()
    return [*args, image, *command]


def run(
    command: Sequence[str],
    mounts: Sequence[Mount],
    timeout_seconds: float,
    image: str = IMAGE,
    limits: Limits | None = None,
) -> Result:
    _alone()
    name = f"agentic-ml-{uuid.uuid4().hex[:12]}"
    _give_writable(mounts)
    args = _args(name, command, mounts, image, limits or Limits())

    start = time.monotonic()
    # The client is handed to the watcher, as a session's is, so stopping a container whose
    # daemon has died ends the client too, not only at timeout_seconds.
    client = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    watcher = _watcher(name, client)
    try:
        _, stderr = client.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        _docker("kill", name)
        client.kill()
        _, stderr = client.communicate()
        _remove(name)
        if watcher is not None:
            watcher.stop()
        return Result(-1, True, time.monotonic() - start, stderr or "")
    seconds = time.monotonic() - start
    hung = watcher is not None and watcher.stop()
    started, oom_killed = _state(name)
    _remove(name)
    if hung:
        result = Result(client.returncode, True, seconds, stderr, False, started)
    else:
        result = Result(client.returncode, False, seconds, stderr, oom_killed, started)
    _note_failure(name, result, mounts)
    return result


class Session:
    """A container whose stdin and stdout stay open, for the tool server of one agent run.

    Its lines are read on threads, so a reply can be waited for with a time limit, and stderr
    can never fill its pipe and stall the server.
    """

    def __init__(
        self,
        command: Sequence[str],
        mounts: Sequence[Mount],
        timeout_seconds: float,
        image: str = IMAGE,
        limits: Limits | None = None,
    ) -> None:
        _alone()
        self.name = f"agentic-ml-{uuid.uuid4().hex[:12]}"
        self.mounts = tuple(mounts)
        _give_writable(mounts)
        args = _args(self.name, command, mounts, image, limits or Limits(), interactive=True)
        self.start = time.monotonic()
        self.deadline = self.start + timeout_seconds
        self.process = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=400)
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        self._watcher = _watcher(self.name, self.process)

    def _read_stdout(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _read_stderr(self) -> None:
        assert self.process.stderr is not None
        for line in self.process.stderr:
            self._stderr.append(line)

    def send(self, line: str) -> None:
        assert self.process.stdin is not None
        with contextlib.suppress(BrokenPipeError, ValueError):  # gone: the next receive says so
            self.process.stdin.write(line + "\n")
            self.process.stdin.flush()

    def receive(self, timeout: float) -> str | None:
        """The next line, or None if the server closed stdout or the time ran out."""
        wait = max(0.0, min(timeout, self.deadline - time.monotonic()))
        try:
            return self._lines.get(timeout=wait)
        except queue.Empty:
            return None

    def close(self) -> Result:
        """Close stdin, wait for the container until its deadline, then inspect and remove it."""
        assert self.process.stdin is not None
        with contextlib.suppress(BrokenPipeError, ValueError):
            self.process.stdin.close()
        try:
            self.process.wait(timeout=max(0.0, self.deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            _docker("kill", self.name)
            try:
                self.process.wait(timeout=DOCKER_CALL_SECONDS)
            except subprocess.TimeoutExpired:  # a client a dead daemon left waiting
                self.process.kill()
                self.process.wait()
            _remove(self.name)
            if self._watcher is not None:
                self._watcher.stop()
            result = Result(-1, True, time.monotonic() - self.start, "".join(self._stderr))
            _note_failure(self.name, result, getattr(self, "mounts", ()))
            return result
        seconds = time.monotonic() - self.start
        hung = self._watcher is not None and self._watcher.stop()
        started, oom_killed = _state(self.name)
        _remove(self.name)
        stderr = "".join(self._stderr)
        if hung:
            result = Result(self.process.returncode, True, seconds, stderr, False, started)
        else:
            result = Result(self.process.returncode, False, seconds, stderr, oom_killed, started)
        _note_failure(self.name, result, getattr(self, "mounts", ()))
        return result


def _state(name: str) -> tuple[bool, bool]:
    """Whether the container ever started, and whether it was killed for memory.

    A job's own exit code can be anything, even Docker's 125, so only the container's
    recorded state can show that Docker, not the job, failed.
    """
    done = _docker("inspect", "--format", "{{.State.Status}} {{.State.OOMKilled}}", name)
    if done.returncode != 0:
        return False, False  # Docker never created the container
    status, oom = done.stdout.split()
    return status != "created", oom == "true"


def remove_leftovers() -> None:
    """Remove containers left behind by a harness that stopped mid-run."""
    try:
        listed = _query(["docker", "ps", "--all", "--quiet", "--filter", SANDBOX_NAMES])
    except OSError:  # no Docker here, so nothing to remove
        return
    names = listed.stdout.split()
    if names:
        _docker("rm", "--force", *names)


def _remove(name: str) -> None:
    _docker("rm", "--force", name)
