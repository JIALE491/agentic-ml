"""The hang cutoff's watcher: only a run with no progress is stopped."""

import threading
import time
from pathlib import Path

from agentic_ml.harness import runner
from agentic_ml.sandbox import docker


def watched(tmp_path: Path, cpu: float | None, write_every: float | None) -> tuple[bool, float]:
    """Watch for 1.2 s with a 0.4 s idle cutoff: whether it stopped the container, and when."""
    watch = docker.Watch((tmp_path,), idle_seconds=0.4, poll_seconds=0.05)
    killed: list[float] = []
    began = time.monotonic()
    watcher = docker.Watcher(watch, lambda: cpu, lambda: killed.append(time.monotonic() - began))
    stop = threading.Event()

    def write() -> None:
        n = 0
        while write_every is not None and not stop.wait(write_every):
            n += 1
            (tmp_path / "trace.jsonl").write_text("x" * n)

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    watcher.start()
    time.sleep(1.2)
    stop.set()
    hung = watcher.stop()
    return hung, killed[0] if killed else -1.0


def test_a_container_that_writes_nothing_and_idles_is_stopped(tmp_path: Path) -> None:
    hung, at = watched(tmp_path, cpu=0.5, write_every=None)
    assert hung and 0.4 <= at < 0.8


def test_one_that_writes_its_run_files_is_never_stopped(tmp_path: Path) -> None:
    assert watched(tmp_path, cpu=0.0, write_every=0.1) == (False, -1.0)


def test_one_that_computes_without_writing_is_never_stopped(tmp_path: Path) -> None:
    assert watched(tmp_path, cpu=380.0, write_every=None) == (False, -1.0)


def test_when_docker_cant_say_only_the_files_count(tmp_path: Path) -> None:
    assert watched(tmp_path, cpu=None, write_every=None)[0]


def test_only_containers_started_inside_the_block_are_watched(tmp_path: Path) -> None:
    watch = docker.Watch((tmp_path,), idle_seconds=1.0)
    assert docker._watch is None
    with docker.watching(watch):
        assert docker._watch is watch
    assert docker._watch is None


def test_a_run_still_working_is_stopped_at_the_limit_and_marked_so(tmp_path: Path) -> None:
    watch = docker.Watch((tmp_path,), idle_seconds=10, limit_seconds=0.3, poll_seconds=0.05)
    killed: list[bool] = []
    watcher = docker.Watcher(watch, lambda: 400.0, lambda: killed.append(True))
    watcher.start()
    time.sleep(0.8)
    assert watcher.stop() and killed == [True]
    assert watch.over_limit and not watch.hung


def test_the_run_limit_is_over_3_times_the_slowest_run_estimated() -> None:
    # the worst single run estimated: FLAML on bank-marketing, 67 minutes times its fit's spread
    assert runner.RUN_LIMIT_SECONDS >= 3 * 67 * 2.3 * 60
    assert runner.CUTOFF_SECONDS == runner.RUN_LIMIT_SECONDS


def test_a_cancel_file_stops_the_container_and_marks_it_cancelled(tmp_path: Path) -> None:
    cancel = tmp_path / "CANCEL"
    watch = docker.Watch((tmp_path,), idle_seconds=10, poll_seconds=0.05, cancel=cancel)
    killed: list[bool] = []
    hung: list[bool] = []
    watch.on_hang = lambda: hung.append(True)  # an agent's model process is stopped too
    watcher = docker.Watcher(watch, lambda: 400.0, lambda: killed.append(True))
    watcher.start()
    time.sleep(0.2)
    assert killed == []  # working, and not cancelled
    cancel.write_text("now")
    time.sleep(0.3)
    assert watcher.stop() and killed == [True] and hung == [True]
    assert watch.cancelled and not watch.hung and not watch.over_limit


def test_a_cancelled_runs_next_container_stops_at_once(tmp_path: Path) -> None:
    watch = docker.Watch((tmp_path,), idle_seconds=10, poll_seconds=30, cancel=tmp_path / "C")
    watch.cancelled = True  # the run's first container was cancelled
    killed: list[bool] = []
    watcher = docker.Watcher(watch, lambda: 400.0, lambda: killed.append(True))
    watcher.start()
    watcher.join(timeout=2)
    assert not watcher.is_alive() and killed == [True]


def test_without_a_cancel_file_the_watch_is_as_before(tmp_path: Path) -> None:
    watch = docker.Watch((tmp_path,), idle_seconds=10, poll_seconds=0.05, cancel=tmp_path / "C")
    killed: list[bool] = []
    watcher = docker.Watcher(watch, lambda: 400.0, lambda: killed.append(True))
    watcher.start()
    time.sleep(0.3)
    assert not watcher.stop() and killed == [] and not watch.cancelled


def test_the_runner_names_the_cancel_file_and_the_poll_tests_can_shorten() -> None:
    import inspect

    source = inspect.getsource(runner.Harness._run)
    assert "cancel=run_dir / CANCEL_FILE" in source
    assert "poll_seconds=docker.WATCH_POLL_SECONDS" in source
