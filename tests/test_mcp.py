import json
import queue
import threading
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agentic_ml.harness.agents import McpTools
from agentic_ml.tools import mcp
from agentic_ml.tools.toolbox import TOOLS, ToolBox


def toolbox(out: Path) -> ToolBox:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    train = x.assign(__target__=np.where(x["a"] + rng.normal(size=200) > 0, "yes", "no"))
    return ToolBox(train, seed=0, threads=1, out=out)


def message(n: int | None, method: str, params: dict[str, object] | None = None) -> str:
    body: dict[str, object] = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    return json.dumps(body if n is None else {**body, "id": n})


def test_the_server_lists_the_tools_and_answers_each_request(tmp_path: Path) -> None:
    lines = [
        message(1, "initialize"),
        message(None, "notifications/initialized"),
        message(2, "tools/list"),
        message(3, "tools/call", {"name": "describe_task", "arguments": {}}),
        message(4, "tools/call", {"name": "finish", "arguments": {"learner": "lgbm"}}),
        message(5, "resources/list"),
        "not json",
    ]
    sent: list[str] = []
    mcp.serve(toolbox(tmp_path), lines, sent.append)

    replies = [json.loads(r) for r in sent]
    assert [r["id"] for r in replies] == [1, 2, 3, 4, 5, None]  # no reply to a notification
    assert replies[0]["result"]["capabilities"] == {"tools": {}}
    assert [t["name"] for t in replies[1]["result"]["tools"]] == list(TOOLS)
    assert replies[2]["result"]["structuredContent"]["rows"] == 200
    assert replies[3]["result"]["isError"]  # finish before commit_features is refused
    assert replies[4]["error"]["code"] == mcp.NO_METHOD
    assert replies[5]["error"]["code"] == mcp.NOT_JSON


def test_the_server_stops_once_the_run_has_finished(tmp_path: Path) -> None:
    calls = ["describe_task", "audit", "record_audit", "baseline", "commit_features", "finish"]
    arguments = {
        "record_audit": {"flagged": [], "kept": [{"column": "a", "reason": "lead_alone: real"}]},
        "finish": {"learner": "lgbm"},
    }
    lines = [
        message(n, "tools/call", {"name": name, "arguments": arguments.get(name, {})})
        for n, name in enumerate([*calls, "profile"], 1)
    ]
    sent: list[str] = []
    mcp.serve(toolbox(tmp_path), lines, sent.append)
    assert len(sent) == len(calls)  # nothing after finish is read


def test_the_client_talks_to_the_server_over_a_pipe(tmp_path: Path) -> None:
    to_server: queue.Queue[str | None] = queue.Queue()
    to_client: queue.Queue[str] = queue.Queue()

    def stdin() -> Iterator[str]:
        while (line := to_server.get()) is not None:
            yield line

    def receive(timeout: float) -> str | None:
        try:
            return to_client.get(timeout=timeout)
        except queue.Empty:
            return None

    tools = toolbox(tmp_path)
    threading.Thread(target=mcp.serve, args=(tools, stdin(), to_client.put), daemon=True).start()
    client = mcp.Client(to_server.put, receive)
    client.initialize(5)
    assert len(client.tools(5)) == len(TOOLS)
    assert client.call("describe_task", {}, 5)["rows"] == 200
    assert "no tool 'tidy'" in client.call("tidy", {}, 5)["error"]
    assert client.fits("audit", {}, 5) and not client.fits("baseline", {}, 5)
    to_server.put(None)


def test_a_server_that_doesnt_answer_in_time_is_reported() -> None:
    client = mcp.Client(lambda line: None, lambda timeout: None)
    with pytest.raises(mcp.ServerGone, match="no reply to tools/list"):
        client.tools(0.1)


def test_the_harness_asks_whether_a_call_would_fit_a_model_without_running_it(
    tmp_path: Path,
) -> None:
    lines = [
        message(n, "harness/fits", {"name": name, "arguments": {}})
        for n, name in enumerate(["audit", "baseline", "profile", "tidy"], 1)
    ]
    sent: list[str] = []
    tools = toolbox(tmp_path)
    mcp.serve(tools, lines, sent.append)

    # audit would fit; baseline is refused before record_audit; profile fits nothing
    assert [json.loads(r)["result"]["fits"] for r in sent] == [True, False, False, False]
    assert tools.calls == 0 and not (tmp_path / "trace.jsonl").exists()


def test_tools_that_dont_answer_say_a_call_fits_so_the_model_is_freed() -> None:
    tools = McpTools(mcp.Client(lambda line: None, lambda timeout: None), lambda: 0.1)
    assert tools.fits("audit", {})
