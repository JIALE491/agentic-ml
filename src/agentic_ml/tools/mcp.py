"""One MCP server is the only way into the sandbox (docs/adr/0027-agent-loop.md).

The server wraps a run's ToolBox and speaks JSON-RPC 2.0, one message per line, over stdin and
stdout, so the sandbox still needs no network. It serves the three methods the agent loop
uses: initialize, tools/list and tools/call, and one of the harness's own that the agent never
sees: harness/fits, whether a call would fit a model, so the loop can free the model's memory
first (docs/adr/0053). The client is the agent loop's end of the pipe.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from agentic_ml.tools.toolbox import TOOLS, ToolBox

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "agentic-ml-tools", "version": "1"}
NO_METHOD, NOT_JSON = -32601, -32700  # JSON-RPC error codes


def tool_list() -> list[dict[str, Any]]:
    return [
        {"name": name, "description": tool.description, "inputSchema": tool.schema}
        for name, tool in TOOLS.items()
    ]


def handle(tools: ToolBox, message: Mapping[str, Any]) -> dict[str, Any] | None:
    """The reply to one message, or None for a notification, which gets no reply."""
    if "id" not in message:
        return None
    method, params = message.get("method"), message.get("params") or {}
    result: dict[str, Any]
    if method == "initialize":
        result = {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
        }
    elif method == "tools/list":
        result = {"tools": tool_list()}
    elif method == "tools/call":
        output = tools.call(str(params.get("name", "")), params.get("arguments") or {})
        result = {
            "content": [{"type": "text", "text": json.dumps(output)}],
            "structuredContent": output,
            "isError": "error" in output,
        }
    elif method == "harness/fits":
        name, arguments = str(params.get("name", "")), params.get("arguments") or {}
        result = {"fits": tools.fits(name, arguments)}
    else:
        error = {"code": NO_METHOD, "message": f"there is no method {method!r}"}
        return {"jsonrpc": "2.0", "id": message["id"], "error": error}
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


def serve(tools: ToolBox, lines: Iterable[str], send: Callable[[str], None]) -> None:
    """Answer each message until the client closes the pipe, or the run has finished."""
    for line in lines:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            error = {"code": NOT_JSON, "message": "not JSON"}
            reply: dict[str, Any] | None = {"jsonrpc": "2.0", "id": None, "error": error}
        else:
            reply = handle(tools, message)
        if reply is not None:
            send(json.dumps(reply))
        if tools.finished:
            return


class ServerGone(RuntimeError):
    """The server closed its end, or didn't answer in time."""


class Client:
    """The agent loop's end of the pipe: one request at a time, each with a time limit."""

    def __init__(self, send: Callable[[str], None], receive: Callable[[float], str | None]) -> None:
        self._send, self._receive = send, receive
        self._next_id = 0

    def request(self, method: str, params: Mapping[str, Any], timeout: float) -> dict[str, Any]:
        self._next_id += 1
        self._send(json.dumps({"jsonrpc": "2.0", "id": self._next_id, "method": method,
                               "params": dict(params)}))  # fmt: skip
        line = self._receive(timeout)
        if line is None:
            raise ServerGone(f"no reply to {method}")
        reply = json.loads(line)
        if "error" in reply:
            raise ServerGone(f"{method}: {reply['error']['message']}")
        result: dict[str, Any] = reply["result"]
        return result

    def initialize(self, timeout: float) -> None:
        self.request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                    "clientInfo": {"name": "agent-loop"}}, timeout)  # fmt: skip
        self._send(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}))

    def tools(self, timeout: float) -> list[dict[str, Any]]:
        return list(self.request("tools/list", {}, timeout)["tools"])

    def call(self, name: str, arguments: Mapping[str, Any], timeout: float) -> dict[str, Any]:
        result = self.request("tools/call", {"name": name, "arguments": dict(arguments)}, timeout)
        output: dict[str, Any] = result["structuredContent"]
        return output

    def fits(self, name: str, arguments: Mapping[str, Any], timeout: float) -> bool:
        params = {"name": name, "arguments": dict(arguments)}
        return bool(self.request("harness/fits", params, timeout)["fits"])
