"""The auditor's tools: v1's own audit tools, and nothing else (docs/adr/0110).

`AuditOnly` wraps a run's ToolBox and serves only `audit` and `record_audit`, so the auditor gets
the same evidence and the same column descriptions as v1's audit, and no tool that trains or
scores a model. Any other name is refused as unknown, in the trace like every call.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from agentic_ml.tools import mcp
from agentic_ml.tools.toolbox import AUDIT_TOOLS, ToolBox

AUDITOR_TOOLS = ("audit", "record_audit")
assert set(AUDITOR_TOOLS) == AUDIT_TOOLS  # exactly v1's audit tools


class AuditOnly:
    """A run's tools, with only the audit's served."""

    def __init__(self, tools: ToolBox) -> None:
        self.tools = tools

    def call(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if name in AUDITOR_TOOLS:
            return self.tools.call(name, arguments)
        result = {"error": f"there is no tool {name!r}; the tools are {', '.join(AUDITOR_TOOLS)}"}
        self.tools.calls += 1
        entry = {"call": self.tools.calls, "tool": name, "arguments": dict(arguments or {}),
                 "result": result, "cv_seconds": [], "seconds": 0.0, "elapsed": 0.0}  # fmt: skip
        with self.tools.trace.open("a") as trace:
            trace.write(json.dumps(entry, default=str) + "\n")
        return result

    @staticmethod
    def tool_list() -> list[dict[str, Any]]:
        return [t for t in mcp.tool_list() if t["name"] in AUDITOR_TOOLS]


def handle(tools: AuditOnly, message: Mapping[str, Any]) -> dict[str, Any] | None:
    """The reply to one message, as v1's server gives it, with only the audit's tools listed.
    The audit fits no model the loop must make room for, so harness/fits is always no."""
    if "id" not in message:
        return None
    method, params = message.get("method"), message.get("params") or {}
    result: dict[str, Any]
    if method == "initialize":
        result = {"protocolVersion": mcp.PROTOCOL_VERSION, "capabilities": {"tools": {}},
                  "serverInfo": {"name": "agentic-ml-auditor", "version": "1"}}  # fmt: skip
    elif method == "tools/list":
        result = {"tools": tools.tool_list()}
    elif method == "tools/call":
        output = tools.call(str(params.get("name", "")), params.get("arguments") or {})
        result = {"content": [{"type": "text", "text": json.dumps(output)}],
                  "structuredContent": output, "isError": "error" in output}  # fmt: skip
    elif method == "harness/fits":
        result = {"fits": False}
    else:
        error = {"code": mcp.NO_METHOD, "message": f"there is no method {method!r}"}
        return {"jsonrpc": "2.0", "id": message["id"], "error": error}
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


def serve(tools: AuditOnly, lines: Iterable[str], send: Callable[[str], None]) -> None:
    """Answer each message until the client closes the pipe."""
    for line in lines:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            error = {"code": mcp.NOT_JSON, "message": "not JSON"}
            reply: dict[str, Any] | None = {"jsonrpc": "2.0", "id": None, "error": error}
        else:
            reply = handle(tools, message)
        if reply is not None:
            send(json.dumps(reply))
