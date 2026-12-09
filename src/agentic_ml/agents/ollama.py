"""The adapter in use: a local model served by Ollama on this laptop (docs/adr/0025-local-model.md).

It calls Ollama's /api/chat with streaming off, on 127.0.0.1 only, so no call leaves the
laptop. The sandbox never reaches it: the agent loop runs on the host.

Every request names the run's context window and a keep-alive that lasts past the run's end, so
Ollama neither picks its own small window nor unloads the model while a tool runs
(docs/adr/0035-model-stays-loaded.md).
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agentic_ml.agents.model import Message, Reply, ToolCall, ToolSpec

HOST = "http://127.0.0.1:11434"
Post = Callable[[str, Mapping[str, Any], float], dict[str, Any]]
Get = Callable[[str, float], dict[str, Any]]


class NotReady(RuntimeError):
    """A model isn't in memory as the run needs it: missing, with another window, or still
    loaded when it should be gone."""


class ServerError(RuntimeError):
    """Ollama answered with an error that isn't about the model's own reply."""


class ModelChanged(RuntimeError):
    """Ollama, or the model it serves, isn't the one the record names (docs/adr/0041,
    docs/adr/0066-the-version-and-digest-refusal.md)."""


# Ollama's error text when it can't read a tool call the model wrote. Every candidate's calls go
# through Ollama's parser for Qwen-style calls (lfm3's parser wraps it), which reads a call with
# Go's xml.Unmarshal and returns its error as it is: a syntax error, a call that isn't a
# <function>, or EOF for an empty call (docs/adr/0058, docs/adr/0060). Any other error is the
# server's: its runner wraps every error it returns, so none is a bare EOF.
UNREADABLE_CALL = re.compile(
    r"XML syntax error on line \d+: |expected element type <function> but have <|EOF\Z"
)


def _error_text(error: urllib.error.HTTPError) -> str:
    """The error Ollama sent, from its JSON body if it has one."""
    body = error.read().decode(errors="replace")
    try:
        text = json.loads(body)["error"]
    except (ValueError, KeyError, TypeError):
        return body
    return text if isinstance(text, str) else body


def post(url: str, body: Mapping[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply: dict[str, Any] = json.loads(response.read())
    return reply


def get(url: str, timeout: float) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        reply: dict[str, Any] = json.loads(response.read())
    return reply


def loaded(host: str = HOST, fetch: Get = get) -> list[dict[str, Any]]:
    """The models Ollama holds in memory now, with their sizes and windows."""
    try:
        return list(fetch(f"{host}/api/ps", 10)["models"])
    except urllib.error.URLError:  # no server answers, so no model is in memory
        return []


def version(host: str = HOST, fetch: Get = get) -> str:
    """The server's version. Ollama runs outside the image, so each run records it
    (docs/adr/0041-what-served-the-model.md)."""
    return str(fetch(f"{host}/api/version", 10)["version"])


def check_served(name: str, version: str, digest: str, host: str = HOST, fetch: Get = get) -> None:
    """Refuse to start unless Ollama is the record's version and holds the record's model.
    Ollama runs outside the image, so the image's own check can see neither."""
    serving = str(fetch(f"{host}/api/version", 10)["version"])
    if serving != version:
        raise ModelChanged(f"Ollama is {serving}, but the record names {version}")
    models = fetch(f"{host}/api/tags", 10)["models"]
    found = next((m.get("digest") for m in models if m["name"] == name), None)
    if found != digest:
        raise ModelChanged(f"{name} is {found or 'not installed'}, but the record names {digest}")


# Waits that only catch a hang: no load or unload under the heaviest load comes near them
# (docs/adr/0045-a-work-budget.md).
LOAD_SECONDS = 900
UNLOAD_SECONDS = 300


def unload_all(
    host: str = HOST, fetch: Get = get, send: Post = post, wait_seconds: float = UNLOAD_SECONDS
) -> list[str]:
    """Unload every model and wait until Ollama lists none, so that a run which must not share
    the laptop with a model doesn't. Returns the names it unloaded."""
    names = [m["name"] for m in loaded(host, fetch)]
    for name in names:
        send(f"{host}/api/generate", {"model": name, "keep_alive": 0}, wait_seconds)
    _wait(lambda: not loaded(host, fetch), wait_seconds, f"still in memory: {names}")
    return names


def _wait(done: Callable[[], bool], seconds: float, message: str) -> None:
    end = time.monotonic() + seconds
    while not done():
        if time.monotonic() > end:
            raise NotReady(message)
        time.sleep(0.25)


class OllamaModel:
    def __init__(
        self,
        name: str,
        *,
        context: int,
        think: bool,
        temperature: float,
        keep_alive: int,  # seconds after each request that Ollama keeps the model loaded
        host: str = HOST,
        send: Post = post,
        fetch: Get = get,
    ) -> None:
        self.name, self.context, self.think, self.temperature = name, context, think, temperature
        self.keep_alive = keep_alive
        self.host, self._post, self._fetch = host, send, fetch
        self._served: dict[str, str | None] = {"ollama_version": None, "model_digest": None}

    def settings(self) -> dict[str, Any]:
        return {"context": self.context, "think": self.think, "temperature": self.temperature}

    def reply(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        seed: int,
        timeout: float,
        max_tokens: int | None = None,  # a timed replay makes the model write as much as before
    ) -> Reply:
        options = self._options(seed)
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        body = {
            "model": self.name,
            "messages": [_message(m) for m in messages],
            "tools": [{"type": "function", "function": dict(t)} for t in tools],
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        try:
            data = self._post(f"{self.host}/api/chat", body, timeout)
        except urllib.error.HTTPError as error:
            text = _error_text(error)
            if error.code == 500 and UNREADABLE_CALL.match(text):
                return Reply(text="", unreadable=text)  # the model's miss: the loop asks again
            raise ServerError(f"HTTP {error.code}: {text}") from None
        message = data.get("message", {})
        calls = [
            ToolCall(
                c["function"]["name"], _arguments(c["function"].get("arguments")), c.get("id", "")
            )
            for c in message.get("tool_calls") or []
        ]
        return Reply(
            text=message.get("content", ""),
            tool_calls=calls,
            thinking=message.get("thinking", ""),
            input_tokens=int(data.get("prompt_eval_count", 0)),  # the whole prompt, cached or not
            output_tokens=int(data.get("eval_count", 0)),
            seconds=data.get("total_duration", 0) / 1e9,
            load_seconds=data.get("load_duration", 0) / 1e9,
        )

    def load(self, timeout: float = LOAD_SECONDS) -> float:
        """Load the model with the run's window and keep-alive before the run starts, then
        check that Ollama holds it with that window. Returns the seconds it took."""
        began = time.monotonic()
        body = {"model": self.name, "keep_alive": self.keep_alive, "options": self._options(0)}
        self._post(f"{self.host}/api/generate", body, timeout)
        entry = self.check()
        self._served = {"ollama_version": version(self.host, self._fetch),
                        "model_digest": entry.get("digest")}  # fmt: skip
        return time.monotonic() - began

    def served_by(self) -> dict[str, str | None]:
        """Ollama's version and the digest of the model it loaded, as of the last load."""
        return dict(self._served)

    def check(self) -> dict[str, Any]:
        """Ollama's entry for this model if it holds it with the run's window; else NotReady."""
        entry = next((m for m in loaded(self.host, self._fetch) if m["name"] == self.name), None)
        if entry is None:
            raise NotReady(f"{self.name} is not in memory")
        if entry.get("context_length") != self.context:
            raise NotReady(
                f"{self.name} has a {entry.get('context_length')}-token window, not {self.context}"
            )
        return entry

    def resident(self) -> bool:
        try:
            self.check()
        except NotReady:
            return False
        return True

    def unload(self, timeout: float = UNLOAD_SECONDS) -> None:
        """Free its memory, and wait until Ollama no longer lists it."""
        self._post(f"{self.host}/api/generate", {"model": self.name, "keep_alive": 0}, timeout)
        _wait(lambda: all(m["name"] != self.name for m in loaded(self.host, self._fetch)),
              timeout, f"{self.name} is still in memory")  # fmt: skip

    def _options(self, seed: int) -> dict[str, Any]:
        return {"num_ctx": self.context, "temperature": self.temperature, "seed": seed}


def _message(m: Message) -> dict[str, Any]:
    out: dict[str, Any] = {"role": m["role"], "content": m.get("content", "")}
    if m.get("tool_calls"):
        out["tool_calls"] = [
            {"function": {"name": c["name"], "arguments": c["arguments"]}} for c in m["tool_calls"]
        ]
    if m["role"] == "tool":
        out["tool_name"] = m.get("tool_name", "")
    return out


def _arguments(raw: Any) -> dict[str, Any]:
    """Ollama parses tool arguments into an object, but a small model can still produce a
    string. Anything that isn't an object goes to the tool as is, and its schema check refuses
    it with a message the model can read."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {"unparsed_arguments": raw}
    return raw if isinstance(raw, dict) else {"unparsed_arguments": raw}
