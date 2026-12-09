"""The model clients a trial can use besides v1's own.

v1's client is `agents/ollama.py`, in v1's code: changing it would make a new v1 version. A trial
swaps one of these in instead, in its own process (`trial.applied`), so v1's code and every
recorded request stay as they are.

- **`CappedOllama`:** Ollama, as v1 calls it, with a limit on how many tokens one reply may
  write. Without it a model that falls into repeating itself writes until the run's time is up:
  with qwen2.5:3b one leak case ran its full 2 hours on one reply.
- **`OpenAIServer`:** any server that speaks the OpenAI chat API on this machine: vLLM,
  llama.cpp's server, LM Studio, or Ollama's own `/v1`. Only a loopback address is accepted, so
  the project still makes no outbound call; a server on a bigger machine is reached
  through an SSH tunnel to a local port.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
from collections.abc import Sequence
from typing import Any

from agentic_ml.agents import ollama
from agentic_ml.agents.model import Message, Reply, ToolCall, ToolSpec

LOOPBACK = ("127.0.0.1", "localhost", "::1")


class ProviderError(RuntimeError):
    """A model server a trial can't use: not on this machine, not answering, or without the
    model."""


class CappedOllama(ollama.OllamaModel):
    """v1's Ollama client, with at most `max_output` tokens written per reply."""

    def __init__(self, name: str, *, max_output: int, **kwargs: Any) -> None:
        super().__init__(name, **kwargs)
        self.max_output = max_output

    def settings(self) -> dict[str, Any]:
        # in the call log's key, so a capped trial's calls are never taken for uncapped ones
        return {**super().settings(), "max_output": self.max_output}

    def reply(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        seed: int,
        timeout: float,
        max_tokens: int | None = None,
    ) -> Reply:
        return super().reply(messages, tools, seed, timeout, max_tokens or self.max_output)


def local_server(url: str) -> str:
    """The server's base URL, without a trailing slash, if it is on this machine."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ProviderError(f"{url!r} isn't a server URL, such as http://127.0.0.1:8000/v1")
    if parsed.hostname not in LOOPBACK:
        raise ProviderError(
            f"{parsed.hostname} isn't this machine: the project makes no outbound call "
            "(ADR 0127). Reach a remote server through a tunnel, such as "
            "`ssh -N -L 8000:127.0.0.1:8000 gpu-box`, and use http://127.0.0.1:8000/v1"
        )
    return url.rstrip("/")


def served_models(server: str, fetch: ollama.Get = ollama.get, timeout: float = 10) -> list[str]:
    """The model names an OpenAI-style server lists at /models."""
    try:
        listed = fetch(f"{server}/models", timeout)
    except (OSError, ValueError) as error:
        raise ProviderError(f"nothing answers at {server}/models: {error}") from None
    return [str(m.get("id")) for m in listed.get("data", [])]


def check_listed(name: str, server: str, fetch: ollama.Get = ollama.get) -> None:
    """Refuse to start unless the server lists the model. Such a server gives no digest, so
    this is all a trial on it can check."""
    names = served_models(server, fetch)
    if name not in names:
        raise ollama.ModelChanged(f"{server} doesn't list {name}: it lists {names}")


class OpenAIServer:
    """A model behind an OpenAI-style /chat/completions endpoint on this machine."""

    def __init__(
        self,
        name: str,
        *,
        server: str,
        context: int,
        temperature: float,
        max_output: int | None,
        send: ollama.Post = ollama.post,
        fetch: ollama.Get = ollama.get,
    ) -> None:
        self.name, self.server = name, local_server(server)
        self.context, self.temperature, self.max_output = context, temperature, max_output
        self._post, self._fetch = send, fetch

    def settings(self) -> dict[str, Any]:
        return {
            "server": "openai",  # not the URL: a tunnel's port changes nothing the model sees
            "context": self.context,
            "temperature": self.temperature,
            "max_output": self.max_output,
        }

    def reply(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        seed: int,
        timeout: float,
        max_tokens: int | None = None,
    ) -> Reply:
        body: dict[str, Any] = {
            "model": self.name,
            "messages": openai_messages(messages),
            "tools": [{"type": "function", "function": dict(t)} for t in tools],
            "temperature": self.temperature,
            "seed": seed,
            "stream": False,
        }
        if limit := max_tokens or self.max_output:
            body["max_tokens"] = limit
        began = time.monotonic()
        try:
            data = self._post(f"{self.server}/chat/completions", body, timeout)
        except urllib.error.HTTPError as error:
            raise ollama.ServerError(f"HTTP {error.code}: {ollama._error_text(error)}") from None
        message = (data.get("choices") or [{}])[0].get("message") or {}
        calls = [
            ToolCall(
                c["function"]["name"],
                ollama._arguments(c["function"].get("arguments")),
                c.get("id") or "",
            )
            for c in message.get("tool_calls") or []
        ]
        usage = data.get("usage") or {}
        return Reply(
            text=message.get("content") or "",
            tool_calls=calls,
            thinking=message.get("reasoning_content") or "",
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            seconds=time.monotonic() - began,
        )

    def load(self) -> float:
        """Nothing to load from here: the server holds its model. Checks that it lists it."""
        began = time.monotonic()
        check_listed(self.name, self.server, self._fetch)
        return time.monotonic() - began

    def unload(self) -> None:
        pass  # the server manages its own memory

    def served_by(self) -> dict[str, str | None]:
        return {"ollama_version": None, "model_digest": None}

    def check(self) -> dict[str, Any]:
        check_listed(self.name, self.server, self._fetch)
        return {"name": self.name}


def openai_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """The loop's messages in the OpenAI format. A tool call needs an id its result names; a
    model whose server gave none gets one by position, the same each time."""
    out: list[dict[str, Any]] = []
    waiting: list[str] = []  # ids of calls whose results haven't come yet, in order
    for i, m in enumerate(messages):
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = []
            for j, c in enumerate(m["tool_calls"]):
                call_id = c.get("id") or f"call_{i}_{j}"
                waiting.append(call_id)
                calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
                    }
                )
            out.append(
                {"role": "assistant", "content": m.get("content") or "", "tool_calls": calls}
            )
        elif m["role"] == "tool":
            given = m.get("tool_call_id") or ""
            call_id = given if given in waiting else (waiting[0] if waiting else given)
            if call_id in waiting:
                waiting.remove(call_id)
            out.append({"role": "tool", "tool_call_id": call_id, "content": m.get("content", "")})
        else:
            out.append({"role": m["role"], "content": m.get("content", "")})
    return out
