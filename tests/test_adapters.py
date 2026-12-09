import io
import json
import urllib.error
from collections.abc import Mapping
from typing import Any

import pytest

from agentic_ml.agents import ollama
from agentic_ml.agents.model import Message, ToolCall, ToolSpec
from agentic_ml.agents.ollama import NotReady, OllamaModel

TOOLS: list[ToolSpec] = [
    {"name": "finish", "description": "Fit and lock.", "parameters": {"type": "object"}}
]
MESSAGES: list[Message] = [
    {"role": "system", "content": "role"},
    {"role": "user", "content": "start"},
    {"role": "assistant", "content": "", "tool_calls": [{"name": "profile", "arguments": {},
                                                          "id": "c1"}]},
    {"role": "tool", "tool_name": "profile", "tool_call_id": "c1", "content": "{}"},
]  # fmt: skip


def test_the_ollama_adapter_sends_the_tools_and_reads_tool_calls() -> None:
    sent: dict[str, Any] = {}

    def fake(url: str, body: Mapping[str, Any], timeout: float) -> dict[str, Any]:
        sent.update(url=url, body=body)
        call = {"function": {"name": "finish", "arguments": {"learner": "lgbm"}}}
        message = {"role": "assistant", "content": "", "thinking": "done", "tool_calls": [call]}
        return {"message": message, "prompt_eval_count": 120, "eval_count": 30,
                "total_duration": 2_500_000_000, "load_duration": 7_000_000}  # fmt: skip

    model = OllamaModel("m", context=8192, think=False, temperature=0.3, keep_alive=1050, send=fake)
    reply = model.reply(MESSAGES, TOOLS, seed=7, timeout=30)

    assert reply.tool_calls == [ToolCall("finish", {"learner": "lgbm"}, "")]
    assert (reply.input_tokens, reply.output_tokens, reply.seconds, reply.thinking) == (
        120, 30, 2.5, "done",
    )  # fmt: skip
    assert reply.load_seconds == 0.007
    body = sent["body"]
    assert sent["url"] == "http://127.0.0.1:11434/api/chat"
    assert (body["stream"], body["think"], body["keep_alive"]) == (False, False, 1050)
    assert body["options"] == {"num_ctx": 8192, "temperature": 0.3, "seed": 7}
    assert body["tools"] == [{"type": "function", "function": TOOLS[0]}]
    assert body["messages"][2]["tool_calls"] == [{"function": {"name": "profile", "arguments": {}}}]
    assert body["messages"][3] == {"role": "tool", "content": "{}", "tool_name": "profile"}


# Ollama's answer to qwen3.5:4b's first reply on 9 Nov 2026, as it came: a tool call it couldn't
# read. The same request gets it every time.
BROKEN_CALL = (
    b'{"error":"XML syntax error on line 3: element \\u003cfunction\\u003e closed by '
    b'\\u003c/parameter\\u003e"}'
)


def failing(code: int, body: bytes) -> Any:
    def fake(url: str, request: Mapping[str, Any], timeout: float) -> dict[str, Any]:
        raise urllib.error.HTTPError(url, code, "Internal Server Error", {}, io.BytesIO(body))  # type: ignore[arg-type]

    return fake


def test_a_tool_call_ollama_cant_read_is_the_models_miss_not_the_servers() -> None:
    model = OllamaModel("qwen3.5:4b", context=32768, think=False, temperature=0.3,
                        keep_alive=60, send=failing(500, BROKEN_CALL))  # fmt: skip
    reply = model.reply(MESSAGES, TOOLS, seed=0, timeout=1)
    assert reply.unreadable == (
        "XML syntax error on line 3: element <function> closed by </parameter>"
    )
    assert (reply.text, reply.tool_calls) == ("", [])


def test_every_error_the_qwen_tool_parser_gives_is_an_unreadable_call() -> None:
    # what Go's xml.Unmarshal says, in Ollama 0.40.15, of a broken call, a call that isn't a
    # <function>, and an empty one
    for error in (
        "XML syntax error on line 1: unexpected EOF",
        "expected element type <function> but have <tool_call>",
        "EOF",
    ):
        body = json.dumps({"error": error}).encode()
        model = OllamaModel("lfm3:1.7b", context=32768, think=False, temperature=0.3,
                            keep_alive=60, send=failing(500, body))  # fmt: skip
        assert model.reply(MESSAGES, TOOLS, seed=0, timeout=1).unreadable == error


def test_any_other_error_from_ollama_is_the_servers_with_its_text() -> None:
    for code, body in (
        (500, b'{"error":"model runner has unexpectedly stopped"}'),
        (500, b'{"error":"error reading llama-server response: unexpected EOF"}'),
        (500, b'{"error":"health resp: EOF"}'),  # the runner's EOF comes wrapped
        (404, b'{"error":"XML syntax error on line 1: unexpected EOF"}'),  # not a 500
        (500, b"not json"),
    ):
        model = OllamaModel("m", context=1, think=False, temperature=0, keep_alive=60,
                            send=failing(code, body))  # fmt: skip
        with pytest.raises(ollama.ServerError, match=f"HTTP {code}: "):
            model.reply(MESSAGES, TOOLS, seed=0, timeout=1)


def test_arguments_that_are_not_an_object_reach_the_tools_as_they_are() -> None:
    def fake(url: str, body: Mapping[str, Any], timeout: float) -> dict[str, Any]:
        call = {"function": {"name": "finish", "arguments": "learner=lgbm"}}
        return {"message": {"content": "", "tool_calls": [call]}}

    reply = OllamaModel("m", context=1, think=False, temperature=0, keep_alive=60,
                        send=fake).reply(MESSAGES, TOOLS, seed=0, timeout=1)  # fmt: skip
    assert reply.tool_calls[0].arguments == {"unparsed_arguments": "learner=lgbm"}


def test_no_test_can_reach_a_model_server() -> None:
    model = OllamaModel("m", context=1, think=False, temperature=0, keep_alive=60)
    with pytest.raises(AssertionError, match="no network calls"):
        model.reply(MESSAGES, TOOLS, seed=0, timeout=1)


class FakeOllama:
    """/api/generate, /api/ps and /api/version, as far as loading and unloading go."""

    def __init__(self, window: int = 32768, loaded: tuple[str, ...] = ()) -> None:
        self.window, self.models = window, list(loaded)
        self.sent: list[dict[str, Any]] = []

    def send(self, url: str, body: Mapping[str, Any], timeout: float) -> dict[str, Any]:
        self.sent.append(dict(body))
        if body.get("keep_alive") == 0:
            self.models = [m for m in self.models if m != body["model"]]
        elif body["model"] not in self.models:
            self.models.append(body["model"])
        return {}

    def fetch(self, url: str, timeout: float) -> dict[str, Any]:
        if url.endswith("/api/version"):
            return {"version": "0.40.15"}
        assert url.endswith("/api/ps")
        return {"models": [{"name": m, "size": 2**30, "context_length": self.window,
                            "digest": f"digest-of-{m}"} for m in self.models]}  # fmt: skip


def test_loading_sends_the_window_and_keep_alive_then_checks_what_ollama_holds() -> None:
    server = FakeOllama()
    model = OllamaModel("m", context=32768, think=False, temperature=0.3, keep_alive=1050,
                        send=server.send, fetch=server.fetch)  # fmt: skip
    model.load()
    options = {"num_ctx": 32768, "temperature": 0.3, "seed": 0}
    assert server.sent[0] == {"model": "m", "keep_alive": 1050, "options": options}
    assert model.resident()
    assert model.served_by() == {"ollama_version": "0.40.15", "model_digest": "digest-of-m"}
    model.unload()
    assert not model.resident() and server.models == []


def test_a_model_held_with_another_window_is_refused() -> None:
    server = FakeOllama(window=4096)
    model = OllamaModel("m", context=32768, think=False, temperature=0.3, keep_alive=60,
                        send=server.send, fetch=server.fetch)  # fmt: skip
    with pytest.raises(NotReady, match="4096-token window, not 32768"):
        model.load()


def test_unload_all_leaves_no_model_in_memory() -> None:
    server = FakeOllama(loaded=("a:1b", "b:2b"))
    assert ollama.unload_all(fetch=server.fetch, send=server.send) == ["a:1b", "b:2b"]
    assert server.models == []


def test_no_server_means_no_model_in_memory() -> None:
    def refused(url: str, timeout: float) -> dict[str, Any]:
        raise urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))

    assert ollama.loaded(fetch=refused) == []


def test_a_run_refuses_another_ollama_version_or_model_digest() -> None:
    def fetch(url: str, timeout: float) -> dict[str, Any]:
        if url.endswith("/api/version"):
            return {"version": "0.40.15"}
        return {"models": [{"name": "qwen3.5:4b", "digest": "7f32"}]}

    ollama.check_served("qwen3.5:4b", "0.40.15", "7f32", fetch=fetch)  # as recorded
    for name, version, digest, said in (
        ("qwen3.5:4b", "0.40.14", "7f32", "Ollama is 0.40.15, but the record names 0.40.14"),
        ("qwen3.5:4b", "0.40.15", "aaaa", "qwen3.5:4b is 7f32, but the record names aaaa"),
        ("lfm3:1.7b", "0.40.15", "f609", "lfm3:1.7b is not installed"),
    ):
        with pytest.raises(ollama.ModelChanged, match=said):
            ollama.check_served(name, version, digest, fetch=fetch)
