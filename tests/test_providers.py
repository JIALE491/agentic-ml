"""A trial's model clients: Ollama with an output limit, and a local server that
speaks the OpenAI chat API. No model and no server: each request is caught as it is sent."""

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_ml.agents import ollama, systems
from agentic_ml.agents.model import Reply, ToolCall, assistant_message
from agentic_ml.platform import providers, trial

SERVER = "http://127.0.0.1:8000/v1"
TOOLS = [{"name": "audit", "description": "audit the data", "parameters": {"type": "object"}}]


@pytest.fixture(autouse=True)
def trials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(trial, "TRIALS", tmp_path / "trials")
    return tmp_path / "trials"


def _ollama_reply(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    _ollama_reply.sent = body  # type: ignore[attr-defined]
    return {"message": {"content": "ok"}, "eval_count": 3}


def test_the_capped_client_limits_every_reply_and_says_so_in_its_settings() -> None:
    model = providers.CappedOllama(
        "qwen2.5:3b",
        max_output=4096,
        context=8192,
        think=False,
        temperature=0.3,
        keep_alive=60,
        send=_ollama_reply,
    )
    model.reply([{"role": "user", "content": "hi"}], [], seed=1, timeout=5)
    assert _ollama_reply.sent["options"]["num_predict"] == 4096  # type: ignore[attr-defined]
    model.reply([{"role": "user", "content": "hi"}], [], seed=1, timeout=5, max_tokens=12)
    assert _ollama_reply.sent["options"]["num_predict"] == 12  # type: ignore[attr-defined]
    assert model.settings() == {
        "context": 8192,
        "think": False,
        "temperature": 0.3,
        "max_output": 4096,
    }


def test_only_a_server_on_this_machine_is_accepted() -> None:
    assert providers.local_server("http://localhost:1234/v1/") == "http://localhost:1234/v1"
    assert providers.local_server(SERVER) == SERVER
    with pytest.raises(providers.ProviderError, match="ssh -N -L"):
        providers.local_server("https://api.example.com/v1")
    with pytest.raises(providers.ProviderError, match="isn't a server URL"):
        providers.local_server("127.0.0.1:8000")


def test_the_openai_client_sends_the_loops_messages_and_reads_tool_calls() -> None:
    sent: dict[str, Any] = {}

    def send(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        sent.update(url=url, body=body, timeout=timeout)
        return {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "abc",
                                "type": "function",
                                "function": {"name": "audit", "arguments": '{"x": 1}'},
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 40, "completion_tokens": 7},
        }

    model = providers.OpenAIServer(
        "big", server=SERVER, context=32768, temperature=0.3, max_output=2048, send=send
    )
    first = model.reply([{"role": "user", "content": "go"}], TOOLS, seed=2, timeout=9)
    assert sent["url"] == f"{SERVER}/chat/completions" and sent["timeout"] == 9
    assert sent["body"]["max_tokens"] == 2048 and sent["body"]["seed"] == 2
    assert sent["body"]["tools"] == [{"type": "function", "function": TOOLS[0]}]
    assert first.tool_calls == [ToolCall("audit", {"x": 1}, "abc")]
    assert (first.text, first.input_tokens, first.output_tokens) == ("", 40, 7)
    messages = [
        {"role": "user", "content": "go"},
        assistant_message(first),
        {"role": "tool", "tool_name": "audit", "tool_call_id": "abc", "content": "{}"},
    ]
    model.reply(messages, TOOLS, seed=2, timeout=9)
    call = sent["body"]["messages"][1]["tool_calls"][0]
    assert call == {
        "id": "abc",
        "type": "function",
        "function": {"name": "audit", "arguments": '{"x": 1}'},
    }
    assert sent["body"]["messages"][2] == {"role": "tool", "tool_call_id": "abc", "content": "{}"}


def test_a_call_without_an_id_gets_one_by_position_and_its_result_names_it() -> None:
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"name": "a", "arguments": {}, "id": ""}, {"name": "b", "arguments": {}, "id": ""}]},
        {"role": "tool", "tool_name": "a", "tool_call_id": "", "content": "1"},
        {"role": "tool", "tool_name": "b", "tool_call_id": "", "content": "2"},
    ]  # fmt: skip
    out = providers.openai_messages(messages)
    assert [c["id"] for c in out[0]["tool_calls"]] == ["call_0_0", "call_0_1"]
    assert [m["tool_call_id"] for m in out[1:]] == ["call_0_0", "call_0_1"]
    assert providers.openai_messages(messages) == out  # the same each time


def test_a_server_error_is_the_servers_and_an_empty_reply_is_text() -> None:
    def empty(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        return {"choices": [{"message": {"content": "thinking aloud"}}]}

    model = providers.OpenAIServer(
        "big", server=SERVER, context=8192, temperature=0.3, max_output=None, send=empty
    )
    reply = model.reply([{"role": "user", "content": "go"}], [], seed=0, timeout=5)
    assert reply == Reply(text="thinking aloud", seconds=reply.seconds)


def _listing(*names: str) -> Any:
    def fetch(url: str, timeout: float) -> dict[str, Any]:
        assert url == f"{SERVER}/models"
        return {"data": [{"id": n} for n in names]}

    return fetch


def test_a_trial_on_a_local_server_records_it_with_no_digest(trials: Path) -> None:
    record = trial.init("big", "llama-70b", fetch=_listing("llama-70b"), server=SERVER + "/")
    assert record["provider"] == "openai" and record["server"] == SERVER
    assert (record["ollama_version"], record["model_digest"], record["max_output"]) == (
        None,
        None,
        trial.MAX_OUTPUT,
    )
    assert json.loads((trials / "big" / "model.json").read_text()) == record
    with pytest.raises(trial.TrialError, match="doesn't list other"):
        trial.init("other", "other", fetch=_listing("llama-70b"), server=SERVER)
    with pytest.raises(trial.TrialError, match="isn't this machine"):
        trial.init("far", "x", fetch=_listing("x"), server="http://10.0.0.5:8000/v1")


def test_inside_a_trial_v1s_model_is_the_trials_client_and_after_it_v1s_own(
    trials: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial.init("srv", "llama-70b", context=8192, fetch=_listing("llama-70b"), server=SERVER)
    published = systems.ModelSettings.model, ollama.check_served
    asked: list[tuple[str, str]] = []
    monkeypatch.setattr(
        providers, "check_listed", lambda name, server: asked.append((name, server))
    )
    with trial.applied(trial.trial("srv")):
        model = systems.agent("v1").model.model(60)
        assert isinstance(model, providers.OpenAIServer)
        assert (model.name, model.context, model.max_output) == (
            "llama-70b",
            8192,
            trial.MAX_OUTPUT,
        )
        ollama.check_served("llama-70b", "None", "None")  # the server's list, not Ollama's
    assert asked == [("llama-70b", SERVER)]
    assert (systems.ModelSettings.model, ollama.check_served) == published
    assert type(systems.agent("v1").model.model(60)) is ollama.OllamaModel


def _ollama(models: dict[str, str]) -> Any:
    def fetch(url: str, timeout: float) -> dict[str, Any]:
        if url.endswith("/api/version"):
            return {"version": "0.99.1"}
        return {"models": [{"name": n, "digest": d} for n, d in models.items()]}

    return fetch


def test_an_ollama_trial_is_capped_unless_its_record_sets_no_limit(trials: Path) -> None:
    trial.init("capped", "qwen3:8b", fetch=_ollama({"qwen3:8b": "d" * 64}))
    trial.init("open", "qwen3:8b", fetch=_ollama({"qwen3:8b": "d" * 64}), max_output=None)
    with trial.applied(trial.trial("capped")):
        capped = systems.agent("v1").model.model(60)
        assert isinstance(capped, providers.CappedOllama) and capped.max_output == trial.MAX_OUTPUT
    with trial.applied(trial.trial("open")):
        assert type(systems.agent("v1").model.model(60)) is ollama.OllamaModel
    with pytest.raises(trial.TrialError, match="1 or more"):
        trial.init("zero", "qwen3:8b", fetch=_ollama({"qwen3:8b": "d" * 64}), max_output=0)


def test_a_trial_made_before_the_limit_keeps_v1s_own_client(trials: Path) -> None:
    folder = trials / "old"
    folder.mkdir(parents=True)
    (folder / "model.json").write_text(
        json.dumps(
            {
                "name": "qwen2.5:3b",
                "context": 32768,
                "ollama_version": "0.40.15",
                "model_digest": "d" * 64,
            }
        )
    )
    with trial.applied(trial.trial("old")):
        assert type(systems.agent("v1").model.model(60)) is ollama.OllamaModel
