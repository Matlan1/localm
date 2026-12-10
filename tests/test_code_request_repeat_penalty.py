# SPDX-License-Identifier: AGPL-3.0-or-later
"""A coding request on localm's API (one carrying tool definitions, or one
answered by a code model) that sets no repeat_penalty is generated with none
(1.0); a chat request keeps the configured default, a value the client sends
is used as sent, and a repeat penalty the user set applies to every request.
Checked through a real create_app() on the OpenAI and Ollama routes, streamed
and not."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from localm.inference.code_sampling import is_code_model
from localm.inference.http_server import create_app

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
OLLAMA_TOOLS = TOOLS


def _engine(name: str, model_path: str = ""):
    engine = MagicMock()
    seen: list = []

    def _chat_stream(messages, **kwargs):
        seen.append(kwargs)
        yield from ("Hello", " world")

    engine.chat_stream.side_effect = _chat_stream
    engine.display_name = name
    engine.model_path = model_path
    engine.count_tokens.return_value = 2
    engine.count_messages_tokens.return_value = 3
    engine.gpu_placement = None
    engine.supports_images = True
    engine.last_finish_reason = "stop"
    engine.context_capacity.return_value = 4096
    type(engine).loaded = property(lambda self: True)
    engine.seen = seen
    return engine


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / ".localm"
    root.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(root))
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    import localm.config as _cfg
    monkeypatch.setattr(_cfg, "HOME_DIR", root)
    monkeypatch.setattr(_cfg, "MODELS_DIR", root / "models")
    monkeypatch.setattr(_cfg, "CONFIG_FILE", root / "config.json")
    monkeypatch.setattr(_cfg, "REGISTRY_FILE", root / "registry.json")
    return root


def _client(engine):
    app = create_app(engine)
    return TestClient(app, headers={"Authorization": f"Bearer {app.state.shell_token}"})


def _set_config(home: Path, values: dict) -> None:
    import localm.config as _cfg
    (home / "config.json").write_text(json.dumps(values), encoding="utf-8")
    _cfg._loop_reads_invalidate()


def _openai_chat(client, engine, stream: bool, **extra) -> dict:
    body = {"model": engine.display_name, "stream": stream,
            "messages": [{"role": "user", "content": "hi"}], **extra}
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    return engine.seen[-1]


@pytest.mark.parametrize("stream", [False, True])
def test_a_chat_request_keeps_the_configured_default(home, stream):
    engine = _engine("Llama-3.1-8B")
    kwargs = _openai_chat(_client(engine), engine, stream)
    assert "repeat_penalty" not in kwargs


@pytest.mark.parametrize("stream", [False, True])
def test_a_request_with_tools_gets_no_repeat_penalty(home, stream):
    engine = _engine("Llama-3.1-8B")
    kwargs = _openai_chat(_client(engine), engine, stream, tools=TOOLS)
    assert kwargs["repeat_penalty"] == 1.0


def test_tools_that_may_not_be_called_are_not_a_coding_request(home):
    engine = _engine("Llama-3.1-8B")
    kwargs = _openai_chat(_client(engine), engine, False, tools=TOOLS,
                          tool_choice="none")
    assert "repeat_penalty" not in kwargs


@pytest.mark.parametrize("stream", [False, True])
def test_a_code_model_gets_no_repeat_penalty(home, stream):
    engine = _engine("Qwen2.5-Coder-7B-Instruct-Q6_K")
    kwargs = _openai_chat(_client(engine), engine, stream)
    assert kwargs["repeat_penalty"] == 1.0


def test_a_code_model_under_another_name_is_known_by_its_file(home):
    engine = _engine("m8", "/models/Qwen3-Coder-30B-A3B-Instruct-Q6_K.gguf")
    kwargs = _openai_chat(_client(engine), engine, False)
    assert kwargs["repeat_penalty"] == 1.0


@pytest.mark.parametrize("stream", [False, True])
def test_the_value_the_client_sends_is_used(home, stream):
    engine = _engine("Qwen2.5-Coder-7B")
    kwargs = _openai_chat(_client(engine), engine, stream, tools=TOOLS,
                          repeat_penalty=1.2)
    assert kwargs["repeat_penalty"] == 1.2


def test_the_general_setting_does_not_change_coding_requests(home):
    _set_config(home, {"repeat_penalty": 1.15})
    engine = _engine("Llama-3.1-8B")
    client = _client(engine)
    assert _openai_chat(client, engine, False, tools=TOOLS)["repeat_penalty"] == 1.0
    assert "repeat_penalty" not in _openai_chat(client, engine, False)


@pytest.mark.parametrize("stream", [False, True])
def test_an_explicit_coding_setting_of_1_1_is_used(home, stream):
    _set_config(home, {"coding_repeat_penalty": 1.1})
    general = _engine("Llama-3.1-8B")
    client = _client(general)
    assert _openai_chat(client, general, stream, tools=TOOLS)["repeat_penalty"] == 1.1
    assert "repeat_penalty" not in _openai_chat(client, general, stream)
    coder = _engine("Qwen2.5-Coder-7B")
    assert _openai_chat(_client(coder), coder, stream)["repeat_penalty"] == 1.1


def test_a_stored_coding_setting_that_is_not_a_number_falls_back_and_warns(home, caplog):
    _set_config(home, {"coding_repeat_penalty": "high"})
    from localm.inference.code_sampling import coding_repeat_penalty
    with caplog.at_level("WARNING", logger="localm"):
        assert coding_repeat_penalty() == 1.0
    assert any("coding_repeat_penalty" in r.getMessage() for r in caplog.records)


ANTHROPIC_TOOLS = [{"name": "read_file", "description": "Read a file",
                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]
RESPONSES_TOOLS = [{"type": "function", "name": "read_file", "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]


@pytest.mark.parametrize("setting", [None, 1.1])
@pytest.mark.parametrize("stream", [False, True])
def test_anthropic_and_responses_requests_with_tools_use_the_coding_setting(
        home, setting, stream):
    if setting is not None:
        _set_config(home, {"coding_repeat_penalty": setting})
    expected = 1.0 if setting is None else setting
    engine = _engine("Llama-3.1-8B")
    client = _client(engine)
    r = client.post("/v1/messages", json={
        "model": "Llama-3.1-8B", "max_tokens": 16, "stream": stream, "tools": ANTHROPIC_TOOLS,
        "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    assert engine.seen[-1]["repeat_penalty"] == expected
    r = client.post("/v1/responses", json={
        "model": "Llama-3.1-8B", "input": "hi", "stream": stream, "tools": RESPONSES_TOOLS})
    assert r.status_code == 200, r.text
    assert engine.seen[-1]["repeat_penalty"] == expected
    r = client.post("/v1/responses", json={"model": "Llama-3.1-8B", "input": "hi",
                                           "stream": stream})
    assert r.status_code == 200, r.text
    assert "repeat_penalty" not in engine.seen[-1]


def test_the_coder_sends_the_coding_setting(home):
    from types import SimpleNamespace

    from localm.plugins.coder.harness_profiles import backend_gen_defaults
    localm_backend = SimpleNamespace(supports_grammar=True)
    assert backend_gen_defaults(localm_backend)["repeat_penalty"] == 1.0
    _set_config(home, {"coding_repeat_penalty": 1.1})
    assert backend_gen_defaults(localm_backend)["repeat_penalty"] == 1.1
    assert backend_gen_defaults(SimpleNamespace(supports_grammar=False)) == {}


@pytest.mark.parametrize("stream", [False, True])
def test_completions_follow_the_model(home, stream):
    for name, expected in (("Qwen2.5-Coder-7B", 1.0), ("Llama-3.1-8B", None)):
        engine = _engine(name)
        r = _client(engine).post("/v1/completions", json={
            "model": name, "prompt": "def f(", "stream": stream})
        assert r.status_code == 200, r.text
        assert engine.seen[-1].get("repeat_penalty") == expected, name


@pytest.mark.parametrize("stream", [False, True])
def test_ollama_chat_with_tools_gets_no_repeat_penalty(home, stream):
    engine = _engine("Llama-3.1-8B")
    r = _client(engine).post("/api/chat", json={
        "model": "Llama-3.1-8B", "stream": stream, "tools": OLLAMA_TOOLS,
        "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    assert engine.seen[-1]["repeat_penalty"] == 1.0


@pytest.mark.parametrize("stream", [False, True])
def test_ollama_chat_keeps_the_default_and_the_option_the_client_sends(home, stream):
    engine = _engine("Qwen2.5-Coder-7B")
    client = _client(engine)
    body = {"model": "Qwen2.5-Coder-7B", "stream": stream,
            "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/api/chat", json=body).status_code == 200
    assert engine.seen[-1]["repeat_penalty"] == 1.0
    body["options"] = {"repeat_penalty": 1.3}
    assert client.post("/api/chat", json=body).status_code == 200
    assert engine.seen[-1]["repeat_penalty"] == 1.3
    plain = _engine("Llama-3.1-8B")
    body = {**body, "model": "Llama-3.1-8B"}
    body.pop("options")
    assert _client(plain).post("/api/chat", json=body).status_code == 200
    assert "repeat_penalty" not in plain.seen[-1]


@pytest.mark.parametrize("raw", [False, True])
def test_ollama_generate_follows_the_model(home, raw):
    engine = _engine("deepseek-coder-6.7b")
    r = _client(engine).post("/api/generate", json={
        "model": "deepseek-coder-6.7b", "prompt": "def f(", "raw": raw,
        "stream": False})
    assert r.status_code == 200, r.text
    assert engine.seen[-1]["repeat_penalty"] == 1.0


@pytest.mark.parametrize("name, expected", [
    ("Qwen2.5-Coder-7B-Instruct-Q6_K", True), ("deepseek-coder-6.7b", True),
    ("opencoder-8b", True), ("WizardCoder-15B", True), ("starcoder2-3b", True),
    ("CodeLlama-7b", True), ("Codestral-22B", True), ("Devstral-Small", True),
    ("codegemma-7b", True), ("granite-8b-code-instruct", True),
    ("stable-code-3b", True), ("codeqwen1.5-7b", True),
    ("deepcoder-14b-preview", True), ("magicoder-s-ds-6.7b", True),
    ("seed-coder-8b", True), ("tinycoder", True), ("codeshell-7b", True),
    ("Mellum-4b-base", True),
    ("Qwen3.5-9B", False), ("Llama-3.1-8B", False), ("whisper-decoder", False),
    ("t5-encoder-decoder", False), ("video-transcoder", False),
    ("gemma-4-e4b", False), ("unicode-lm", False)])
def test_code_model_names(name, expected):
    assert is_code_model(name) is expected


def test_a_config_read_too_slow_uses_the_shipped_coding_value(home, monkeypatch):
    import localm.config as _cfg
    from localm.inference import code_sampling

    def slow():
        raise _cfg.ConfigReadSlow("config.json", 5.0)
    _set_config(home, {"coding_repeat_penalty": 1.3})
    monkeypatch.setattr(_cfg, "load_config", slow)
    engine = _engine("Qwen2.5-Coder-7B")
    assert code_sampling.request_repeat_penalty(None, engine, tools=True) == 1.0
    assert code_sampling.request_repeat_penalty(1.2, engine, tools=True) == 1.2


def _real_engine(name: str):
    """An Engine over a mock backend that records the kwargs it is given."""
    from localm.inference.engine import Engine
    engine = object.__new__(Engine)
    engine.model_path = f"/models/{name}.gguf"
    engine.display_name = name
    backend = MagicMock()
    backend.calls = []

    def _chat_stream(messages, **kwargs):
        backend.calls.append(kwargs)
        yield "hi"
    backend.chat_stream.side_effect = _chat_stream
    type(backend).loaded = property(lambda self: True)
    engine._backend = backend
    return engine


def _sampling_lines(caplog) -> list:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("sampling: ")]



@pytest.mark.parametrize("kwargs, line", [
    ({}, "repeat_penalty=1.1 (server default)"),
    ({"repeat_penalty": 1.2, "temperature": 0.3}, "repeat_penalty=1.2 (client)"),
    ({"repeat_penalty": 1.0, "repeat_penalty_source": "coding default"},
     "repeat_penalty=1.0 (coding default)"),
])
def test_each_generation_logs_the_sampling_it_got(home, caplog, kwargs, line):
    engine = _real_engine("Llama-3.1-8B")
    with caplog.at_level("DEBUG", logger="localm"):
        list(engine.chat_stream([{"role": "user", "content": "hi"}], **kwargs))
    applied = engine._backend.calls[-1]
    assert _sampling_lines(caplog) == [
        f"sampling: model=Llama-3.1-8B temperature={applied['temperature']} "
        f"top_p={applied['top_p']} top_k={applied['top_k']} {line}"]
    assert "repeat_penalty_source" not in applied
    assert applied["temperature"] == kwargs.get("temperature", 0.8)
    assert applied["top_p"] == 0.95 and applied["top_k"] == 40


@pytest.mark.parametrize("path, body, source", [
    ("/v1/chat/completions", {"model": "Llama-3.1-8B", "tools": TOOLS,
                              "messages": [{"role": "user", "content": "hi"}]},
     "coding default"),
    ("/v1/chat/completions", {"model": "Llama-3.1-8B", "tools": TOOLS, "repeat_penalty": 1.2,
                              "messages": [{"role": "user", "content": "hi"}]}, None),
    ("/v1/chat/completions", {"model": "Llama-3.1-8B",
                              "messages": [{"role": "user", "content": "hi"}]}, None),
    ("/v1/completions", {"model": "Qwen2.5-Coder-7B", "prompt": "def f("}, "coding default"),
])
def test_the_route_names_the_coding_default_to_the_engine(home, path, body, source):
    engine = _engine(body["model"])
    assert _client(engine).post(path, json=body).status_code == 200
    assert engine.seen[-1].get("repeat_penalty_source") == source


def test_the_code_model_debug_line_names_the_model_not_its_file(home, caplog):
    engine = _engine("m8", "/models/Qwen3-Coder-30B-A3B-Instruct-Q6_K.gguf")
    with caplog.at_level("DEBUG", logger="localm"):
        _openai_chat(_client(engine), engine, False)
    lines = [r.getMessage() for r in caplog.records if "for a coding request" in r.getMessage()]
    assert lines == ["repeat_penalty 1.0 for a coding request (code model 'm8')"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes "])
def test_a_client_marking_its_requests_as_coding_gets_no_repeat_penalty(home, stream, value):
    engine = _engine("Llama-3.1-8B")
    client = _client(engine)
    r = client.post("/v1/chat/completions", headers={"X-Localm-Coding": value}, json={
        "model": "Llama-3.1-8B", "stream": stream,
        "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    assert engine.seen[-1]["repeat_penalty"] == 1.0
    assert engine.seen[-1]["repeat_penalty_source"] == "coding default"


@pytest.mark.parametrize("value", ["0", "false", ""])
def test_a_coding_header_that_is_not_true_keeps_the_chat_default(home, value):
    engine = _engine("Llama-3.1-8B")
    r = _client(engine).post("/v1/chat/completions", headers={"X-Localm-Coding": value}, json={
        "model": "Llama-3.1-8B", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    assert "repeat_penalty" not in engine.seen[-1]


def test_the_coding_header_never_overrides_the_value_the_client_sends(home):
    engine = _engine("Llama-3.1-8B")
    r = _client(engine).post("/v1/chat/completions", headers={"X-Localm-Coding": "1"}, json={
        "model": "Llama-3.1-8B", "repeat_penalty": 1.25,
        "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    assert engine.seen[-1]["repeat_penalty"] == 1.25


@pytest.mark.parametrize("path, body", [
    ("/v1/completions", {"model": "Llama-3.1-8B", "prompt": "def f("}),
    ("/api/chat", {"model": "Llama-3.1-8B",
                   "messages": [{"role": "user", "content": "hi"}]}),
    ("/api/generate", {"model": "Llama-3.1-8B", "prompt": "def f(", "raw": True}),
])
def test_the_coding_header_reaches_completions_and_ollama(home, path, body):
    engine = _engine("Llama-3.1-8B")
    client = _client(engine)
    assert client.post(path, json=body).status_code == 200
    assert "repeat_penalty" not in engine.seen[-1]
    assert client.post(path, json=body, headers={"X-Localm-Coding": "1"}).status_code == 200
    assert engine.seen[-1]["repeat_penalty"] == 1.0
