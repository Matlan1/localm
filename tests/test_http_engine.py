# SPDX-License-Identifier: AGPL-3.0-or-later
"""HttpEngine (H3): the Engine-compatible client `localm run` uses to ATTACH to a
running localm server's /v1 API instead of loading a second in-process model copy."""

import json
from unittest.mock import MagicMock

import pytest

from localm.inference.backends.base import UnsupportedInputError
from localm.inference.http_engine import (
    HttpEngine, remote_active_model, remote_model_status)


def _sse(*chunks):
    """A fake streaming response yielding OpenAI-style SSE content deltas."""
    lines = ["data: " + json.dumps({"choices": [{"delta": {"content": c}}]})
             for c in chunks]
    lines.append("data: [DONE]")
    r = MagicMock()
    r.status_code = 200
    r.iter_lines = lambda decode_unicode=False: iter(lines)
    return r


def test_chat_stream_yields_tokens(monkeypatch):
    eng = HttpEngine("http://x/v1", token="t", model="m")
    captured = {}

    def fake_post(url, json=None, headers=None, stream=None, timeout=None,
                  allow_redirects=True, proxies=None):
        captured.update(url=url, json=json, headers=headers)
        return _sse("Hel", "lo", " world")

    monkeypatch.setattr("requests.post", fake_post)
    out = list(eng.chat_stream([{"role": "user", "content": "hi"}],
                               max_tokens=16, temperature=0.5))
    assert out == ["Hel", "lo", " world"]
    assert captured["url"].endswith("/chat/completions")
    assert captured["json"]["stream"] is True
    assert captured["json"]["model"] == "m"
    assert captured["json"]["max_tokens"] == 16 and captured["json"]["temperature"] == 0.5
    assert "top_k" not in captured["json"]              # unset params are omitted
    assert captured["headers"]["Authorization"] == "Bearer t"


def _sse_reasoning(*deltas):
    """A fake streaming response yielding raw delta dicts verbatim, so tests can
    mix `content` and `reasoning_content` fields per chunk like the real server's
    H4 reasoning/content split does."""
    lines = ["data: " + json.dumps({"choices": [{"delta": d}]}) for d in deltas]
    lines.append("data: [DONE]")
    r = MagicMock()
    r.status_code = 200
    r.iter_lines = lambda decode_unicode=False: iter(lines)
    return r


def test_reasoning_behind_answer_text_is_taken_out_whole(monkeypatch):
    from localm.textnorm import ThinkSplitter
    monkeypatch.setattr("requests.post", lambda *a, **k: _sse_reasoning(
        {"content": "One moment. "}, {"reasoning_content": " The user"}, {"reasoning_content": " wants"},
        {"content": "It is 4. "}, {"reasoning_content": " Right."}))
    splitter = ThinkSplitter()
    parts = [splitter.feed(piece) for piece in HttpEngine("http://x/v1").chat_stream(
        [{"role": "user", "content": "hi"}])] + [splitter.flush()]
    assert "".join(c for c, _ in parts) == "One moment. It is 4. "
    assert "".join(r for _, r in parts) == "\n The user wants\n Right."


def test_chat_stream_surfaces_reasoning_content(monkeypatch):
    """The server splits <think> reasoning into its own `reasoning_content` SSE
    field; HttpEngine must re-wrap it in inline <think>...</think> markers (like
    the in-process Engine's raw stream) so cli/chat.py's ThinkSplitter and
    _ThinkPrinter dim it instead of dropping it in localm run's default attach
    mode."""
    deltas = [
        {"reasoning_content": "because "},
        {"reasoning_content": "reasons"},
        {"content": "The "},
        {"content": "answer."},
    ]
    monkeypatch.setattr("requests.post", lambda *a, **k: _sse_reasoning(*deltas))
    out = list(HttpEngine("http://x/v1").chat_stream(
        [{"role": "user", "content": "hi"}]))
    full = "".join(out)
    assert full == "<think>because </think><think>reasons</think>The answer."
    from localm.textnorm import ThinkSplitter
    splitter = ThinkSplitter()
    content, reasoning = "", ""
    for piece in out:
        c, r = splitter.feed(piece)
        content += c
        reasoning += r
    fc, fr = splitter.flush()
    content += fc
    reasoning += fr
    assert content == "The answer."
    assert reasoning == "because reasons"


def test_chat_stream_on_status_exception_is_logged_not_swallowed(monkeypatch, caplog):
    """A raising on_status must not abort the stream, and must leave a trace -
    the sibling GGUF path (llamacpp/_runner.py) logs the same failure at
    debug instead of a bare ``except Exception: pass``."""
    import logging
    caplog.set_level(logging.DEBUG, logger="localm")
    deltas = [{"status": "Processing prompt..."}, {"content": "hi"}]
    monkeypatch.setattr("requests.post", lambda *a, **k: _sse_reasoning(*deltas))

    def _raising_on_status(s):
        raise RuntimeError("boom")

    out = list(HttpEngine("http://x/v1").chat_stream(
        [{"role": "user", "content": "hi"}], on_status=_raising_on_status))

    assert out == ["hi"], "a raising on_status must not abort the stream"
    debug_records = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert any("on_status" in r.getMessage() for r in debug_records), (
        f"on_status raising RuntimeError('boom') left no debug record: "
        f"{[r.getMessage() for r in caplog.records]!r}")


def test_chat_stream_ignores_non_sse(monkeypatch):
    # NEGATIVE: a non-SSE / non-JSON body yields no tokens and does not crash.
    r = MagicMock()
    r.status_code = 200
    r.iter_lines = lambda decode_unicode=False: iter(["<html>no</html>", "", "garbage"])
    monkeypatch.setattr("requests.post", lambda *a, **k: r)
    assert list(HttpEngine("http://x/v1").chat_stream(
        [{"role": "user", "content": "hi"}])) == []


def test_image_400_raises_unsupported(monkeypatch):
    r = MagicMock()
    r.status_code = 400
    r.json = lambda: {"detail": "This model cannot accept image input (text-only)."}
    monkeypatch.setattr("requests.post", lambda *a, **k: r)
    with pytest.raises(UnsupportedInputError):
        list(HttpEngine("http://x/v1").chat_stream([{"role": "user", "content": "x"}]))


def test_server_error_raises_runtime(monkeypatch):
    r = MagicMock()
    r.status_code = 503
    r.json = lambda: {"detail": "no model loaded"}
    monkeypatch.setattr("requests.post", lambda *a, **k: r)
    with pytest.raises(RuntimeError) as ei:
        list(HttpEngine("http://x/v1").chat_stream([{"role": "user", "content": "x"}]))
    assert "no model loaded" in str(ei.value)


def test_unreachable_raises_runtime(monkeypatch):
    import requests

    def boom(*a, **k):
        raise requests.RequestException("refused")

    monkeypatch.setattr("requests.post", boom)
    with pytest.raises(RuntimeError) as ei:
        list(HttpEngine("http://x/v1").chat_stream([{"role": "user", "content": "x"}]))
    assert "Could not reach" in str(ei.value)


def test_engine_surface_for_the_repl():
    eng = HttpEngine("http://x/v1", model="m", display_name="my-model")
    assert eng.display_name == "my-model"
    assert eng.loaded is True
    eng.load()
    eng.unload()                                 # no-ops, must not raise
    with eng as e:
        assert e is eng                          # context manager
    assert eng.count_tokens("abcdabcdabcd") >= 1
    assert eng.count_tokens("") >= 1             # never zero/negative


def test_remote_active_model(monkeypatch):
    ok = MagicMock()
    ok.status_code = 200
    ok.json = lambda: {"object": "list", "data": [{"id": "gemma-4", "loaded": True}]}
    monkeypatch.setattr("requests.get", lambda *a, **k: ok)
    assert remote_active_model("http://x/v1", "tok") == "gemma-4"

    empty = MagicMock()
    empty.status_code = 200
    empty.json = lambda: {"data": []}
    monkeypatch.setattr("requests.get", lambda *a, **k: empty)
    assert remote_active_model("http://x/v1") is None              # no model loaded

    def boom(*a, **k):
        raise Exception("down")

    monkeypatch.setattr("requests.get", boom)
    assert remote_active_model("http://x/v1") is None              # unreachable


def test_remote_model_status_distinguishes_no_model_from_cannot_read(monkeypatch):
    """`localm run` attaching to a live, model-loaded server must not print 'no
    model loaded': /v1/models needs the models scope and a chat-scoped attach
    token gets a 403, which returning None cannot tell apart from a genuinely
    model-less server. remote_model_status must distinguish 'empty' (server says
    none) from 'unknown' (it could not be read)."""
    def _resp(status, payload):
        m = MagicMock()
        m.status_code = status
        m.json = lambda: payload
        return m

    # A model is loaded -> ("loaded", id)
    monkeypatch.setattr("requests.get",
                        lambda *a, **k: _resp(200, {"data": [{"id": "gemma-4"}]}))
    assert remote_model_status("http://x/v1", "tok") == ("loaded", "gemma-4")

    # Server ANSWERS but has no model -> ("empty", None): the honest "no model" case.
    monkeypatch.setattr("requests.get", lambda *a, **k: _resp(200, {"data": []}))
    assert remote_model_status("http://x/v1") == ("empty", None)

    # 403 (attach token lacks the models scope) -> ("unknown", None): NOT "no model".
    monkeypatch.setattr("requests.get", lambda *a, **k: _resp(403, {"detail": "scope"}))
    assert remote_model_status("http://x/v1", "chat-scoped") == ("unknown", None)

    # Unreachable -> ("unknown", None), never a false "no model".
    def boom(*a, **k):
        raise Exception("down")

    monkeypatch.setattr("requests.get", boom)
    assert remote_model_status("http://x/v1") == ("unknown", None)


def test_context_capacity_follows_the_server(monkeypatch):
    eng = HttpEngine("http://x/v1", token="t", model="m")
    calls = []
    ceilings = iter([8192, 196608])

    def fake_get(url, headers=None, timeout=None, allow_redirects=True, proxies=None):
        calls.append((url, headers))
        r = MagicMock()
        r.status_code = 200
        value = next(ceilings)
        r.json = lambda: {"effective_ctx_max": value}
        return r

    monkeypatch.setattr("requests.get", fake_get)
    assert eng.context_capacity() == 8192
    assert calls[0][0] == "http://x/v1/config"
    assert calls[0][1]["Authorization"] == "Bearer t"
    assert eng.context_capacity() == 196608
    assert len(calls) == 2


def test_context_capacity_degrades_gracefully_on_error(monkeypatch):
    eng = HttpEngine("http://x/v1", token="t", model="m")

    # Server error
    r = MagicMock()
    r.status_code = 500
    monkeypatch.setattr("requests.get", lambda *a, **k: r)
    assert eng.context_capacity() is None

    # Network exception
    def boom(*a, **k):
        raise Exception("refused")
    monkeypatch.setattr("requests.get", boom)
    assert eng.context_capacity() is None



def test_chat_stream_raises_on_an_error_finish(monkeypatch):
    eng = HttpEngine("http://x/v1", token="t", model="m")
    refusal = "Prompt (9000 tokens) exceeds the model's maximum context capacity (4096 tokens)."
    lines = ["data: " + json.dumps({"choices": [{"delta": {"content": refusal}}]}),
             "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "error"}]}),
             "data: [DONE]"]
    r = MagicMock()
    r.status_code = 200
    r.iter_lines = lambda decode_unicode=False: iter(lines)
    import requests
    monkeypatch.setattr(requests, "post", lambda *a, **k: r)
    got = []
    with pytest.raises(RuntimeError) as exc:
        for piece in eng.chat_stream([{"role": "user", "content": "hi"}]):
            got.append(piece)
    assert "exceeds the model's maximum context capacity" in str(exc.value)
    assert got == [refusal]


def test_chat_stream_a_normal_finish_does_not_raise(monkeypatch):
    eng = HttpEngine("http://x/v1", token="t", model="m")
    lines = ["data: " + json.dumps({"choices": [{"delta": {"content": "ok"}}]}),
             "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
             "data: [DONE]"]
    r = MagicMock()
    r.status_code = 200
    r.iter_lines = lambda decode_unicode=False: iter(lines)
    import requests
    monkeypatch.setattr(requests, "post", lambda *a, **k: r)
    assert list(eng.chat_stream([{"role": "user", "content": "hi"}])) == ["ok"]


def test_refresh_asks_the_server_to_recompute_the_ceiling(monkeypatch):
    eng = HttpEngine("http://x/v1", token="t", model="m")
    urls = []

    def fake_get(url, headers=None, timeout=None, allow_redirects=True, proxies=None):
        urls.append(url)
        r = MagicMock()
        r.status_code = 200
        r.json = lambda: {"effective_ctx_max": 98304}
        return r

    monkeypatch.setattr("requests.get", fake_get)
    assert eng.refresh_context_capacity() == 98304
    assert urls == ["http://x/v1/config?refresh=1"]
