# SPDX-License-Identifier: AGPL-3.0-or-later
"""A server that ignores "stream": true and answers in one piece: the coder reads its text, its
tool calls, its reasoning and its error, in the OpenAI and in the Anthropic form."""
from __future__ import annotations

import http.server
import json
import threading

import pytest

from localm.plugins.coder.backends.http import CoderServerError, HTTPBackend

_CALL = '<tool_call>\n{"name": "read_file", "args": {"path": "%s.py"}}\n</tool_call>'
_ASK = [{"role": "user", "content": "q"}]


@pytest.fixture
def served():
    """``served(body, anthropic=False)``: a backend whose server answers every request with *body*."""
    servers = []

    def start(body: str, anthropic: bool = False) -> HTTPBackend:
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                data = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return HTTPBackend(f"http://127.0.0.1:{server.server_port}/v1", "m", anthropic=anthropic,
                           native_tools=True, trusted_peer=True)
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _whole(message, finish="stop"):
    return {"model": "m", "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
            "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}]}


def _calls(*names):
    return [{"id": n, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": n + ".py"})}} for n in names]


def _piece(delta, finish=None):
    return json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})


_MESSAGE = {"type": "message", "role": "assistant", "stop_reason": "tool_use", "usage": {"input_tokens": 3, "output_tokens": 4},
            "content": [{"type": "text", "text": "I look."}, {"type": "tool_use", "id": "t", "name": "read_file", "input": {"path": "a.py"}}]}


@pytest.mark.parametrize("indent", [None, 2])
@pytest.mark.parametrize("message,finish,text", [
    ({"content": "Hello.\n\u00fc"}, "stop", "Hello.\n\u00fc"),
    ({"content": "Hello."}, "length", "Hello."),
    ({"content": "Hello."}, None, "Hello."),
    ({"content": None, "tool_calls": _calls("a", "b")}, "tool_calls", "\n" + _CALL % "a" + "\n" + _CALL % "b"),
    ({"content": "I look.", "tool_calls": _calls("a")}, "tool_calls", "I look.\n" + _CALL % "a"),
])
def test_the_message_is_read(served, indent, message, finish, text):
    backend = served(json.dumps(_whole(message, finish), indent=indent))
    assert "".join(backend.chat_stream(_ASK)) == text
    assert backend.last_finish_reason == (finish or "") and backend.last_usage["total_tokens"] == 7


def test_the_reasoning_goes_its_own_way(served):
    heard = []
    backend = served(json.dumps(_whole({"content": "Hi", "reasoning_content": "think"})))
    assert "".join(backend.chat_stream(_ASK, on_reasoning=heard.append)) == "Hi"
    assert heard == ["think"] and backend.last_reasoning == "think"


@pytest.mark.parametrize("indent", [None, 2])
def test_the_anthropic_message_is_read(served, indent):
    backend = served(json.dumps(_MESSAGE, indent=indent), anthropic=True)
    assert "".join(backend.chat_stream(_ASK)) == "I look.\n" + _CALL % "a"
    assert backend.last_finish_reason == "tool_use" and backend.last_usage["total_tokens"] == 7


@pytest.mark.parametrize("anthropic", [False, True])
@pytest.mark.parametrize("indent", [None, 2])
def test_an_error_keeps_its_message(served, indent, anthropic):
    backend = served(json.dumps({"type": "error", "error": {"message": "no such model"}}, indent=indent), anthropic)
    with pytest.raises(CoderServerError, match="no such model"):
        list(backend.chat_stream(_ASK))


@pytest.mark.parametrize("anthropic,body", [(False, _whole({"content": "Hello."})), (True, _MESSAGE)])
@pytest.mark.parametrize("indent", [None, 2])
def test_a_body_that_is_cut_off_is_no_answer(served, indent, anthropic, body):
    backend = served(json.dumps(body, indent=indent)[:-9], anthropic)
    with pytest.raises(CoderServerError, match="ended before it was finished"):
        list(backend.chat_stream(_ASK))


@pytest.mark.parametrize("body", [
    f"data: {_piece({'content': 'He'})}\n\ndata: {_piece({'content': 'y'}, 'stop')}\n\ndata: [DONE]\n\n",
    f": hi\n\ndata:{_piece({'content': 'He'})}\n\ndata:\n\ndata:{_piece({'content': 'y'}, 'stop')}\n\ndata:[DONE]\n\n",
    _piece({"content": "He"}) + "\n" + _piece({"content": "y"}, "stop") + "\n",
    f"data: {_piece({'content': 'Hey'})}\n\ndata: {json.dumps(_whole({'content': 'Hey'}))}\n\ndata: [DONE]\n\n",
])
def test_a_streamed_answer_is_read_as_before_and_once(served, body):
    assert "".join(served(body).chat_stream(_ASK)) == "Hey"


def _events(*parts):
    return "".join(f"data: {json.dumps(p) if isinstance(p, dict) else p}\n\n" for p in parts)


@pytest.mark.parametrize("body", [
    _events(_whole({"content": ""}, None), _piece({"content": "half an ans"})),
    _events(_whole({"content": "He"}, None), _whole({"content": "llo"}, None)),
    _events(_whole({"content": "Hel", "tool_calls": _calls("a")}, None)),
    json.dumps(_whole({"content": "He"}, None)) + "\n" + json.dumps(_whole({"content": "llo"}, None)),
])
def test_a_stream_that_begins_with_a_message_and_breaks_off_is_no_answer(served, body):
    with pytest.raises(CoderServerError, match="ended before it was finished"):
        list(served(body).chat_stream(_ASK))


def test_pieces_that_come_as_messages_are_all_read(served):
    backend = served(_events(*(_whole({"content": t, "tool_calls": _calls(n)}, f) for t, n, f in (("He", "a", None), ("y", "b", "stop")))))
    assert "".join(backend.chat_stream(_ASK)) == "Hey\n" + _CALL % "a" + "\n" + _CALL % "b"


@pytest.mark.parametrize("last", [{}, {"delta": {}}, {"delta": None}])
def test_a_last_message_adds_only_what_did_not_stream(served, last):
    whole = _whole({"content": "Hey", "reasoning_content": "R", "tool_calls": _calls("a")})
    whole["choices"][0].update(last)
    for first, text in ({"content": "Hey"}, "Hey"), ({"reasoning_content": "R"}, "Hey"), ({"role": "assistant"}, "Hey"):
        heard = []
        assert "".join(served(_events(_piece(first), whole)).chat_stream(_ASK, on_reasoning=heard.append)) == text + "\n" + _CALL % "a"
        assert heard == ["R"]


def test_arguments_that_are_an_object_are_read(served):
    call = {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a.py"}}}
    assert "".join(served(json.dumps(_whole({"content": None, "tool_calls": [call]}))).chat_stream(_ASK)) == "\n" + _CALL % "a"


@pytest.mark.parametrize("anthropic,body", [(False, _whole({"content": "Hello."})), (True, {**_MESSAGE, "content": [{"type": "text", "text": "Hello."}]})])
@pytest.mark.parametrize("indent", [None, 2])
def test_blanks_before_the_body_do_not_matter(served, indent, anthropic, body):
    assert "".join(served("\r\n  " + json.dumps(body, indent=indent), anthropic).chat_stream(_ASK)) == "Hello."


@pytest.mark.parametrize("body", [
    {"localm_error": {"status": 401, "detail": "bad sk-standin-123456"}}, {"error": {"message": "bad sk-standin-123456"}},
])
def test_no_error_shows_the_key(served, body):
    backend = served(_events(_piece({"content": "bad sk-standin-123456"}), body))
    backend._api_key = "sk-standin-123456"
    with pytest.raises(CoderServerError) as told:
        list(backend.chat_stream(_ASK))
    assert "bad" in str(told.value) and "sk-standin" not in str(told.value)
    backend = served(_events(_piece({"content": "bad sk-standin-123456"}), _piece({}, "error")))
    backend._api_key = "sk-standin-123456"
    with pytest.raises(CoderServerError) as told:
        list(backend.chat_stream(_ASK))
    assert "server error: bad" in str(told.value) and "sk-standin" not in str(told.value)
