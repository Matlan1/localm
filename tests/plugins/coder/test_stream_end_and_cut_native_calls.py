# SPDX-License-Identifier: AGPL-3.0-or-later
"""A reply stream that ends before it is finished runs nothing, and a native
tool call whose arguments were cut off reads as a call left unfinished."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from localm.plugins.coder.backends import http
from localm.plugins.coder.parser import parse_tool_calls, unfinished_call

_NAMES = {"write_file", "run_tests"}


class _Response:
    status_code = 200
    ok = True
    headers: dict = {}

    def __init__(self, events):
        self._lines = [e.encode("utf-8") for e in events]

    def iter_lines(self):
        return iter(self._lines)

    def raise_for_status(self):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _data(obj) -> str:
    return "data: " + json.dumps(obj)


def _chunk(delta=None, finish=None) -> str:
    return _data({"choices": [{"delta": delta or {}, "finish_reason": finish}]})


def _read(events, *, anthropic: bool = False) -> str:
    backend = http.HTTPBackend("http://127.0.0.1:1/v1", "m", anthropic=anthropic,
                               localm_server=not anthropic)
    with patch.object(http, "_post_with_retry", return_value=_Response(events)):
        return "".join(backend.chat_stream([{"role": "user", "content": "x"}]))


def test_a_stream_with_no_finish_reason_and_no_done_marker_is_an_error():
    with pytest.raises(http.CoderServerError, match="ended before it was finished"):
        _read([_chunk({"content": "half a rep"})])


@pytest.mark.parametrize("end", [["data: [DONE]"], [_chunk(finish="stop")]])
def test_either_end_marker_finishes_the_reply(end):
    assert _read([_chunk({"content": "whole"}), *end]) == "whole"


def test_an_anthropic_stream_with_no_stop_is_an_error():
    event = _data({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "text_delta", "text": "half"}})
    with pytest.raises(http.CoderServerError, match="ended before it was finished"):
        _read([event], anthropic=True)


def _calls(text):
    parsed = parse_tool_calls(text, _NAMES)
    return parsed[0] if isinstance(parsed, tuple) else parsed


def _native(name, arguments, finish):
    return _read([
        _chunk({"tool_calls": [{"index": 0, "function": {
            "name": name, "arguments": arguments}}]}),
        _chunk(finish=finish), "data: [DONE]"])


@pytest.mark.parametrize("arguments", [
    "", '{"path": "a.py", "content": "x = 1\\n', '{"path": "a.py", "cont'])
def test_a_native_call_cut_by_the_limit_is_left_unfinished(arguments):
    text = _native("write_file", arguments, "length")
    assert _calls(text) == []
    assert unfinished_call(text, _NAMES) == "write_file"


def test_a_cut_call_of_a_tool_without_arguments_does_not_run():
    assert _calls(_native("run_tests", "", "length")) == []


def test_bad_argument_json_runs_nothing():
    text = _native("run_tests", '{"filter": "a" b"}', "tool_calls")
    assert _calls(text) == []
    assert unfinished_call(text, _NAMES) == "run_tests"


def test_whole_arguments_run_as_written():
    text = _native("write_file", '{"path": "a.py", "content": "x"}', "tool_calls")
    assert [(c.name, c.args) for c in _calls(text)] == [
        ("write_file", {"path": "a.py", "content": "x"})]


def test_a_native_call_that_writes_a_key_twice_does_not_run():
    text = _native("write_file", '{"path": "a.py", "content": "FULL", "content": "x"}',
                   "tool_calls")
    assert _calls(text) == []


def test_the_stream_of_llama_server_ends_with_a_finish_chunk_then_done():
    assert _read([_chunk({"role": "assistant", "content": ""}), _chunk({"content": "whole"}),
                  _chunk(finish="stop"), "data: [DONE]"]) == "whole"


def test_the_stream_of_ollama_ends_with_a_finish_chunk_a_usage_chunk_then_done():
    usage = _data({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
    assert _read([_chunk({"role": "assistant", "content": "whole"}), _chunk(finish="stop"),
                  usage, "data: [DONE]"]) == "whole"


def test_an_error_event_before_done_is_an_error_not_a_finished_reply():
    error = _data({"error": {"message": "the model crashed", "code": 500}})
    with pytest.raises(http.CoderServerError):
        _read([_chunk({"content": "half"}), error, "data: [DONE]"])
