# SPDX-License-Identifier: AGPL-3.0-or-later
"""A reply generated without the grammar its request carried says so.

The GGUF backend marks such a reply (``last_grammar_dropped``: a lazy grammar
whose native sampler faulted, or a grammar left out once the fault latched),
the Engine passes it on, and every route that takes a client's grammar carries
``localm_grammar: "dropped"`` on the reply's response object or finish chunk:
``/v1/chat/completions``, ``/v1/completions`` and ``/v1/responses``, streamed and
not. A reply whose grammar was applied carries no such field. The route tests
drive the real GGUF backend, over a stand-in for its worker process, through
the real Engine and the real routes."""

from __future__ import annotations

import json
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from localm.inference.backends.base import (
    GRAMMAR_FAILED_THIS_REPLY_MESSAGE, GRAMMAR_FAULTED_MESSAGE, BaseBackend,
    GrammarUnsupportedError,
)
from localm.inference.backends.gguf import GgufBackend
from localm.inference.engine import Engine
from localm.inference.http_server import create_app
from localm.inference.protocol import GRAMMAR_DROPPED, GRAMMAR_FIELD, grammar_dropped_in

_MSG = [{"role": "user", "content": "write a.txt"}]
_GRAMMAR = 'root ::= "{" [a-z]* "}"'
_TRIGGERS = [r"(<tool_call>[\s\S]*)"]
_REPLY = '<tool_call>\n{"name": "write_file", "args": {"path": "a.txt", "content": "1"}}\n'


class _Worker:
    """Stands in for the GGUF worker process: each generation answers the next
    of *replies* (then "Done."), or *check* when the last message is the
    coder's "[tool-call check]" question, and the done report says the grammar
    sampler faulted for a request that carried a grammar when *faults*. A
    generation closed before its end still stores its done report, as
    ``ModelRunner.chat_stream`` does when it drains the worker."""

    def __init__(self, replies=(), *, faults: bool = True, check: str = "[run]") -> None:
        self.replies = list(replies)
        self.faults = faults
        self.check = check
        self.requests: list[dict] = []
        self.last_done: dict | None = None

    def check_grammar(self, grammar: str) -> None:
        return None

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def count_messages_tokens(self, messages: list) -> int:
        return sum(self.count_tokens(str(m.get("content", ""))) for m in messages)

    def chat_stream(self, **kwargs) -> Iterator[str]:
        self.requests.append(kwargs)
        self.last_done = None
        messages = kwargs.get("messages") or [{}]
        if str(messages[-1].get("content", "")).startswith("[tool-call check]"):
            reply = self.check
        else:
            reply = self.replies.pop(0) if self.replies else "Done."
        done = {"finish_reason": "stop",
                "grammar_unsupported": bool(self.faults and kwargs.get("grammar"))}
        try:
            for i in range(0, len(reply), 9):
                yield reply[i:i + 9]
        except GeneratorExit:
            # Closed early: the real runner drains the worker's done report.
            self.last_done = done
            raise
        self.last_done = done


def gguf(worker: _Worker, n_ctx: int = 4096) -> GgufBackend:
    """A GGUF backend loaded with a *n_ctx* window, its worker *worker*."""
    backend = GgufBackend("does-not-exist.gguf", n_ctx=n_ctx)
    backend._loaded = True
    backend._runner = worker   # pyright: ignore[reportAttributeAccessIssue]
    return backend


class EngineOver(Engine):
    """A real Engine over a hand-built backend (``Engine.__init__`` would look
    for a real model file)."""

    def __init__(self, backend: BaseBackend) -> None:
        from localm.inference.engine import _LOAD_LOCK
        self.model_path = "test-model.gguf"
        self.display_name = "test-model"
        self._load_lock = _LOAD_LOCK
        self._backend = backend
        self.active_requests = 0
        self.unloading = False


def _lazy(**over) -> dict:
    body = {"model": "test-model", "messages": _MSG, "grammar": _GRAMMAR,
            "grammar_lazy": True, "grammar_triggers": _TRIGGERS, "stream": False}
    body.update(over)
    return body


def _sse(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(json.loads(line[6:]))
    return out


def _finish_chunks(chunks: list[dict]) -> list[dict]:
    return [c for c in chunks
            if c.get("choices") and c["choices"][0].get("finish_reason")]


# --- the backend ------------------------------------------------------------

def test_a_lazy_grammar_that_faulted_is_marked_dropped_and_kept():
    backend = gguf(_Worker([_REPLY]))
    out = "".join(backend.chat_stream(_MSG, grammar=_GRAMMAR, grammar_lazy=True,
                                      grammar_triggers=_TRIGGERS))
    assert out == _REPLY
    assert backend.last_grammar_dropped is True
    assert EngineOver(backend).last_grammar_dropped is True


def test_a_grammar_that_held_is_not_marked():
    backend = gguf(_Worker([_REPLY], faults=False))
    "".join(backend.chat_stream(_MSG, grammar=_GRAMMAR, grammar_lazy=True,
                                grammar_triggers=_TRIGGERS))
    assert backend.last_grammar_dropped is False
    assert EngineOver(backend).last_grammar_dropped is False


def test_a_reply_without_a_grammar_is_not_marked():
    backend = gguf(_Worker([_REPLY]))
    "".join(backend.chat_stream(_MSG))
    assert backend.last_grammar_dropped is False


def test_the_mark_belongs_to_one_reply():
    backend = gguf(_Worker([_REPLY, "plain"]))
    "".join(backend.chat_stream(_MSG, grammar=_GRAMMAR, grammar_lazy=True,
                                grammar_triggers=_TRIGGERS))
    assert backend.last_grammar_dropped is True
    "".join(backend.chat_stream(_MSG))
    assert backend.last_grammar_dropped is False


def test_a_grammar_left_out_after_the_fault_latched_is_marked():
    worker = _Worker([_REPLY, "second"])
    backend = gguf(worker)
    "".join(backend.chat_stream(_MSG, grammar=_GRAMMAR, grammar_lazy=True,
                                grammar_triggers=_TRIGGERS))
    assert "".join(backend.chat_stream(_MSG, grammar=_GRAMMAR, grammar_lazy=True,
                                       grammar_triggers=_TRIGGERS)) == "second"
    assert worker.requests[1]["grammar"] is None
    assert backend.last_grammar_dropped is True


def test_a_forced_reply_that_faulted_beside_the_one_that_latched_still_fails():
    backend = gguf(_Worker(["{y"]))
    gen = backend.chat_stream(_MSG, grammar=_GRAMMAR)
    assert next(gen) == "{y"
    backend._grammar_unsupported = True
    with pytest.raises(GrammarUnsupportedError) as err:
        "".join(gen)
    assert str(err.value) == GRAMMAR_FAILED_THIS_REPLY_MESSAGE
    assert backend.last_grammar_dropped is False


def test_a_lazy_reply_that_faulted_beside_the_one_that_latched_is_marked():
    backend = gguf(_Worker([_REPLY]))
    gen = backend.chat_stream(_MSG, grammar=_GRAMMAR, grammar_lazy=True,
                              grammar_triggers=_TRIGGERS)
    first = next(gen)
    backend._grammar_unsupported = True
    assert first + "".join(gen) == _REPLY
    assert backend.last_grammar_dropped is True


def test_a_reply_closed_before_its_end_is_still_marked_and_latches():
    backend = gguf(_Worker([_REPLY]))
    gen = backend.chat_stream(_MSG, grammar=_GRAMMAR, grammar_lazy=True,
                              grammar_triggers=_TRIGGERS)
    next(gen)
    gen.close()
    assert backend.last_grammar_dropped is True
    assert backend._grammar_unsupported is True


def test_a_forced_grammar_after_the_latch_is_refused_not_dropped():
    worker = _Worker(["{x}"])
    backend = gguf(worker)
    backend._grammar_unsupported = True
    with pytest.raises(GrammarUnsupportedError) as err:
        "".join(backend.chat_stream(_MSG, grammar=_GRAMMAR))
    assert str(err.value) == GRAMMAR_FAULTED_MESSAGE
    assert worker.requests == []


# --- /v1/chat/completions ---------------------------------------------------

@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_a_reply_a_stop_sequence_ended_still_says_so(stream):
    engine = EngineOver(gguf(_Worker(["Hello there STOP and a long tail of more text"])))
    with TestClient(create_app(engine)) as client:
        r = client.post("/v1/chat/completions", json=_lazy(stream=stream, stop=["STOP"]))
        again = client.post("/v1/chat/completions", json=_lazy())
    assert r.status_code == 200, r.text
    if stream:
        assert grammar_dropped_in(_finish_chunks(_sse(r.text))[0])
    else:
        assert r.json()[GRAMMAR_FIELD] == GRAMMAR_DROPPED
    assert again.status_code == 400 and GRAMMAR_FAULTED_MESSAGE in again.text


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_the_chat_route_says_a_reply_was_made_without_its_grammar(stream):
    engine = EngineOver(gguf(_Worker([_REPLY])))
    with TestClient(create_app(engine)) as client:
        r = client.post("/v1/chat/completions", json=_lazy(stream=stream))
    assert r.status_code == 200, r.text
    if stream:
        chunks = _sse(r.text)
        finish = _finish_chunks(chunks)
        assert len(finish) == 1 and grammar_dropped_in(finish[0])
        assert [c for c in chunks if GRAMMAR_FIELD in c] == finish
    else:
        body = r.json()
        assert body[GRAMMAR_FIELD] == GRAMMAR_DROPPED
        assert body["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_the_chat_route_says_nothing_when_the_grammar_held(stream):
    engine = EngineOver(gguf(_Worker([_REPLY], faults=False)))
    with TestClient(create_app(engine)) as client:
        r = client.post("/v1/chat/completions", json=_lazy(stream=stream))
    assert r.status_code == 200, r.text
    assert GRAMMAR_FIELD not in r.text


def test_the_chat_route_says_nothing_for_a_request_without_a_grammar():
    engine = EngineOver(gguf(_Worker([_REPLY])))
    with TestClient(create_app(engine)) as client:
        r = client.post("/v1/chat/completions",
                        json={"model": "test-model", "messages": _MSG, "stream": True})
    assert r.status_code == 200, r.text
    assert GRAMMAR_FIELD not in r.text


def test_after_the_fault_a_grammar_request_is_refused_with_the_faulted_reason():
    engine = EngineOver(gguf(_Worker([_REPLY])))
    with TestClient(create_app(engine)) as client:
        first = client.post("/v1/chat/completions", json=_lazy())
        second = client.post("/v1/chat/completions", json=_lazy())
    assert first.json()[GRAMMAR_FIELD] == GRAMMAR_DROPPED
    assert second.status_code == 400
    assert GRAMMAR_FAULTED_MESSAGE in second.text


class _NoGrammarBackend(BaseBackend):
    """A backend that cannot apply grammars, answering one text."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.seen: list[dict] = []

    def load(self) -> None: ...
    def unload(self) -> None: ...

    @property
    def loaded(self) -> bool:
        return True

    def chat_stream(self, messages: list[dict], **kwargs) -> Iterator[str]:
        self.seen.append(kwargs)
        yield self.reply


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_tools_answered_without_their_grammar_say_so(stream):
    backend = _NoGrammarBackend("It is sunny.")
    tools = [{"type": "function", "function": {
        "name": "weather", "parameters": {"type": "object", "properties": {}}}}]
    with TestClient(create_app(EngineOver(backend))) as client:
        r = client.post("/v1/chat/completions", json={
            "model": "test-model", "messages": _MSG, "tools": tools, "stream": stream})
    assert r.status_code == 200, r.text
    assert backend.seen and backend.seen[0].get("grammar") is None
    if stream:
        assert grammar_dropped_in(_finish_chunks(_sse(r.text))[0])
    else:
        assert r.json()[GRAMMAR_FIELD] == GRAMMAR_DROPPED


# --- /v1/completions --------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("faults", [True, False], ids=["dropped", "applied"])
def test_the_completions_route_carries_the_field(stream, faults):
    engine = EngineOver(gguf(_Worker([_REPLY], faults=faults)))
    with TestClient(create_app(engine)) as client:
        r = client.post("/v1/completions", json={
            "model": "test-model", "prompt": "write a.txt", "grammar": _GRAMMAR,
            "grammar_lazy": True, "grammar_triggers": _TRIGGERS, "stream": stream})
    assert r.status_code == 200, r.text
    if not faults:
        assert GRAMMAR_FIELD not in r.text
    elif stream:
        finish = [c for c in _sse(r.text)
                  if c.get("choices") and c["choices"][0].get("finish_reason")]
        assert len(finish) == 1 and grammar_dropped_in(finish[0])
    else:
        assert r.json()[GRAMMAR_FIELD] == GRAMMAR_DROPPED


# --- /v1/responses ----------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("faults", [True, False], ids=["dropped", "applied"])
def test_the_responses_route_carries_the_field(stream, faults):
    engine = EngineOver(gguf(_Worker(["Sure."], faults=faults)))
    with TestClient(create_app(engine)) as client:
        r = client.post("/v1/responses", json={
            "model": "test-model", "input": "write a.txt", "grammar": _GRAMMAR,
            "grammar_lazy": True, "grammar_triggers": _TRIGGERS, "stream": stream,
            "store": False})
    assert r.status_code == 200, r.text
    if stream:
        done = [json.loads(line[6:]) for line in r.text.splitlines()
                if line.startswith("data: ") and '"response.completed"' in line]
        assert len(done) == 1
        final = done[0]["response"]
    else:
        final = r.json()
    assert final["status"] == "completed"
    assert grammar_dropped_in(final) is faults
    assert (GRAMMAR_FIELD in final) is faults
