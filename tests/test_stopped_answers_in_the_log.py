# SPDX-License-Identifier: AGPL-3.0-or-later
"""A reply that breaks off is in the session log once: the question, the text so far and
the mark ``stopped``."""
from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest

import localm.audit as audit
from localm.inference import http_server as hs
from localm.inference.backends.base import ContextCapacityExceededError

ASKED = [{"role": "user", "content": "what is rust"}]


class _Engine:
    """Says *words* one after the other and then waits until it is stopped, or ends when
    *ends*. The first *refusals* tries are refused for want of room."""

    display_name = "m"
    model_path = ""
    gpu_placement = None
    last_finish_reason = "stop"
    supports_images = True
    supports_raw_prompt = True
    loaded = True

    def __init__(self, words=("Rust ", "is "), ends=False, refusals=0, fails=False):
        self.words, self.ends, self.refusals, self.fails = words, ends, refusals, fails

    def count_messages_tokens(self, messages):
        return 3

    def count_tokens(self, text):
        return 2

    def context_capacity(self):
        return None

    refresh_context_capacity = context_capacity

    def unload(self):
        pass

    def chat_stream(self, messages, **kwargs):
        from localm.inference.backends.base import stream_stop_requested
        if self.refusals:
            self.refusals -= 1
            raise ContextCapacityExceededError("no room")
        yield from self.words
        if self.fails:
            raise RuntimeError("boom")
        end = time.monotonic() + 10
        while not self.ends and not stream_stop_requested() and time.monotonic() < end:
            time.sleep(0.005)


@pytest.fixture
def log(tmp_path, monkeypatch):
    """``log()``: the lines ``(type, text)`` of the exchanges in the log; ``log.text()`` the
    transcript; ``log.recorder`` what writes both."""
    monkeypatch.setenv("LOCALM_MODE", "full")
    monkeypatch.setattr(audit, "_SESSIONS_DIR", tmp_path / "sessions")

    def lines():
        rows = [json.loads(line) for path in (tmp_path / "sessions").glob("*.jsonl")
                for line in path.read_text(encoding="utf-8").splitlines()]
        return [(r["type"], r["data"].get("content", r["data"].get("message"))) for r in rows
                if r["type"] in ("user", "llm") or r["data"].get("kind") == "finish_reason"]

    lines.text = lambda: "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "sessions").glob("*.md"))
    lines.recorder = audit.SessionRecorder("server")
    yield lines
    lines.recorder.close()


def _stopped(text):
    return [("user", "what is rust"), ("llm", text), ("notice", "stopped")]


async def _until(stream, said):
    async for chunk in stream:
        if said in chunk:
            return


STREAMS = pytest.mark.parametrize("stream", [hs._stream_sse, hs._stream_sse_completion])


@STREAMS
@pytest.mark.parametrize("how", ["closed", "cancelled"])
def test_the_text_so_far_is_recorded(log, stream, how):
    async def drive():
        reply = stream(_Engine(), ASKED, "m", asyncio.Semaphore(1), audit=log.recorder)
        if how == "closed":
            await _until(reply, '"is "')
            await reply.aclose()
            return
        said = asyncio.Event()

        async def read():
            async for chunk in reply:
                if '"is "' in chunk:
                    said.set()

        reader = asyncio.ensure_future(read())
        await said.wait()
        await asyncio.sleep(0.05)
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader

    asyncio.run(drive())
    assert log() == _stopped("Rust is ")
    assert "Rust is" in log.text() and log.text().count("[finish_reason: stopped]") == 1


@STREAMS
def test_a_stop_before_the_first_word_records_the_question(log, stream):
    async def drive():
        reply = stream(_Engine(words=()), ASKED, "m", asyncio.Semaphore(1), audit=log.recorder)
        reader = asyncio.ensure_future(_until(reply, "never said"))
        await asyncio.sleep(0.1)
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
        await reply.aclose()

    asyncio.run(drive())
    assert log() == _stopped("")


def test_a_stop_while_another_answer_has_the_model_records_the_question(log):
    async def drive():
        busy = asyncio.Semaphore(1)
        await busy.acquire()
        reply = hs._stream_sse(_Engine(), ASKED, "m", busy, audit=log.recorder)
        await _until(reply, "status")
        await reply.aclose()

    asyncio.run(drive())
    assert log() == _stopped("")


def test_a_stop_in_the_second_try_is_recorded_once(log):
    async def drive():
        reply = hs._stream_sse(_Engine(refusals=1), ASKED, "m", asyncio.Semaphore(1), audit=log.recorder)
        await _until(reply, '"is "')
        await reply.aclose()

    asyncio.run(drive())
    assert log() == _stopped("Rust is ")


@STREAMS
def test_a_failed_reply_left_at_its_error_is_recorded_as_failed(log, stream):
    async def drive():
        reply = stream(_Engine(fails=True), ASKED, "m", asyncio.Semaphore(1), audit=log.recorder)
        await _until(reply, "boom")
        await reply.aclose()

    asyncio.run(drive())
    asked, said, notice = log()
    assert said[1].startswith("Rust is ") and "boom" in said[1] and notice == ("notice", "error")


@STREAMS
def test_what_follows_a_stop_word_is_not_recorded(log, stream):
    """The reply is left at the piece that holds the stop word."""
    async def drive():
        reply = stream(_Engine(words=("Rust ", "is END secret")), ASKED, "m", asyncio.Semaphore(1),
                       audit=log.recorder, stop=["END"])
        await _until(reply, '"is "')
        await reply.aclose()

    asyncio.run(drive())
    assert log() == _stopped("Rust is ")


def test_a_question_too_long_for_the_model_is_not_recorded_when_left_at_the_refusal(log, monkeypatch):
    async def nothing_to_compact(engine, messages, request=None):
        return messages, False, False

    monkeypatch.setattr(hs, "_compact_for_capacity", nothing_to_compact)
    engine = _Engine()
    engine.context_capacity = lambda: 2

    async def drive():
        reply = hs._stream_sse(engine, ASKED, "m", asyncio.Semaphore(1), audit=log.recorder,
                               prompt_tokens=3, compact=True)
        await _until(reply, "localm_error")
        await reply.aclose()

    asyncio.run(drive())
    assert log() == []


@STREAMS
def test_a_whole_reply_is_recorded_once_also_when_closed_at_its_last_chunk(log, stream):
    async def drive():
        for last in ("[DONE]", '"finish_reason":"stop"' if stream is hs._stream_sse else '"finish_reason": "stop"'):
            reply = stream(_Engine(ends=True), ASKED, "m", asyncio.Semaphore(1), audit=log.recorder)
            await _until(reply, last)
            await reply.aclose()

    asyncio.run(drive())
    assert log() == [("user", "what is rust"), ("llm", "Rust is ")] * 2


async def _ask_and_leave(app, seen: str):
    """POST a streamed chat to *app* and leave once *seen* was sent."""
    left, body = asyncio.Event(), json.dumps({"model": "m", "stream": True, "messages": ASKED}).encode()
    sent = []

    async def receive():
        if not sent:
            sent.append(True)
            return {"type": "http.request", "body": body, "more_body": False}
        await left.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if seen.encode() in message.get("body", b""):
            left.set()

    await asyncio.wait_for(app({
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
        "query_string": b"", "root_path": "", "client": ("127.0.0.1", 5), "server": ("127.0.0.1", 80),
        "headers": [(b"host", b"127.0.0.1"), (b"content-type", b"application/json")]}, receive, send), 20)


@pytest.fixture
def app(log, monkeypatch):
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    return hs.create_app(_Engine())


async def _written(log):
    for _ in range(200):
        if log():
            return
        await asyncio.sleep(0.02)


def test_a_client_that_leaves_the_server_is_recorded(log, app):
    async def drive():
        await _ask_and_leave(app, "is ")
        await _written(log)

    asyncio.run(drive())
    assert log() == _stopped("Rust is ")


def test_a_request_that_is_cancelled_before_the_stream_opens_is_recorded(log, app, monkeypatch):
    found = hs.get_engine

    async def slow(*args, **kwargs):
        await asyncio.sleep(0.3)
        return await found(*args, **kwargs)

    monkeypatch.setattr(hs, "get_engine", slow)

    async def drive():
        request = asyncio.ensure_future(_ask_and_leave(app, "never sent"))
        await asyncio.sleep(0.2)
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        await _written(log)

    asyncio.run(drive())
    assert log() == _stopped("")


@pytest.mark.parametrize("fails", [False, True])
def test_a_stop_while_the_model_loads_is_recorded_with_what_the_hooks_say(log, app, monkeypatch, fails, tmp_path):
    """The line is written when the preparation is done. One that failed writes none."""
    go, ended = threading.Event(), []
    found = hs.get_engine

    async def slow(*args, **kwargs):
        while not go.is_set():
            await asyncio.sleep(0.01)
        ended.append(True)
        if fails:
            raise hs.HTTPException(503, "no room")
        return await found(*args, **kwargs)

    def silent(messages, ctx):
        messages[-1]["learn"] = False
        return messages

    monkeypatch.setattr(hs, "get_engine", slow)
    app.state.chat_pipeline.add_hook("inlet", silent, plugin="t")

    async def drive():
        await _ask_and_leave(app, "status")
        assert log() == []
        go.set()
        if not fails:
            await _written(log)
        while not ended:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)

    asyncio.run(drive())
    assert log() == ([] if fails else _stopped(""))
    if not fails:
        rows = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "sessions").glob("*.jsonl"))
        assert '"learn": false' in rows or '"learn":false' in rows


def test_privacy_mode_records_nothing(log, monkeypatch):
    monkeypatch.setenv("LOCALM_MODE", "privacy")

    async def drive():
        reply = hs._stream_sse(_Engine(), ASKED, "m", asyncio.Semaphore(1), audit=log.recorder)
        await _until(reply, '"is "')
        await reply.aclose()

    asyncio.run(drive())
    assert log() == []
