# SPDX-License-Identifier: AGPL-3.0-or-later
"""A coder session's events stream: a reader that lost its connection carries on
after the number of the last event it got, with nothing missing and nothing
twice, and an open stream holds no thread."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from localm.executor import get_plugin_executor
from localm.plugins.builtin.coder import plug
from localm.plugins.coder import sessions as sessions_mod
from localm.plugins.coder.sessions import CoderSession

pytestmark = pytest.mark.usefixtures("close_coder_sessions")


class _Quiet:
    model_id = "stub-model"
    native_tools = False
    supports_native_tools = True
    supports_grammar = False
    last_usage = None

    def set_tools(self, defs):
        pass


@pytest.fixture
def session(tmp_path):
    made = CoderSession(tmp_path, _Quiet(), auto_verify=False, mode="privacy")
    yield made
    if not made.closed:
        made.close()


def _texts(frames):
    return "".join(e.get("text", "") for _, e in frames if e.get("type") == "token")


def _say(session, *words):
    for word in words:
        session._push({"type": "token", "text": word})


def _nothing():
    pass


def test_a_reader_carries_on_at_every_point_of_streamed_text(session):
    start = session._number
    _say(session, *"abcdefgh")
    numbers = [n for n, e in session._recent if e.get("type") == "token"]
    assert numbers == list(range(start + 1, start + 9))
    for at, number in enumerate(numbers):
        first, q = session.follow(_nothing, after=number)
        assert _texts(first) == "abcdefgh"[at + 1:], number
        assert not any(e["type"] in ("reset", "replay_done") for _, e in first)
        session.unsubscribe(q)


def test_events_of_an_open_stream_keep_their_numbers(session):
    _, q = session.follow(_nothing, after=session._number)
    before = session._number
    _say(session, "one ", "two ")
    got, lost = session.take(q)
    assert ([(n - before, e["text"]) for n, e in got], lost) == ([(1, "one "), (2, "two ")], False)
    assert session.take(q) == ([], False)
    assert "seq" not in json.dumps(session.history)


@pytest.mark.parametrize("after", ["too old", "from another life"])
def test_a_number_that_is_not_kept_starts_the_page_anew(session, monkeypatch, after):
    _say(session, "a", "b", "c")
    session._recent.popleft()
    while session._recent[0][1].get("text") != "c":
        session._recent.popleft()
    number = session._number - 2 if after == "too old" else session._number + 50
    first, _ = session.follow(_nothing, after=number)
    assert first[0] == (None, {"type": "reset"})
    assert _texts(first) == "abc"
    assert first[-1] == (session._number, {"type": "replay_done", "asks_kept": []})


def test_what_was_forgotten_is_not_sent_again_and_leaves_the_page(session):
    _say(session, "Rex ", "sleeps")
    seen = session._number
    session.rewrite_shown(lambda text: text.replace("Rex", "-"))
    first, _ = session.follow(_nothing, after=seen)
    assert first[0][1] == {"type": "reset"}
    assert _texts(first) == "- sleeps"
    assert "Rex" not in json.dumps([e for _, e in session._recent])
    again, _ = session.follow(_nothing, after=session._number)
    assert again == []


def test_a_question_changed_with_its_answer_starts_the_page_anew(session):
    ask = {"type": "confirm_request", "tool": "run_shell", "args": {"command": "echo Rex"},
           "diff": None, "confirm_id": "1"}
    session._push(ask)
    session.rewrite_shown(lambda text: text.replace("Rex", "-"))
    seen = session._number
    session._push({"type": "confirm_resolved", "confirm_id": "1", "approved": True, "timed_out": False})
    first, _ = session.follow(_nothing, after=seen)
    assert first[0][1] == {"type": "reset"}
    assert "Rex" not in json.dumps(first)


@pytest.mark.parametrize("how", [{"after": 0}, {"replay": True}, {}])
def test_a_reader_so_slow_that_events_were_lost(session, monkeypatch, how):
    monkeypatch.setattr(sessions_mod, "_QUEUE_MAX", 3)

    async def run():
        stream = await _open(session, **how)
        while True:
            frame = asyncio.ensure_future(_next(stream))
            await asyncio.sleep(0.05)
            if not frame.done():
                _say(session, *"abcde")
            got = await frame
            if got.get("type") == "token":
                return got["text"]

    if how:
        with pytest.raises(StopAsyncIteration):
            asyncio.run(run())
    else:
        assert asyncio.run(run()) == "c"


def test_a_stream_whose_loop_is_gone_does_not_stop_the_others(session):
    def gone():
        raise RuntimeError("Event loop is closed")
    session.follow(gone, after=session._number)
    _, alive = session.follow(_nothing, after=session._number)
    _say(session, "still here")
    assert [e["text"] for _, e in session.take(alive)[0]] == ["still here"]
    assert session._subscribers == [alive]


async def _open(session, **how):
    request = SimpleNamespace(state=SimpleNamespace(coder_session=session))
    return (await plug.session_events("id", request, **{"replay": False, "after": None, **how})).body_iterator


async def _next(stream):
    frame = await asyncio.wait_for(anext(stream), 10)
    return json.loads(frame.removeprefix("data: ")) if frame.startswith("data: ") else frame


def test_more_open_streams_than_threads_leave_every_thread_free(session):
    async def run():
        count = get_plugin_executor()._max_workers + 4
        streams = [await _open(session, after=session._number) for _ in range(count)]
        waits = [asyncio.ensure_future(_next(s)) for s in streams]
        await asyncio.sleep(0.2)
        loop = asyncio.get_running_loop()
        free = await asyncio.wait_for(loop.run_in_executor(get_plugin_executor(), lambda: "free"), 5)
        await loop.run_in_executor(None, _say, session, "hello")
        got = await asyncio.gather(*waits)
        for s in streams:
            await s.aclose()
        return free, got

    free, got = asyncio.run(run())
    assert free == "free"
    assert {(e["text"], e["seq"]) for e in got} == {("hello", session._number)}
    assert session._subscribers == []


def test_the_stream_says_reset_then_everything_then_where_it_ends(session):
    _say(session, "a", "b")
    session._recent.clear()

    async def run():
        stream = await _open(session, after=1)
        out = [await _next(stream)]
        while out[-1].get("type") != "replay_done":
            out.append(await _next(stream))
        await stream.aclose()
        return out

    out = asyncio.run(run())
    assert out[0] == {"type": "reset"}
    assert out[-1] == {"type": "replay_done", "asks_kept": [], "seq": session._number}
    assert all("seq" not in e for e in out[:-1])


def test_a_closed_session_ends_a_stream_that_carries_on(session):
    session.close()

    async def run():
        return [json.loads(f.removeprefix("data: ")) async for f in await _open(session, after=session._number)]

    assert [e["type"] for e in asyncio.run(asyncio.wait_for(run(), 10))] == ["closed"]
