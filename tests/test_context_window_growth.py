# SPDX-License-Identifier: AGPL-3.0-or-later
"""A request that does not fit the loaded model's context window grows the
window (a reload with a larger reserved window) instead of being refused, and
a refusal that remains names the setting or limit that holds the window, never
a command.

Driven through the real chat and completions routes and switch_engine with a
backend stand-in that reports its window, the way tests/
test_context_capacity_guard.py drives the capacity guard."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from localm.inference import compact, http_server as hs
from localm.inference.backends.base import ContextCapacityExceededError
from localm.inference.http_server import create_app
from localm.inference.protocol import GROWING_CONTEXT_STATUS
from tests.test_context_capacity_guard import (_SKIP_ROLE_NUDGE_SYSTEM, _EngineWithBackend,
                                               _MockBackend)


class _GrowableBackend(_MockBackend):
    """A backend that reserves context windows: a load after
    ``Engine.reserve_context`` reports the reserved window."""

    def __init__(self, capacity, limit=(None, None)):
        super().__init__(capacity)
        self.ctx_reserve = 0
        self._limit = limit
        self.loads = 0

    def ctx_reserve_limit(self):
        return self._limit

    def load(self):
        super().load()
        self.loads += 1
        if self.ctx_reserve:
            self.effective_ctx_max = max(self.effective_ctx_max, self.ctx_reserve)


@pytest.fixture(autouse=True)
def _clean_registries():
    yield
    for d in (hs._engines, hs._engines_lru, hs._inference_sems, hs._requested_context):
        d.clear()


def _post_chat(client, content, **extra):
    return client.post("/v1/chat/completions", json={
        "model": "test-cap-model", "stream": False,
        "messages": [_SKIP_ROLE_NUDGE_SYSTEM, {"role": "user", "content": content}],
        **extra})


class TestGrowInsteadOfRefuse:
    def test_an_overflowing_prompt_reloads_with_a_larger_window_and_is_answered(self):
        backend = _GrowableBackend(capacity=100)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = _post_chat(client, "x" * 150)

        assert resp.status_code == 200, resp.text
        assert resp.json()["choices"][0]["message"]["content"] == "Hello world!"
        assert backend.ctx_reserve == hs._CONTEXT_GROW_STEP
        assert backend.effective_ctx_max == hs._CONTEXT_GROW_STEP
        assert backend.loads == 1, "one reload"

    def test_a_window_that_already_holds_the_request_is_not_reloaded(self):
        backend = _GrowableBackend(capacity=32768)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = _post_chat(client, "hi", context_reserve=32768)

        assert resp.status_code == 200
        assert backend.loads == 0

    def test_the_trained_window_stops_the_growth_and_the_refusal_says_so(self):
        backend = _GrowableBackend(capacity=100, limit=(150, "trained"))
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = _post_chat(client, "x" * 150)

        assert resp.status_code == 413
        detail = resp.json()["detail"]
        assert "150-token context window this model was trained for" in detail
        assert "localm config" not in detail
        assert backend.loads == 1

    def test_a_fixed_ceiling_names_the_setting_without_a_command(self):
        backend = _GrowableBackend(capacity=100, limit=(100, "n_ctx_max"))
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = _post_chat(client, "x" * 150)

        assert resp.status_code == 413
        detail = resp.json()["detail"]
        assert "set by Context window (max) (n_ctx_max)" in detail
        assert "localm config" not in detail
        assert backend.loads == 0, "nothing to grow to"

    def test_completions_grow_too(self):
        backend = _GrowableBackend(capacity=100)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = client.post("/v1/completions", json={
            "model": "test-cap-model", "prompt": "x" * 150, "stream": False})

        assert resp.status_code == 200, resp.text
        assert backend.effective_ctx_max == hs._CONTEXT_GROW_STEP

    def test_a_backend_that_cannot_reserve_is_refused_as_before(self):
        backend = _MockBackend(capacity=100)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = _post_chat(client, "x" * 150)

        assert resp.status_code == 413
        assert "the model's 100-token context window" in resp.json()["detail"]


class TestGrowDue:
    def _engine(self, capacity=100, busy=0):
        engine = _EngineWithBackend(_GrowableBackend(capacity))
        engine.active_requests = busy
        return engine

    def test_due_when_idle_and_smaller(self):
        assert hs._context_grow_due(self._engine(), 200) is True

    def test_not_due_while_another_request_holds_it(self):
        assert hs._context_grow_due(self._engine(busy=1), 200) is False

    def test_not_due_when_the_window_already_holds_it(self):
        assert hs._context_grow_due(self._engine(), 100) is False

    def test_not_due_for_a_backend_without_reserved_windows(self):
        assert hs._context_grow_due(_EngineWithBackend(_MockBackend(100)), 200) is False

    def test_switch_engine_reloads_the_same_engine_and_reports_the_status(self):
        engine = self._engine()
        hs._engines["m"] = engine
        hs._engines_lru.append("m")
        said = []

        async def _go():
            return await hs.switch_engine("m", None, preempt=False, activate=False,
                                          reserve_ctx=4096, on_status=said.append)

        from unittest.mock import patch
        with patch("localm.config.load_registry", return_value={}), \
                patch("localm.model_manager.get_model_info", return_value=None):
            result = asyncio.run(_go())

        assert result["status"] == "loaded"
        assert hs._engines["m"] is engine and engine.loaded
        assert engine._backend.effective_ctx_max == 4096
        assert said[0] == GROWING_CONTEXT_STATUS


class TestWanted:
    @pytest.mark.parametrize("prompt,min_context,capacity,expected", [
        (100, None, 8192, None),
        (7000, None, 8192, 2 * 8192),
        (20000, None, 8192, 20000 + 2048),
        (29500, None, 32768, 2 * 32768),
        (100, 32768, 8192, 32768),
        (100, 9000, 8192, 9000),
        (40000, 32768, 8192, 40000 + 2048),
        (100, None, None, None),
        (100, 4096, 8192, None),
    ])
    def test_the_prompt_plus_its_reply_buffer_at_least_doubled_or_the_declared_window(
            self, prompt, min_context, capacity, expected):
        engine = _EngineWithBackend(_MockBackend(capacity))
        assert hs.context_window_wanted(engine, prompt, min_context, capacity) == expected


class TestGrowthSafety:
    def test_a_reload_that_does_not_grow_the_window_is_not_repeated(self):
        backend = _GrowableBackend(capacity=100)

        def _load_without_growing():
            backend._loaded = True
            backend.unloaded = False
            backend.loads += 1

        backend.load = _load_without_growing
        client = TestClient(create_app(_EngineWithBackend(backend)))

        first = _post_chat(client, "x" * 150)
        second = _post_chat(client, "x" * 150)

        assert first.status_code == second.status_code == 413
        assert backend.loads == 1, "the second request does not reload again"

    def test_a_model_whose_files_cannot_be_resolved_is_used_as_loaded(self, monkeypatch):
        backend = _GrowableBackend(capacity=100)
        monkeypatch.setattr("localm.config.load_registry",
                            lambda: {"other": {"path": "models/other.gguf"}})
        monkeypatch.setattr("localm.model_manager.get_model_info", lambda name: None)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = _post_chat(client, "x" * 150)

        assert resp.status_code == 413, resp.text
        assert backend.loads == 0 and backend.ctx_reserve == 0

    def test_the_request_keeps_its_pin_through_the_reload(self):
        backend = _GrowableBackend(capacity=100)
        engine = _EngineWithBackend(backend)
        seen = []
        real_load = backend.load

        def _load():
            seen.append(engine.active_requests)
            real_load()

        backend.load = _load
        client = TestClient(create_app(engine))

        resp = _post_chat(client, "x" * 150)

        assert resp.status_code == 200
        assert seen == [1], "the reload ran while the request still held the engine"
        assert engine.active_requests == 0

    def test_a_failed_growth_reload_loads_the_model_again_with_its_window(self):
        backend = _GrowableBackend(capacity=100)
        real_load = backend.load
        calls = []

        def _load():
            calls.append(backend.ctx_reserve)
            if len(calls) == 1:
                raise RuntimeError("out of memory")
            real_load()

        backend.load = _load
        engine = _EngineWithBackend(backend)
        client = TestClient(create_app(engine))

        resp = _post_chat(client, "x" * 150)

        assert resp.status_code == 413, resp.text
        assert calls == [hs._CONTEXT_GROW_STEP, 0]
        assert hs._engines["test-cap-model"].loaded

    @staticmethod
    def _failing_first_load(backend, during=None):
        real_load = backend.load
        calls = []

        def _load():
            calls.append(backend.ctx_reserve)
            if len(calls) == 1:
                if during is not None:
                    during()
                raise RuntimeError("out of memory")
            real_load()

        backend.load = _load
        return calls

    def test_a_failed_growth_reload_leaves_the_active_model_active(self):
        backend = _GrowableBackend(capacity=100)
        calls = self._failing_first_load(backend)
        engine = _EngineWithBackend(backend)
        client = TestClient(create_app(engine))
        assert client.get("/health").json()["loaded"] is True

        resp = _post_chat(client, "x" * 150)

        assert resp.status_code == 413, resp.text
        assert len(calls) == 2, "the fault fired and the model loaded again"
        assert hs._active_model_name == "test-cap-model"
        assert hs._engine is engine
        assert client.get("/health").json()["loaded"] is True
        listed = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
        assert listed["test-cap-model"]["active"] is True

    def test_a_failed_growth_reload_of_another_model_does_not_make_it_active(self, monkeypatch):
        backend = _GrowableBackend(capacity=100)
        calls = self._failing_first_load(backend)
        engine = _EngineWithBackend(backend, display_name="m")
        engine.active_requests = 1
        other = _EngineWithBackend(_GrowableBackend(capacity=100), display_name="other")
        hs._engines.update({"m": engine, "other": other})
        monkeypatch.setattr(hs, "_active_model_name", "other")
        monkeypatch.setattr(hs, "_engine", other)
        monkeypatch.setattr("localm.config.load_registry", lambda: {})
        monkeypatch.setattr("localm.model_manager.get_model_info", lambda name: None)

        answering = asyncio.run(hs.grow_context_window(engine, 4096))

        assert answering is engine and engine.loaded
        assert len(calls) == 2
        assert hs._active_model_name == "other"
        assert hs._engine is other

    def test_a_model_made_active_during_a_failed_reload_stays_active(self, monkeypatch):
        backend = _GrowableBackend(capacity=100)
        calls = self._failing_first_load(
            backend, during=lambda: setattr(hs, "_active_model_name", "other"))
        client = TestClient(create_app(_EngineWithBackend(backend)))
        hs._engines["other"] = _EngineWithBackend(_GrowableBackend(capacity=100),
                                                  display_name="other")
        monkeypatch.setattr(hs, "_active_model_name", hs._active_model_name)

        resp = _post_chat(client, "x" * 150)

        assert resp.status_code == 413, resp.text
        assert len(calls) == 2
        assert hs._active_model_name == "other"


def _long_chat(turns, size=400):
    """A chat of *turns* user and assistant pairs of *size* tokens each (one
    token a character on the stand-in backend), ending on a new user message."""
    messages = [_SKIP_ROLE_NUDGE_SYSTEM]
    for i in range(turns):
        messages.append({"role": "user", "content": f"{i} " + "u" * size})
        messages.append({"role": "assistant", "content": f"{i} " + "a" * size})
    messages.append({"role": "user", "content": "and now?"})
    return messages


def _post_messages(client, messages, stream=False, **extra):
    return client.post("/v1/chat/completions", json={
        "model": "test-cap-model", "stream": stream, "messages": messages, **extra})


def _stream_statuses(resp):
    """The status codes of an SSE reply, and whether it ended on an error."""
    codes, errored = [], False
    for line in resp.text.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        chunk = json.loads(line[6:])
        errored = errored or bool(chunk.get("localm_error"))
        for choice in chunk.get("choices") or []:
            code = (choice.get("delta") or {}).get("status_code")
            if code:
                codes.append(code)
    return codes, errored


class _SummaryHogBackend(_GrowableBackend):
    """A model whose summary ignores its token budget, so a compacted
    conversation can still overflow the window."""

    def chat_stream(self, messages, **kwargs):
        if "Summarise the following" in str(messages[0].get("content", "")):
            yield "s" * 9000
            return
        yield from super().chat_stream(messages, **kwargs)


class TestCompactionComesBeforeGrowth:
    def test_a_long_chat_compacts_and_keeps_the_model_loaded(self):
        backend = _GrowableBackend(capacity=16384)
        client = TestClient(create_app(_EngineWithBackend(backend)))
        messages = _long_chat(19)
        assert 16384 - 2048 < backend.count_messages_tokens(messages) <= 16384

        resp = _post_messages(client, messages)

        assert resp.status_code == 200, resp.text
        assert resp.headers["X-Localm-Context-Compacted"] == "1"
        assert backend.loads == 0
        assert backend.effective_ctx_max == 16384

    def test_a_streamed_long_chat_compacts_and_keeps_the_model_loaded(self):
        backend = _GrowableBackend(capacity=16384)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = _post_messages(client, _long_chat(19), stream=True)

        codes, errored = _stream_statuses(resp)
        assert "compacting" in codes
        assert "growing_context" not in codes
        assert not errored
        assert backend.loads == 0

    @pytest.mark.parametrize("stream", [False, True])
    def test_a_chat_far_past_the_window_never_reloads(self, stream):
        backend = _GrowableBackend(capacity=16384)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        for turns in range(15, 90, 5):
            resp = _post_messages(client, _long_chat(turns), stream=stream)
            assert resp.status_code == 200, resp.text
            if stream:
                assert not _stream_statuses(resp)[1]

        assert backend.loads == 0
        assert backend.effective_ctx_max == 16384

    @pytest.mark.parametrize("stream", [False, True])
    def test_a_message_larger_than_the_window_grows_without_compacting(self, stream):
        backend = _GrowableBackend(capacity=16384)
        client = TestClient(create_app(_EngineWithBackend(backend)))
        messages = _long_chat(5)
        messages[-1]["content"] = "p" * 20000

        resp = _post_messages(client, messages, stream=stream)

        assert resp.status_code == 200, resp.text
        if stream:
            codes, errored = _stream_statuses(resp)
            assert "compacting" not in codes
            assert not errored
        else:
            assert "X-Localm-Context-Compacted" not in resp.headers
        assert backend.loads == 1
        assert backend.effective_ctx_max == 2 * 16384

    @pytest.mark.parametrize("field", ["min_context", "context_reserve"])
    def test_a_declared_window_grows_a_chat_that_could_compact(self, field):
        backend = _GrowableBackend(capacity=16384)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = _post_messages(client, _long_chat(19), **{field: 8192})

        assert resp.status_code == 200, resp.text
        assert "X-Localm-Context-Compacted" not in resp.headers
        assert backend.loads == 1
        assert backend.effective_ctx_max == 2 * 16384

    def test_a_short_conversation_grows_since_nothing_can_compact(self):
        backend = _GrowableBackend(capacity=8192)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = _post_chat(client, "x" * 7000)

        assert resp.status_code == 200, resp.text
        assert backend.loads == 1
        assert backend.effective_ctx_max == 2 * 8192

    def test_growth_doubles_so_the_next_turns_do_not_reload(self):
        backend = _GrowableBackend(capacity=8192)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        for size in (7000, 8000, 9000, 10000, 12000):
            assert _post_chat(client, "x" * size).status_code == 200

        assert backend.loads == 1

    def test_a_window_at_its_limit_still_compacts(self):
        backend = _GrowableBackend(capacity=16384, limit=(16384, "trained"))
        client = TestClient(create_app(_EngineWithBackend(backend)))
        messages = _long_chat(5)
        messages[-1]["content"] = "p" * 13000

        resp = _post_messages(client, messages)

        assert resp.status_code == 200, resp.text
        assert resp.headers["X-Localm-Context-Compacted"] == "1"
        assert backend.loads == 0

    def test_a_compacted_prompt_that_still_overflows_grows(self):
        backend = _SummaryHogBackend(capacity=8192)
        client = TestClient(create_app(_EngineWithBackend(backend)))
        messages = _long_chat(9)
        assert backend.count_messages_tokens(messages) > 8192 - 2048

        resp = _post_messages(client, messages)

        assert resp.status_code == 200, resp.text
        assert resp.headers["X-Localm-Context-Compacted"] == "1"
        assert backend.loads == 1
        assert backend.effective_ctx_max > 9000


class TestCompactionAvoidsGrowth:
    def test_a_refused_count_does_not_choose_compaction(self):
        from localm.inference.backends.base import PretokenizerUnsafeInputError

        class _Refusing(_GrowableBackend):
            def count_messages_tokens(self, messages):
                raise PretokenizerUnsafeInputError("unbroken run")

        engine = _EngineWithBackend(_Refusing(capacity=16384))

        assert hs.compaction_avoids_growth(engine, _long_chat(19), 16000, 16384) is False

    def test_a_backend_that_cannot_reserve_does_not_count(self):
        backend = _MockBackend(capacity=16384)
        counted = []
        backend.count_messages_tokens = lambda messages: counted.append(messages) or 0

        assert hs.compaction_avoids_growth(
            _EngineWithBackend(backend), _long_chat(19), 16000, 16384) is False
        assert counted == []


class TestRoomAfterCompaction:
    @staticmethod
    def _count(messages):
        return sum(len(str(m.get("content", ""))) for m in messages)

    def _chat_with_tail(self, tail_tokens):
        return [{"role": "user", "content": "older"},
                {"role": "assistant", "content": "older"},
                {"role": "user", "content": "x" * tail_tokens},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": ""},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": ""}]

    def test_the_kept_tail_the_summary_and_the_reply_must_fit(self):
        capacity = 16384
        bound = (compact.reply_reserve(capacity) + compact.template_margin(capacity)
                 + max(compact.summary_reply_tokens(capacity),
                       compact.DIGEST_MAX_CHARS // compact.CHARS_PER_TOKEN))
        room = capacity - bound
        assert compact.room_after_compaction(self._chat_with_tail(room), capacity, self._count)
        assert not compact.room_after_compaction(
            self._chat_with_tail(room + 1), capacity, self._count)

    def test_it_measures_what_compaction_keeps(self):
        messages = self._chat_with_tail(100)
        kept = []

        def _count(ms):
            kept.append(ms)
            return self._count(ms)

        compact.room_after_compaction(messages, 16384, _count)
        assert kept == [messages[2:]]


    def test_a_switch_that_takes_the_model_during_the_reload_asks_for_a_retry(self, monkeypatch):
        backend = _GrowableBackend(capacity=100)
        engine = _EngineWithBackend(backend)
        client = TestClient(create_app(engine))

        async def _superseded(name, *args, **kwargs):
            hs._engines.pop(name, None)
            return {"status": "superseded", "model": name}

        monkeypatch.setattr(hs, "switch_engine", _superseded)

        resp = _post_chat(client, "x" * 150)

        assert resp.status_code == 503, resp.text
        assert "retry the request" in resp.json()["detail"]
        assert engine.active_requests == 0, "the request gave up its pin"


class TestRequestedWindowSizesTheLoad:
    def test_the_next_load_reserves_the_requested_window_once(self):
        engine = _EngineWithBackend(_GrowableBackend(capacity=100))
        hs.request_context_window("m", 32768)
        hs.request_context_window("m", 4096)

        hs._apply_requested_context("m", engine, None)

        assert engine.ctx_reserve == 32768
        engine._backend.ctx_reserve = 0
        hs._apply_requested_context("m", engine, None)
        assert engine.ctx_reserve == 0, "the request is used once"

    def test_an_engine_that_cannot_reserve_ignores_it(self):
        engine = _EngineWithBackend(_MockBackend(capacity=100))
        hs.request_context_window("m", 32768)

        hs._apply_requested_context("m", engine, None)

        assert not hasattr(engine._backend, "ctx_reserve")
        assert "m" not in hs._requested_context

    def test_switch_engine_applies_it_before_the_load(self):
        engine = _EngineWithBackend(_GrowableBackend(capacity=100))
        engine._backend._loaded = False
        seen = []
        real_load = engine._backend.load

        def _load():
            seen.append(engine._backend.ctx_reserve)
            real_load()

        engine._backend.load = _load
        hs.request_context_window("m", 8192)

        from unittest.mock import patch
        with patch("localm.config.load_registry", return_value={}), \
                patch("localm.model_manager.get_model_info", return_value=None):
            asyncio.run(hs.switch_engine("m", lambda name: engine))

        assert seen == [8192]
        assert engine.context_capacity() == 8192


class _LiveCeilingBackend(_GrowableBackend):
    """A backend that recomputes its context ceiling from the memory available
    when asked (``refresh_ctx_ceiling``), the way GgufBackend does: its loaded
    window grows in place up to *ceiling* without a reload."""

    def __init__(self, capacity, ceiling):
        super().__init__(capacity)
        self.ceiling = ceiling
        self.refreshes = 0

    def refresh_ctx_ceiling(self):
        self.refreshes += 1
        self.effective_ctx_max = self.ceiling
        return self.ceiling


def _fit(engine, prompt_tokens, declared=None, messages=()):
    hs._engines["test-cap-model"] = engine
    said = []

    async def _go():
        return await hs.fit_context_window(engine, prompt_tokens, declared, list(messages),
                                           on_status=said.append)
    answering, capacity = asyncio.run(_go())
    return answering, capacity, said


class TestGrowsInPlace:
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("size", [150, 1000, 6000])
    def test_every_prompt_up_to_the_live_ceiling_never_reaches_a_reload(self, size, stream):
        backend = _LiveCeilingBackend(capacity=100, ceiling=8192)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = _post_chat(client, "x" * size, stream=stream)

        assert resp.status_code == 200, resp.text
        if stream:
            codes, errored = _stream_statuses(resp)
            assert not errored and "growing_context" not in codes
        assert backend.loads == 0 and backend.ctx_reserve == 0
        assert backend.refreshes == 1
        assert backend.effective_ctx_max == 8192

    def test_a_prompt_inside_the_window_does_not_ask_the_worker(self):
        backend = _LiveCeilingBackend(capacity=4096, ceiling=8192)
        engine = _EngineWithBackend(backend)
        answering, capacity, _said = _fit(engine, 100)
        assert answering is engine and capacity == 4096
        assert backend.refreshes == 0

    @pytest.mark.parametrize("stream", [False, True])
    def test_a_ceiling_that_fell_since_it_was_read_is_compacted_to(self, stream):
        backend = _LiveCeilingBackend(capacity=32768, ceiling=16384)
        backend.live_context = {"n_ctx": 4096, "kv_in_vram": True}
        client = TestClient(create_app(_EngineWithBackend(backend)))
        messages = _long_chat(25)
        assert 16384 < backend.count_messages_tokens(messages) < 32768 - 4096

        resp = _post_messages(client, messages, stream=stream)

        assert resp.status_code == 200, resp.text
        assert backend.refreshes == 1 and backend.effective_ctx_max == 16384
        if stream:
            codes, errored = _stream_statuses(resp)
            assert not errored and "compacting" in codes
        else:
            assert resp.headers["X-Localm-Context-Compacted"] == "1"
        assert backend.loads == 0

    def test_past_the_real_ceiling_the_chat_compacts_and_nothing_reloads(self):
        backend = _LiveCeilingBackend(capacity=4096, ceiling=16384)
        client = TestClient(create_app(_EngineWithBackend(backend)))
        messages = _long_chat(19)
        assert 16384 - 2048 < backend.count_messages_tokens(messages) <= 16384

        resp = _post_messages(client, messages)

        assert resp.status_code == 200, resp.text
        assert resp.headers["X-Localm-Context-Compacted"] == "1"
        assert backend.loads == 0

    def test_a_declared_window_past_the_ceiling_is_served_and_asked_of_the_next_load(self):
        backend = _LiveCeilingBackend(capacity=4096, ceiling=8192)
        engine = _EngineWithBackend(backend)
        answering, capacity, said = _fit(engine, 100, declared=65536)
        assert answering is engine and capacity == 8192
        assert backend.loads == 0
        assert hs._requested_context["test-cap-model"] == 65536
        short = [s for s in said if getattr(s, "code", None) == "window_short"]
        assert [s.args for s in short] == [{"have": "8192", "wanted": "65536"}]
        _fit(engine, 100, declared=65536)
        assert len([s for s in said if getattr(s, "code", None) == "window_short"]) == 1

    def test_a_declared_window_through_the_route_reloads_nothing(self):
        backend = _LiveCeilingBackend(capacity=4096, ceiling=8192)
        client = TestClient(create_app(_EngineWithBackend(backend)))
        resp = _post_chat(client, "hi", context_reserve=65536)
        assert resp.status_code == 200, resp.text
        assert backend.loads == 0 and backend.ctx_reserve == 0

    @pytest.mark.parametrize("how", ["completion", "declared"])
    def test_past_the_live_ceiling_nothing_compactable_is_refused_without_a_reload(
            self, caplog, how):
        import logging
        backend = _LiveCeilingBackend(capacity=100, ceiling=100)
        client = TestClient(create_app(_EngineWithBackend(backend)))
        with caplog.at_level(logging.WARNING, logger="localm"):
            if how == "completion":
                resp = client.post("/v1/completions", json={
                    "model": "test-cap-model", "prompt": "x" * 6000, "max_tokens": 8})
            else:
                resp = _post_chat(client, "x" * 6000, context_reserve=65536)
        assert resp.status_code == 413, resp.text
        assert backend.loads == 0 and backend.ctx_reserve == 0
        assert not [r for r in caplog.records if "is a defect" in r.getMessage()]

    def test_the_last_resort_warns_as_a_defect_and_runs_once(self, caplog):
        import logging
        backend = _GrowableBackend(capacity=100)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        with caplog.at_level(logging.WARNING, logger="localm"):
            first = _post_chat(client, "x" * 150)
            second = _post_chat(client, "x" * 6000)

        assert first.status_code == 200, first.text
        assert second.status_code == 413
        assert backend.loads == 1
        defects = [r for r in caplog.records if "is a defect" in r.getMessage()]
        assert len(defects) == 1 and defects[0].levelno == logging.WARNING


class _TrainedBackend(_LiveCeilingBackend):
    def __init__(self, capacity, ceiling, trained, limit):
        super().__init__(capacity, ceiling)
        self._limit = limit
        self.trained = trained

    def _trained_ctx(self):
        return self.trained


class TestOverflowNamesTheRealLimit:
    @pytest.mark.parametrize("capacity, trained, limit, reason", [
        (262144, 262144, (65536, "auto_cap"), "trained"),
        (100000, 262144, (65536, "auto_cap"), "auto_cap"),
        (20000, 40960, (40960, "trained"), "auto_cap"),
        (40960, 40960, (40960, "trained"), "trained"),
        (8192, None, (8192, "n_ctx_max"), "n_ctx_max"),
    ])
    def test_the_reason_follows_the_live_ceiling(self, capacity, trained, limit, reason):
        engine = _EngineWithBackend(_TrainedBackend(capacity, capacity, trained, limit))
        assert hs.context_limit_reason(engine, capacity) == reason

    def test_a_memory_limit_names_memory_not_a_setting(self):
        text = hs.context_overflow_detail(300000, 262144, limit="auto_cap")
        assert "free VRAM and system RAM" in text and "n_ctx_max" not in text

    def test_the_route_names_the_trained_window(self):
        backend = _TrainedBackend(100, 4096, 4096, (4096, "trained"))
        client = TestClient(create_app(_EngineWithBackend(backend)))
        resp = _post_chat(client, "x" * 6000)
        assert resp.status_code == 413
        assert "trained for" in resp.json()["detail"]
        assert backend.loads == 0


class _TakenDuringTheWaitBackend(_LiveCeilingBackend):
    """A live-ceiling backend that refuses a reply room *refusals* times, before
    any of it is made, as a model does when memory was taken while the request
    waited: each refusal moves the ceiling the next refresh reads to *taken*."""

    def __init__(self, capacity, ceiling, taken, refusals=1, after_tokens=0):
        super().__init__(capacity, ceiling)
        self.taken = taken
        self.refusals = refusals
        self.after_tokens = after_tokens
        self.replies = 0

    def chat_stream(self, messages, **kwargs):
        if "Summarise the following" in str(messages[0].get("content", "")):
            yield from super().chat_stream(messages, **kwargs)
            return
        self.replies += 1
        if self.refusals > 0:
            self.refusals -= 1
            self.ceiling = self.taken
            for _ in range(self.after_tokens):
                yield "x"
            raise ContextCapacityExceededError("no room for the reply in the memory left")
        yield from super().chat_stream(messages, **kwargs)


def _stream_error_status(resp):
    for line in resp.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            err = json.loads(line[6:]).get("localm_error")
            if err:
                return err.get("status")
    return None


class TestRefusedBeforeTheReplyIsTriedOnceMore:
    @pytest.mark.parametrize("stream", [False, True])
    def test_memory_taken_during_the_wait_compacts_and_answers(self, stream):
        backend = _TakenDuringTheWaitBackend(capacity=4096, ceiling=32768, taken=16384)
        client = TestClient(create_app(_EngineWithBackend(backend)))
        messages = _long_chat(25)
        assert 16384 < backend.count_messages_tokens(messages) < 32768 - 4096

        resp = _post_messages(client, messages, stream=stream)

        assert resp.status_code == 200, resp.text
        assert backend.refreshes == 2 and backend.effective_ctx_max == 16384
        assert backend.replies == 2 and backend.loads == 0
        if stream:
            codes, errored = _stream_statuses(resp)
            assert not errored and "compacting" in codes
            assert '"content":"Hello "' in resp.text and '"content":"world!"' in resp.text
        else:
            assert resp.json()["choices"][0]["message"]["content"] == "Hello world!"

    @pytest.mark.parametrize("stream", [False, True])
    def test_a_second_refusal_is_the_413(self, stream):
        backend = _TakenDuringTheWaitBackend(capacity=4096, ceiling=8192, taken=8192,
                                             refusals=5)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = _post_chat(client, "x" * 300, stream=stream)

        assert backend.replies == 2 and backend.refreshes == 1
        if stream:
            assert _stream_error_status(resp) == 413
        else:
            assert resp.status_code == 413, resp.text

    def test_a_refusal_after_part_of_the_reply_was_sent_is_not_tried_again(self):
        backend = _TakenDuringTheWaitBackend(capacity=4096, ceiling=8192, taken=8192,
                                             after_tokens=2)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = _post_chat(client, "x" * 300, stream=True)

        assert backend.replies == 1
        assert '"finish_reason":"error"' in resp.text.replace(" ", "")
        assert "no room for the reply" in resp.text

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("taken, answered", [(8192, True), (200, False)])
    def test_completions_are_tried_once_more_when_the_prompt_still_fits(
            self, stream, taken, answered):
        backend = _TakenDuringTheWaitBackend(capacity=8192, ceiling=8192, taken=taken)
        client = TestClient(create_app(_EngineWithBackend(backend)))

        resp = client.post("/v1/completions", json={
            "model": "test-cap-model", "prompt": "x" * 300, "max_tokens": 8,
            "stream": stream})

        assert backend.replies == (2 if answered else 1)
        assert backend.refreshes == 1
        if stream:
            assert ("Hello" in resp.text) is answered
            assert ("no room for the reply" in resp.text) is not answered
        else:
            assert resp.status_code == (200 if answered else 413), resp.text


class _GrowingInPlaceBackend(_LiveCeilingBackend):
    """A live-ceiling backend whose live context grows to each prompt in place
    and reports what the worker reports after a growth that pushed nothing out
    of VRAM (``evicted`` 0)."""

    def __init__(self, capacity, ceiling):
        super().__init__(capacity, ceiling)
        self.live_context = {"n_ctx": capacity, "kv_in_vram": True, "evicted": 0}

    def chat_stream(self, messages, **kwargs):
        need = self.count_messages_tokens(messages) + 512
        self.live_context = {**self.live_context,
                             "n_ctx": max(self.live_context["n_ctx"], need)}
        yield from super().chat_stream(messages, **kwargs)


@pytest.mark.parametrize("stream", [False, True])
def test_a_conversation_growing_in_place_turn_after_turn_never_reaches_the_eviction_reload(
        stream, monkeypatch, caplog):
    import logging
    backend = _GrowingInPlaceBackend(capacity=1024, ceiling=65536)
    client = TestClient(create_app(_EngineWithBackend(backend)))
    reached = []
    monkeypatch.setattr(hs, "_count_eviction_reload", lambda *a, **k: reached.append(a))

    with caplog.at_level(logging.WARNING, logger="localm"):
        for size in (800, 3000, 9000, 20000, 40000):
            resp = _post_chat(client, "x" * size, stream=stream)
            assert resp.status_code == 200, resp.text
            if stream:
                assert not _stream_statuses(resp)[1]

    assert backend.live_context["n_ctx"] > 40000
    assert reached == [] and backend.loads == 0 and backend.ctx_reserve == 0
    assert not [r for r in caplog.records if "is a defect" in r.getMessage()]
