# SPDX-License-Identifier: AGPL-3.0-or-later
"""A reply whose larger context is refused is asked for again within the context
memory holds: through ``LlamaCpp.create_chat_completion`` on the slot scheduler,
the single path and the picture path, and what each caller says of a cut answer."""
from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from localm.inference.backends.base import ContextCapacityExceededError
from localm.inference.backends.llamacpp import llama as L
from localm.inference.backends.llamacpp import _sizing
from localm.inference.backends.llamacpp._slots import SlotScheduler
from localm.inference.protocol import CUT_SHORT_NOTE, status_code_of, window_short_status
from tests._bare_llama import make_bare_llama
from tests.test_context_rightsize import API, _capacity_api, _llm
from tests.test_slot_scheduler import _reference, _Sampler, _SimContext

ASK = [{"role": "user", "content": "hi"}]


def _ask(llm, tokens, limit, *, raw=False, said=None, take=None, **kw):
    """The token ids create_chat_completion streams for a prompt of *tokens*."""
    llm._tokenizer.encode.return_value = list(tokens)
    llm._tokenizer.token_to_piece_bytes = lambda t: f"{t} ".encode()
    with patch.object(L, "_apply_model_template", lambda *a, **k: ("p", None)), \
            patch.object(L, "_untrusted_prompt_ranges", lambda *a, **k: ()):
        stream = llm.create_chat_completion(
            ASK, max_tokens=limit, temperature=0.0, stream=True,
            on_status=(said.append if said is not None else None),
            raw_prompt="p" if raw else None, **kw)
        text = ""
        for i, chunk in enumerate(stream):
            text += chunk["choices"][0]["delta"].get("content", "")
            if take is not None and i + 1 >= take:
                stream.close()
                break
    return [int(t) for t in text.split()]


def _short(said):
    return [s.args for s in said if status_code_of(s) == "window_short"]


# ------------------------------------------------------------------ slot scheduler


class _Linked(_SimContext):
    """The simulated context behind a bare LlamaCpp: its sizes, its checks and
    its refusals are the ones ``LlamaCpp`` reads and makes."""

    def link(self, llm, ram):
        self.llm, self.ram = llm, ram
        self.ram_fits = lambda target, kqv: target <= self.ram["holds"]
        llm._ram_check = lambda n, kqv, carried, cur, cur_kqv: (
            "fits" if n <= self.ram["holds"] else "no")

    def recreate(self, target, offload_kqv):
        if not self.ram_fits(target, offload_kqv):
            self.cells = {}
            raise self.llm._ram_refusal(target, offload_kqv)
        super().recreate(target, offload_kqv)
        self.llm._ctx_capacity = self.cap

    def ram_refusal(self, target, offload_kqv):
        return self.llm._ram_refusal(target, offload_kqv)

    def step_reserve(self, need, step, others):
        return self.llm._step_reserve(need, step, others)

    def rightsize(self, need, others):
        self.rightsize_calls.append((need, others))
        return self.llm._rightsize_plan(need, others)


@pytest.fixture
def slots():
    made = []

    def make(live, ceiling, holds, *, vram=None, n_slots=1, eog_at=None, base=1024):
        ctx = _Linked(capacity=live, n_ctx_max=ceiling, base=base, grow=1024, vram_fits=vram)
        llm = make_bare_llama(_model_ptr=1, _ctx_ptr=1, _ctx_capacity=live, _n_ctx=base,
                              _n_ctx_max=ceiling, _n_ctx_grow=1024)
        llm._vram_check = lambda n, cur, hint=True: vram
        llm._note_residency = lambda: None
        ram = {"holds": holds}
        ctx.link(llm, ram)
        llm._slots = SlotScheduler(ctx, n_slots)
        made.append(llm._slots)
        patcher = patch.object(L, "_build_sampler", lambda **kw: _Sampler(eog_at=eog_at))
        patcher.start()
        made.append(SimpleNamespace(close=patcher.stop))
        return llm, ctx, ram
    yield make
    for thing in reversed(made):
        with contextlib.suppress(Exception):
            thing.close()


PROMPT = [3, 1, 4, 1, 5]


@pytest.mark.parametrize("vram", [None, True, False])
@pytest.mark.parametrize("limit", [8192, 4096])
def test_a_refused_reply_goes_on_in_the_context_there_is(slots, vram, limit):
    llm, ctx, _ram = slots(5120, 8192, 5120, vram=vram, eog_at=300)
    said = []
    out = _ask(llm, PROMPT * 200, limit, said=said)
    assert out == _reference(PROMPT * 200, limit, eog_at=300)[0]
    assert ctx.cap == 5120 and ctx.recreated == []
    assert _short(said) == []


def test_the_refused_reply_reuses_its_cached_prompt(slots):
    llm, ctx, _ram = slots(5120, 8192, 5120, n_slots=2, eog_at=10, base=5120)
    prompt = PROMPT * 200
    _ask(llm, prompt, 100)
    decoded = []
    ctx.during_decode = lambda entries: decoded.append(len(entries))
    assert len(_ask(llm, [*prompt, *_reference(prompt, 10)[0], 11, 12], 4096)) == 10
    assert 0 < sum(decoded) < 40


def test_a_small_live_context_gives_way_to_half_the_refused_size(slots):
    llm, ctx, _ram = slots(1024, 32768, 31000, eog_at=50)
    out = _ask(llm, PROMPT * 400, 32768)
    assert out == _reference(PROMPT * 400, 0, eog_at=50)[0]
    assert ctx.recreated == [(16384, True)]


def test_a_quarter_is_taken_when_half_is_not_held(slots):
    llm, ctx, _ram = slots(1024, 32768, 9000, eog_at=50)
    assert len(_ask(llm, PROMPT * 400, 32768)) == 50
    assert ctx.recreated == [(8192, True)]


def test_a_second_refusal_falls_back_to_the_live_context(slots):
    llm, ctx, _ram = slots(5120, 32768, 20000, eog_at=50)
    ctx.keep_above = 5120
    said = []
    assert len(_ask(llm, PROMPT * 200, 32768, said=said)) == 50
    assert ctx.cap == 5120 and ctx.recreated == [(16384, True), (16384, False)]
    assert _short(said) == []


def test_too_little_room_is_the_error_and_a_raw_prompt_uses_it(slots):
    llm, ctx, _ram = slots(5120, 8192, 5120)
    prompt = PROMPT * 980
    with pytest.raises(ContextCapacityExceededError, match="does not fit the available"):
        _ask(llm, prompt, 4096)
    said = []
    out = _ask(llm, prompt, 4096, raw=True, said=said)
    assert out == _reference(prompt, 5120 - 4900 - 64)[0]
    assert len(_short(said)) == 1 and _short(said)[0]["have"] == "5120"


def test_a_conversation_the_server_can_shorten_is_refused(slots):
    llm, _ctx, _ram = slots(16384, 20480, 16384)
    with pytest.raises(ContextCapacityExceededError):
        _ask(llm, PROMPT * 2980, 4096)


def test_a_reply_without_a_limit_is_refused_as_before(slots):
    llm, _ctx, _ram = slots(5120, 8192, 5120)
    with pytest.raises(ContextCapacityExceededError):
        _ask(llm, PROMPT * 980, 0)


def test_a_raw_prompt_without_a_limit_goes_on_to_the_end_of_the_context(slots):
    llm, _ctx, _ram = slots(5120, 8192, 5120)
    said = []
    assert len(_ask(llm, PROMPT * 980, 0, raw=True, said=said)) == 5120 - 4900 - 64
    assert len(_short(said)) == 1


@pytest.mark.parametrize("prompt,raw,sizes", [
    (3000, False, [8192]), (9000, True, [12288]), (9000, False, [12288]), (12500, False, [])])
def test_the_sizes_tried_with_the_default_growth_step(prompt, raw, sizes):
    llm = _llm(4096, vram_check=lambda n, c, hint=True: None, cached=[])
    llm._n_ctx_max = 14336
    llm._ram_check = lambda n, *a: "fits"
    assert list(llm._sizes_after_refusal(prompt, 14336, raw)) == sizes


def test_a_second_try_that_gives_the_whole_limit_says_nothing():
    llm = make_bare_llama(_ctx_ptr=1, _ctx_capacity=8192)
    llm._ram_check = lambda *a: "no"
    asked, said = [], []

    def start(max_new_tokens):
        asked.append(max_new_tokens)
        if len(asked) == 1:
            raise ContextCapacityExceededError("beside another reply")
        yield from range(max_new_tokens)
    assert len(list(llm._within_memory(start, 4000, lambda: 1000, False, said.append))) == 4000
    assert asked == [4000, 4000] and said == []


def test_a_refusal_after_the_first_token_is_not_tried_again():
    llm = make_bare_llama(_ctx_ptr=1, _ctx_capacity=8192)
    starts = []

    def start(max_new_tokens):
        starts.append(max_new_tokens)
        yield 7
        raise ContextCapacityExceededError("later")
    gen = llm._within_memory(start, 9000, lambda: 10, False, None)
    assert next(gen) == 7
    with pytest.raises(ContextCapacityExceededError, match="later"):
        next(gen)
    assert starts == [9000]


def test_closing_a_second_try_closes_the_reply_and_says_nothing():
    llm = make_bare_llama(_ctx_ptr=1, _ctx_capacity=8192)
    llm._ram_check = lambda *a: "no"
    closed, said = [], []

    def start(max_new_tokens):
        if max_new_tokens == 9000:
            raise ContextCapacityExceededError("no room")
        try:
            while True:
                yield 7
        finally:
            closed.append(max_new_tokens)
    gen = llm._within_memory(start, 9000, lambda: 10, False, said.append)
    assert next(gen) == 7
    gen.close()
    assert closed == [8192 - 10 - 64] and said == []


def test_the_next_reply_asks_for_the_whole_again(slots):
    llm, ctx, ram = slots(5120, 8192, 5120, eog_at=20)
    _ask(llm, PROMPT * 200, 8192)
    assert ctx.recreated == []
    ram["holds"] = 8192
    _ask(llm, PROMPT * 200, 8192)
    assert ctx.cap == 8192


# ------------------------------------------------------------------ single path


def _single(live, holds, **kw):
    llm = _llm(live, cached=[], **kw)
    llm._ram_check = lambda n, *a: "fits" if n <= holds else "no"
    api, _cp, created = _capacity_api(llm)
    return llm, api, created


@contextlib.contextmanager
def _native(api):
    with patch(API, api), patch.object(L, "_build_sampler", return_value=999):
        yield


@pytest.mark.parametrize("vram", [None, True])
def test_the_single_path_goes_on_in_the_live_context_and_says_when_it_ends_there(vram):
    llm, api, created = _single(8192, 8192, vram_check=lambda n, c, hint=True: vram)
    llm._ctx_ceiling_by_memory = False
    prompt, said = list(range(1, 1001)), []
    with _native(api):
        out = _ask(llm, prompt, 65536, said=said)
    assert len(out) == 8192 - 1000 - 64
    assert created == [] and _short(said) == [{"have": "8192", "wanted": "65536"}]
    assert llm.last_finish_reason == "length"


def test_the_single_path_keeps_the_cached_prompt():
    llm, api, _created = _single(8192, 8192, vram_check=lambda n, c, hint=True: None)
    prompt = list(range(1, 1001))
    llm._cached_tokens = list(prompt)
    with _native(api):
        _ask(llm, [*prompt, 5, 6], 65536, take=3)
    assert llm.prompt_reused == 1000


def test_the_search_asks_the_card_for_every_size_after_a_failed_creation():
    asked, ram = [], []

    def vram(n, cur, hint=True):
        asked.append((n, hint))
        return n <= 8192

    def in_ram(n, kqv, *a):
        ram.append((n, kqv))
        return "fits" if kqv else "no"
    llm = _llm(4096, vram_check=vram, cached=[])
    llm._ram_check = in_ram
    assert next(llm._sizes_after_refusal(2000, 65536, False)) == 8192
    assert asked == [(32768, False), (16384, False), (8192, False)]
    assert ram == [(32768, False), (16384, False), (8192, True)]


def test_a_memory_check_that_raises_leaves_the_live_context():
    llm = _llm(4096, vram_check=MagicMock(side_effect=OSError("driver")), cached=[])
    assert list(llm._sizes_after_refusal(1500, 65536, False)) == [4096]


@pytest.mark.parametrize("drafts,recurrent,loaded", [
    (True, True, False), (True, None, False), (True, False, True), (False, True, True)])
def test_a_saved_state_that_drafting_would_rewind_is_not_loaded_back(drafts, recurrent, loaded):
    llm = _llm(4096, cached=[])
    api, _cp, _created = _capacity_api(llm)
    llm._apply_adapters = lambda ctx: None
    llm._spec_rollback_wanted = lambda: drafts
    llm._spec_rollback_snapshots = lambda cp: 2
    llm._model_has_recurrent_layers = lambda: recurrent
    llm._restore_cache = MagicMock()
    with patch(API, api):
        assert llm._reopen_context(4096, True, ([1], b"s", []), False) is True
    assert llm._restore_cache.called is loaded


@pytest.mark.parametrize("cpu_only,no_gpu,where", [
    (True, False, "in system RAM"), (False, True, "in system RAM"), (False, False, "in VRAM")])
def test_the_refusal_names_where_the_cache_would_be(cpu_only, no_gpu, where):
    llm = make_bare_llama(_ctx_ptr=1, _ctx_capacity=108544, _cpu_only=cpu_only,
                          runtime_has_no_gpu=no_gpu)
    assert str(llm._ram_refusal(158720, True)) == (
        f"A 158,720-token context with the KV cache {where} does not fit the available "
        "system RAM; the 108,544-token context is kept.")


@pytest.mark.parametrize("no_gpu", [True, False])
def test_the_worker_tells_the_model_whether_the_runtime_has_a_gpu_backend(no_gpu):
    from localm.inference.backends import llamacpp
    from localm.inference.backends.llamacpp._worker import GgufWorker

    class _Model:
        supports_images = False

        def __init__(self, **kwargs):
            pass
    worker = GgufWorker(model_path="m.gguf", mmproj_path=None, n_ctx=512, n_gpu_layers=99,
                        n_ctx_max=None, n_ctx_grow=4096, runtime_has_no_gpu=no_gpu)
    with patch("localm.inference.backends.llamacpp._loader.load_lib"), \
            patch.object(llamacpp, "LlamaCpp", _Model):
        worker.load()
    assert worker._llm.runtime_has_no_gpu is no_gpu


# ------------------------------------------------------------------ pictures


def test_a_refused_picture_reply_is_cut_by_the_pictures_own_token_count():
    llm = make_bare_llama(_ctx_ptr=1, _ctx_capacity=8192, _n_ctx_max=65536, _model_ptr=1)
    llm._ram_check = lambda *a: "no"
    llm._mtmd = MagicMock()
    asked = []

    def picture(messages, max_new_tokens, *, size_box=None, **kw):
        asked.append(max_new_tokens)
        size_box.append(3000)
        if 3000 + max_new_tokens + 64 > 8192:
            raise ContextCapacityExceededError("no room")
        yield from [4, 2]
    llm._generate_image = picture
    from localm.inference.backends import base
    with patch.object(base, "messages_contain_image", lambda m: True):
        assert _ask(llm, [1], 30000) == [4, 2]
    assert asked == [30000, 8192 - 3000 - 64]


def test_the_picture_path_reports_its_token_count_before_it_asks_for_room(monkeypatch):
    llm = make_bare_llama(_ctx_ptr=1, _ctx_capacity=8192, _n_ctx_max=65536, _model_ptr=1)
    llm._mtmd = MagicMock(encode_count=0)
    llm._mtmd.tokenize.return_value = MagicMock(n_tokens=3000)

    def no_room(vprompt, needed, on_status=None):
        raise ContextCapacityExceededError("no room")
    monkeypatch.setattr(llm, "_prefill_vision", no_room)
    monkeypatch.setattr(L, "_apply_model_template", lambda *a, **k: ("p", None))
    monkeypatch.setattr(L.pretokenizer_guard, "check_text", lambda *a: None)
    box = []
    with patch.object(L, "api"), pytest.raises(ContextCapacityExceededError):
        list(llm._generate_image(ASK, 5000, 0.0, 40, 0.9, 1.0, size_box=box))
    assert box == [3000]


# ------------------------------------------------------------------ the trigger


def test_memory_taken_between_the_ceiling_and_the_check_no_longer_ends_the_reply(slots):
    per_token, mib = 32768, 1024 ** 2
    sizer = _sizing.VramSizingMixin.__new__(_sizing.VramSizingMixin)
    sizer.ctx_auto, sizer.ctx_vram_window, sizer.runtime_has_no_gpu = True, 0, False
    for name, value in (("_kv_bytes_per_token", per_token), ("_spec_kv_per_token", 0),
                        ("_spec_kv_ram_per_token", 0), ("_weights_to_bring_in", 0),
                        ("_ctx_gpu_layers", 0), ("_trained_ctx", 262144)):
        setattr(sizer, name, lambda value=value: value)
    live = 6144
    free = (12288 - live) * per_token + _sizing.CTX_RAM_MARGIN_BYTES + 10 * mib
    llm, ctx, _ram = slots(live, 12288, 0, eog_at=30)
    with patch.object(_sizing, "ram_reading", lambda: (32 << 30, free)):
        assert sizer.live_ctx_ceiling(live, True) == 12288
    with patch.object(_sizing, "ram_reading", lambda: (32 << 30, free - 40 * mib)):
        llm._ram_check = sizer.ram_holds_context
        ctx.ram_fits = lambda n, kqv: sizer.ram_holds_context(n, kqv, 0, ctx.cap, True) == "fits"
        assert len(_ask(llm, PROMPT * 200, 12288)) == 30
    assert ctx.cap == live


# ------------------------------------------------------------------ the callers


def _cut_stream(messages, on_status=None, **kw):
    on_status("Processing prompt...")
    yield "half an "
    yield "answer"
    on_status(window_short_status(8192, 65536))


def _early_notice(messages, on_status=None, **kw):
    on_status(window_short_status(8192, 65536))
    yield "whole answer"


def test_a_web_job_marks_a_cut_answer_only():
    from localm.plugins.builtin.jobs import webtool
    engine = SimpleNamespace(chat_stream=_cut_stream)
    with patch("localm.inference.saved_samplers.reply_options", lambda e: ({}, None)), \
            patch.object(webtool, "web_enabled", lambda: False):
        assert webtool.run_chat_with_web(engine, "hi") == f"half an answer\n\n{CUT_SHORT_NOTE}"
        assert webtool._complete(engine, ASK, stop_requested=lambda: False).endswith(CUT_SHORT_NOTE)
        engine.chat_stream = _early_notice
        assert webtool.run_chat_with_web(engine, "hi") == "whole answer"


def test_a_web_job_answers_when_a_search_call_was_cut():
    from localm.plugins.builtin.jobs import webtool
    asked = []

    def stream(messages, on_status=None, **kw):
        asked.append(messages[-1]["content"])
        if len(asked) > 1:
            yield "the answer"
            return
        yield 'I look it up. <tool_call>{"name": "web_se'
        on_status(window_short_status(8192, 65536))
    with patch("localm.inference.saved_samplers.reply_options", lambda e: ({}, None)), \
            patch.object(webtool, "_tool_call_grammar", lambda e: None), \
            patch.object(webtool, "web_enabled", lambda: True):
        engine = SimpleNamespace(chat_stream=stream, context_capacity=lambda: 8192)
        assert webtool.run_chat_with_web(engine, "hi") == "the answer"
    assert len(asked) == 2 and "already gathered" in asked[1]


@pytest.mark.parametrize("stream,notes", [(_cut_stream, [CUT_SHORT_NOTE]), (_early_notice, [])])
def test_mcp_chat_adds_a_line_to_a_cut_answer(stream, notes):
    from localm.plugins.mcpserver.tools import chat
    seen = []
    engine = SimpleNamespace(chat_stream=stream)
    decision = SimpleNamespace(routed=False, current="m", candidates=(), pinned=False)
    engines = SimpleNamespace(route=lambda *a: decision,
                              serving=lambda e: contextlib.nullcontext())
    with patch.object(chat, "answer_with", lambda en, d, run: (run(engine, "m"), d)), \
            patch.object(chat, "routing_note", lambda d: ""), \
            patch.object(chat._srv, "report_progress", seen.append):
        result = chat.build(engines)["chat"]["handler"]({"prompt": "hi"})
    assert [c["text"] for c in result["content"][1:]] == notes
    assert "window_short" in [status_code_of(s) for s in seen]


def test_localm_run_prints_the_notice_after_the_first_word(capsys):
    from localm.cli.chat import _StatusLines
    lines = _StatusLines()
    lines.status("Processing prompt...")
    lines.first_token()
    lines.status("Processing prompt... (5 of 9 tokens)")
    lines.status(window_short_status(8192, 65536))
    err = capsys.readouterr().err
    assert "it holds 8192 tokens" in " ".join(err.split()) and "5 of 9" not in err


def test_localm_run_ends_a_refused_prompt_with_its_message(capsys):
    from localm.cli import chat

    def refused(messages, **kw):
        raise ContextCapacityExceededError("no room for [this] prompt")
        yield
    with pytest.raises(SystemExit) as end:
        chat._stream_once(SimpleNamespace(chat_stream=refused), ASK)
    assert end.value.code == 1
    assert "no room for [this] prompt" in capsys.readouterr().out


def test_the_notice_keeps_its_code_through_a_server():
    from localm.inference.protocol import ChatChunk
    line = ChatChunk.status_chunk(window_short_status(8192, 65536), "m", "id", 1).model_dump_json()
    done = ChatChunk.token("half", "m", "id", 1).model_dump_json()
    from localm.inference.http_engine import HttpEngine
    resp = MagicMock(status_code=200)
    resp.iter_lines = lambda decode_unicode=False: iter(
        [f"data: {done}", f"data: {line}", "data: [DONE]"])
    said = []
    with patch("requests.post", return_value=resp):
        assert list(HttpEngine("http://x/v1").chat_stream(ASK, on_status=said.append)) == ["half"]
    assert [(status_code_of(s), getattr(s, "args", None)) for s in said] == [
        ("window_short", {"have": "8192", "wanted": "65536"})]
