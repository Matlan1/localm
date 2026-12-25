# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every context recreate asks whether system RAM holds the new context before
the live context is freed: a refusal keeps the live context and its cache, a
copy of the cache that does not fit is skipped, and a reply that cannot grow
ends with finish_reason "length"."""

from unittest.mock import patch

import pytest

from localm.inference.backends.base import ContextCapacityExceededError
from localm.inference.backends.llamacpp import _sizing
from localm.inference.backends.llamacpp._sizing import CTX_RAM_MARGIN_BYTES
from tests.test_context_rightsize import API, _api, _capacity_api, _generate, _llm

MIB = 1024 ** 2
GIB = 1024 ** 3
LAYERS = 30
PER_TOKEN = LAYERS * 4096


@pytest.fixture
def make(monkeypatch, tmp_path):
    monkeypatch.setattr(_sizing, "embedder_ctx_reservation_bytes", lambda: 0)

    def _make(gpu_layers, *, ram):
        from localm.inference.backends.gguf import GgufBackend
        monkeypatch.setattr("localm.sysstats.system_ram", lambda: (64 * GIB, ram))
        b = GgufBackend.__new__(GgufBackend)
        b.model_path = str(tmp_path / "absent.gguf")
        b.n_ctx = 4096
        b.n_gpu_layers = gpu_layers
        b.effective_gpu_layers = gpu_layers
        b._gguf_kv_bpt = PER_TOKEN
        b._header_layer_count = LAYERS
        return b
    return _make


def _room_for(tokens):
    return CTX_RAM_MARGIN_BYTES + tokens * PER_TOKEN


class TestRamHoldsContext:
    def test_kv_in_vram_on_a_full_offload_charges_no_ram(self, make):
        b = make(99, ram=CTX_RAM_MARGIN_BYTES)
        assert b.ram_holds_context(200_000, True, 0, 8192, True) == "fits"

    def test_live2_the_growth_to_34816_fits_and_only_the_copy_does_not(self, make,
                                                                      monkeypatch):
        b = make(99, ram=int(4.58 * GIB))
        monkeypatch.setattr(type(b), "_kv_bytes_per_token", lambda self: 98304)
        live_kv = 28672 * 98304
        assert 34816 * 98304 <= int(4.58 * GIB) - CTX_RAM_MARGIN_BYTES
        assert b.ram_holds_context(34816, False, 0, 28672, True) == "fits"
        assert b.ram_holds_context(34816, False, 28672, 28672, True) == "fits_without_carry"
        assert live_kv + 34816 * 98304 > int(4.58 * GIB) - CTX_RAM_MARGIN_BYTES

    def test_a_grow_with_the_kv_in_ram_charges_the_whole_kv(self, make):
        b = make(99, ram=_room_for(40_000))
        assert b.ram_holds_context(40_000, False, 0, 0, True) == "fits"
        assert b.ram_holds_context(41_000, False, 0, 0, True) == "no"

    def test_the_live_kv_in_ram_is_freed_by_the_replacement(self, make):
        b = make(99, ram=_room_for(10_000))
        assert b.ram_holds_context(40_000, False, 0, 32_000, False) == "fits"
        assert b.ram_holds_context(40_000, False, 0, 32_000, True) == "no"

    def test_cpu_only_grow_is_gated(self, make):
        b = make(0, ram=_room_for(10_000))
        assert b.ram_holds_context(12_000, True, 0, 0, True) == "no"
        assert b.ram_holds_context(9_000, True, 0, 0, True) == "fits"

    def test_partial_offload_charges_the_cpu_layers_kv(self, make):
        b = make(16, ram=_room_for(10_000))
        vram, _ram = b._kv_shares(16)
        assert 0 < vram < 1
        assert b.ram_holds_context(19_000, True, 0, 0, True) == "fits"
        assert b.ram_holds_context(19_000, False, 0, 0, True) == "no"

    def test_the_draft_kv_is_charged(self, make):
        b = make(99, ram=_room_for(10_000))
        assert b.ram_holds_context(10_000, False, 0, 0, True) == "fits"
        b._spec_kv_per_token = lambda: PER_TOKEN
        assert b.ram_holds_context(10_000, False, 0, 0, True) == "no"

    def test_only_the_copy_does_not_fit(self, make):
        b = make(99, ram=_room_for(10_000))
        assert b.ram_holds_context(8_000, False, 2_000, 0, True) == "fits"
        assert b.ram_holds_context(8_000, False, 4_000, 0, True) == "fits_without_carry"

    @pytest.mark.parametrize("args", [(200_000, True, 0, 8192, True),
                                      (4096, False, 0, 8192, False),
                                      (8192, False, 0, 8192, False)])
    def test_a_recreate_that_charges_nothing_fits_with_ram_under_the_headroom(
            self, make, args):
        b = make(99, ram=CTX_RAM_MARGIN_BYTES // 2)
        assert b.ram_holds_context(*args) == "fits"

    def test_with_ram_under_the_headroom_a_copy_is_skipped_not_refused(self, make):
        b = make(99, ram=CTX_RAM_MARGIN_BYTES // 2)
        assert b.ram_holds_context(16384, True, 4000, 8192, True) == "fits_without_carry"

    def test_a_runtime_with_no_gpu_backend_charges_the_whole_kv(self, make):
        b = make(99, ram=_room_for(4096))
        b.runtime_has_no_gpu = True
        assert b.ram_holds_context(16384, True, 0, 8192, True) == "no"
        assert b.ram_holds_context(12288, True, 0, 8192, True) == "fits"

    def test_unreadable_ram_is_not_a_refusal(self, make):
        b = make(99, ram=None)
        assert b.ram_holds_context(10 ** 7, False, 10 ** 6, 0, True) == "fits"


def _gate(answers, calls):
    def check(target, offload_kqv, carried, current, current_kqv):
        calls.append((target, offload_kqv, carried, current, current_kqv))
        return answers(target, offload_kqv)
    return check


class TestPrefillFreshContext:
    def test_a_grow_ram_cannot_hold_is_refused_and_the_live_context_kept(self):
        calls = []
        llm = _llm(4096, vram_check=lambda t, c: False)
        llm._ram_check = _gate(lambda t, k: "no", calls)
        cached = list(llm._cached_tokens)
        api, _cp = _api()
        with patch(API, api):
            with pytest.raises(ContextCapacityExceededError) as caught:
                llm._prefill_fresh_context(list(range(100)), needed=5000)
        assert api.llama_free.call_count == 0
        assert api.llama_init_from_model.call_count == 0
        assert (llm._ctx_ptr, llm._ctx_capacity, llm._cached_tokens) == (222, 4096, cached)
        assert calls == [(8192, False, len(cached), 4096, True)]
        assert "system RAM" in str(caught.value)

    def test_a_grow_that_fits_is_created(self):
        calls = []
        llm = _llm(4096, vram_check=lambda t, c: False)
        llm._ram_check = _gate(lambda t, k: "fits", calls)
        api, cp = _api()
        with patch(API, api):
            llm._prefill_fresh_context(list(range(100)), needed=5000)
        assert (llm._ctx_capacity, cp.offload_kqv) == (8192, False)
        assert len(calls) == 1

    def test_only_the_copy_does_not_fit_so_it_reprefills(self):
        llm = _llm(4096, vram_check=lambda t, c: True, cached=list(range(100)))
        llm._ram_check = _gate(lambda t, k: "fits_without_carry", [])
        api, _cp = _api()
        with patch(API, api), patch.object(type(llm), "_snapshot_cache") as snap:
            llm._prefill_fresh_context(list(range(200)), needed=5000)
        snap.assert_not_called()
        assert llm._ctx_capacity == 8192

    def test_a_fallback_ram_cannot_hold_is_not_attempted(self):
        llm = _llm(4096, vram_check=lambda t, c: True, cached=[])
        llm._ram_check = _gate(lambda t, k: "fits" if k else "no", [])
        api, _cp, created = _fails_above(llm, 4096)
        with patch(API, api):
            with pytest.raises(ContextCapacityExceededError) as caught:
                llm._prefill_fresh_context(list(range(100)), needed=5000, ram_fallback=True)
        assert created == [(8192, True), (4096, True)]
        assert "with the KV cache in VRAM" in str(caught.value)

    def test_without_a_gate_nothing_changes(self):
        llm = _llm(4096, vram_check=lambda t, c: True)
        api, _cp = _api()
        with patch(API, api):
            llm._prefill_fresh_context(list(range(100)), needed=5000)
        assert llm._ctx_capacity == 8192


class TestMidReply:
    def test_a_refusal_mid_reply_ends_with_length_and_keeps_the_context(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: t <= 4096, cached=[])
        llm._ram_check = _gate(lambda t, k: "no", [])
        api, _cp, created = _capacity_api(llm)
        out = _generate(llm, api, prompt=list(range(1, 301)), max_new_tokens=8192)
        assert llm.last_finish_reason == "length"
        assert 0 < len(out) < 8192
        assert created == []
        assert llm._ctx_ptr == 222 and llm._ctx_capacity == 4096


class TestMidReplyStatus:
    def test_a_reply_that_cannot_grow_says_the_window_is_short(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: t <= 4096, cached=[])
        llm._ram_check = _gate(lambda t, k: "no", [])
        api, _cp, _created = _capacity_api(llm)
        said = []
        with patch(API, api), \
                patch("localm.inference.backends.llamacpp.llama._build_sampler", return_value=999):
            list(llm._generate(prompt_tokens=list(range(1, 301)), max_new_tokens=8192,
                               temperature=0.0, top_k=1, top_p=1.0, repeat_penalty=1.0,
                               on_status=said.append))
        short = [s for s in said if getattr(s, "code", None) == "window_short"]
        assert len(short) == 1
        assert short[0].args["have"] == "4096"


class TestBudgetCutByTheCeiling:
    @pytest.mark.parametrize("by_memory", [True, False])
    def test_a_reply_ending_at_a_budget_the_ceiling_lowered_says_so_only_for_memory(
            self, by_memory):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: True, cached=[])
        llm._n_ctx_max = 4096
        llm._ctx_ceiling_by_memory = by_memory
        api, _cp, _created = _capacity_api(llm)
        said = []
        with patch(API, api), \
                patch("localm.inference.backends.llamacpp.llama._build_sampler", return_value=999):
            out = list(llm._generate(prompt_tokens=list(range(1, 301)), max_new_tokens=8192,
                                     temperature=0.0, top_k=1, top_p=1.0, repeat_penalty=1.0,
                                     on_status=said.append))
        assert llm.last_finish_reason == "length"
        assert len(out) == 4096 - 300 - 64
        short = [s.args for s in said if getattr(s, "code", None) == "window_short"]
        assert short == ([{"have": "4096", "wanted": str(300 + 8192 + 64)}] if by_memory else [])

    def test_a_budget_the_ceiling_did_not_lower_says_nothing(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: True, cached=[])
        llm._n_ctx_max = 4096
        llm._ctx_ceiling_by_memory = True
        api, _cp, _created = _capacity_api(llm)
        said = []
        with patch(API, api), \
                patch("localm.inference.backends.llamacpp.llama._build_sampler", return_value=999):
            out = list(llm._generate(prompt_tokens=list(range(1, 301)), max_new_tokens=40,
                                     temperature=0.0, top_k=1, top_p=1.0, repeat_penalty=1.0,
                                     on_status=said.append))
        assert llm.last_finish_reason == "length" and len(out) == 40
        assert [s for s in said if getattr(s, "code", None) == "window_short"] == []


class TestSlots:
    def test_slots_recreate_is_gated(self):
        llm = _llm(4096, vram_check=lambda t, c: False)
        llm._ram_check = _gate(lambda t, k: "no", [])
        api, _cp = _api()
        with patch(API, api):
            with pytest.raises(ContextCapacityExceededError):
                llm._recreate_slots_context(16384, False)
        assert api.llama_free.call_count == 0
        assert (llm._ctx_ptr, llm._ctx_capacity) == (222, 4096)
        assert api.llama_memory_clear.call_count == 1
        assert llm._cached_tokens == []


def _fails_above(llm, limit):
    """A fake api (``_capacity_api``) whose native context creation fails for
    more than *limit* cells."""
    api, cp, created = _capacity_api(llm)

    def init(_model, params):
        created.append((params.n_ctx, params.offload_kqv))
        return 0 if params.n_ctx > limit else 444 + len(created)
    api.llama_init_from_model.side_effect = init
    return api, cp, created


class TestCreateFailureKeepsTheContext:
    def test_the_previous_context_and_its_cache_come_back_and_the_chat_goes_on(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: True, cached=list(range(1, 50)))
        llm._ram_check = _gate(lambda t, k: "fits", [])
        api, _cp, created = _fails_above(llm, 4096)
        carried = (list(range(1, 50)), b"state", [])
        cls = type(llm)
        with patch(API, api), \
                patch.object(cls, "_model_has_recurrent_layers", return_value=False), \
                patch.object(cls, "_snapshot_cache", return_value=carried), \
                patch.object(cls, "_restore_cache", return_value=True) as restore:
            with pytest.raises(ContextCapacityExceededError) as caught:
                llm._prefill_fresh_context(list(range(1, 100)), needed=5000)
        assert created == [(8192, True), (4096, True)]
        restore.assert_called_once_with(carried)
        assert (llm._ctx_capacity, llm._offload_kqv) == (4096, True)
        assert llm._ctx_ptr
        llm._tokenizer.use_context.assert_called_with(llm._ctx_ptr)
        assert "4,096-token context is kept" in str(caught.value)
        out = _generate(llm, api, prompt=list(range(1, 31)), max_new_tokens=2)
        assert out == [42, 42]
        assert created[2:] == []

    def test_the_draft_context_is_rebuilt_with_the_kept_one(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: True, cached=[])
        llm._ram_check = _gate(lambda t, k: "fits", [])
        llm._mtp_ctx_ptr = 777
        llm._mtp_usable = True
        api, _cp, created = _fails_above(llm, 4096)
        cls = type(llm)
        with patch(API, api), \
                patch.object(cls, "_free_backend_draft_sampler"), \
                patch.object(cls, "_rebuild_mtp_context") as rebuild, \
                patch.object(cls, "_disable_mtp") as disable:
            with pytest.raises(ContextCapacityExceededError):
                llm._prefill_fresh_context(list(range(1, 100)), needed=5000)
        api.llama_free.assert_any_call(777)
        rebuild.assert_called_once_with(4096, True)
        disable.assert_not_called()
        assert created == [(8192, True), (4096, True)]

    def test_the_kv_placement_of_the_previous_context_is_kept(self):
        llm = _llm(4096, offload_kqv=False, vram_check=lambda t, c, hint=True: False,
                   cached=[])
        llm._ram_check = _gate(lambda t, k: "fits", [])
        api, _cp, created = _fails_above(llm, 4096)
        with patch(API, api):
            with pytest.raises(ContextCapacityExceededError):
                llm._prefill_fresh_context(list(range(1, 100)), needed=5000)
        assert created == [(8192, False), (4096, False)]
        assert llm._offload_kqv is False

    def test_a_reply_that_cannot_grow_ends_with_length_and_the_chat_goes_on(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: t <= 4096, cached=[])
        llm._ram_check = _gate(lambda t, k: "fits", [])
        api, _cp, created = _fails_above(llm, 4096)
        out = _generate(llm, api, prompt=list(range(1, 301)), max_new_tokens=8192)
        assert llm.last_finish_reason == "length"
        assert 0 < len(out) < 8192
        assert llm._ctx_ptr and llm._ctx_capacity == 4096
        assert any(n > 4096 for n, _k in created)
        assert _generate(llm, api, prompt=list(range(1, 31)), max_new_tokens=2) == [42, 42]

    def test_only_when_the_previous_context_cannot_come_back_is_it_a_runtime_error(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: True, cached=[])
        llm._ram_check = _gate(lambda t, k: "fits", [])
        api, _cp, created = _fails_above(llm, 0)
        with patch(API, api):
            with pytest.raises(RuntimeError) as caught:
                llm._prefill_fresh_context(list(range(1, 100)), needed=5000)
        assert not isinstance(caught.value, ContextCapacityExceededError)
        assert created == [(8192, True), (4096, True)]
        assert not llm._ctx_ptr

    def test_slots_recreate_keeps_an_empty_previous_context(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: True)
        api, _cp, created = _fails_above(llm, 4096)
        with patch(API, api):
            with pytest.raises(ContextCapacityExceededError):
                llm._recreate_slots_context(16384, True)
        assert created == [(16384, True), (4096, True)]
        assert (llm._ctx_capacity, llm._offload_kqv) == (4096, True)
        assert llm._ctx_ptr and llm._cached_tokens == []

    def test_slots_recreate_with_no_previous_context_back_is_a_runtime_error(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: True)
        api, _cp, _created = _fails_above(llm, 0)
        with patch(API, api):
            with pytest.raises(RuntimeError) as caught:
                llm._recreate_slots_context(16384, True)
        assert not isinstance(caught.value, ContextCapacityExceededError)
        assert not llm._ctx_ptr


def _raises_above(llm, limit):
    """A fake api whose native context creation raises for more than *limit*
    cells, the way an allocation guard refuses."""
    api, cp, created = _capacity_api(llm)

    def init(_model, params):
        created.append((params.n_ctx, params.offload_kqv))
        if params.n_ctx > limit:
            raise RuntimeError("allocation guard refused")
        return 444 + len(created)
    api.llama_init_from_model.side_effect = init
    return api, cp, created


class TestCreateThatRaisesKeepsTheContext:
    def test_a_create_that_raises_keeps_the_previous_context(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: True, cached=[])
        llm._ram_check = _gate(lambda t, k: "fits", [])
        api, _cp, created = _raises_above(llm, 4096)
        with patch(API, api):
            with pytest.raises(ContextCapacityExceededError) as caught:
                llm._prefill_fresh_context(list(range(1, 100)), needed=5000)
        assert created == [(8192, True), (4096, True)]
        assert llm._ctx_ptr and llm._ctx_capacity == 4096
        assert "allocation guard refused" in str(caught.value)
        assert isinstance(caught.value.__cause__, RuntimeError)
        assert _generate(llm, api, prompt=list(range(1, 31)), max_new_tokens=2) == [42, 42]

    def test_a_raised_refusal_in_vram_grows_the_context_into_system_ram(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: True, cached=[])
        llm._ram_check = _gate(lambda t, k: "fits", [])
        api, _cp, created = _capacity_api(llm)

        def init(_model, params):
            created.append((params.n_ctx, params.offload_kqv))
            if params.n_ctx > 4096 and params.offload_kqv:
                raise RuntimeError("allocation guard refused")
            return 444 + len(created)
        api.llama_init_from_model.side_effect = init
        with patch(API, api):
            llm._prefill_fresh_context(list(range(1, 100)), needed=5000, ram_fallback=True)
        assert created == [(8192, True), (8192, False)]
        assert (llm._ctx_capacity, llm._offload_kqv) == (8192, False)

    def test_adapters_that_fail_on_the_new_context_keep_the_previous_one(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: True, cached=[])
        llm._ram_check = _gate(lambda t, k: "fits", [])
        api, _cp, created = _capacity_api(llm)
        applied = []

        def apply(ctx):
            applied.append(ctx)
            if len(applied) == 1:
                raise OSError("adapter apply failed")
        with patch(API, api), patch.object(type(llm), "_apply_adapters", side_effect=apply):
            with pytest.raises(ContextCapacityExceededError):
                llm._prefill_fresh_context(list(range(1, 100)), needed=5000)
        assert [n for n, _k in created] == [8192, 4096]
        api.llama_free.assert_any_call(applied[0])
        assert llm._ctx_ptr == applied[1] and llm._ctx_capacity == 4096

    def test_slots_recreate_that_raises_keeps_an_empty_previous_context(self):
        llm = _llm(4096, vram_check=lambda t, c, hint=True: True)
        api, _cp, created = _raises_above(llm, 4096)
        with patch(API, api):
            with pytest.raises(ContextCapacityExceededError):
                llm._recreate_slots_context(16384, True)
        assert created == [(16384, True), (4096, True)]
        assert llm._ctx_ptr and llm._ctx_capacity == 4096


def test_every_reply_path_that_trims_the_budget_reports_its_own_cut():
    import ast
    import inspect

    from localm.inference.backends.llamacpp import llama as llama_mod
    tree = ast.parse(inspect.getsource(llama_mod))
    trimming = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            called = {n.func.attr for n in ast.walk(node)
                      if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
            if "_fit_generation_budget" in called and node.name != "_fit_generation_budget":
                trimming[node.name] = called
    assert set(trimming) == {"_generate", "_generate_image", "_generate_slots"}
    for name, called in trimming.items():
        assert {"_budget_cut", "_say_budget_cut"} <= called, name


@pytest.mark.parametrize("ceiling, prompt, asked, cut", [
    (4096, 3000, 2000, 5064), (4096, 100, 2000, 0), (None, 3000, 2000, 0), (4096, 3000, 0, 0)])
def test_the_cut_is_what_the_whole_budget_wanted_when_the_ceiling_lowers_it(
        ceiling, prompt, asked, cut):
    llm = _llm(4096)
    llm._n_ctx_max = ceiling
    assert llm._budget_cut(prompt, asked) == cut


class TestStateCopyLimit:
    """A host copy of KV state may take the available RAM less the margin a
    growing context keeps."""

    def test_the_copy_limit_is_the_available_ram_less_the_margin(self, monkeypatch):
        from localm.inference.backends.llamacpp.llama import LlamaCpp
        gib = 1024 ** 3
        monkeypatch.setattr("localm.sysstats.system_ram", lambda: (32 * gib, 4 * gib))
        assert LlamaCpp._state_copy_limit() == 4 * gib - CTX_RAM_MARGIN_BYTES

    def test_live2_a_2674_mib_copy_fits_4_6_gb_available(self, monkeypatch):
        from localm.inference.backends.llamacpp.llama import LlamaCpp
        monkeypatch.setattr("localm.sysstats.system_ram", lambda: (34 * 10 ** 9, 4_600_000_000))
        assert LlamaCpp._state_copy_limit() > 2674 * 1024 ** 2

    def test_unread_available_ram_means_no_copy(self, monkeypatch):
        from localm.inference.backends.llamacpp.llama import LlamaCpp
        monkeypatch.setattr("localm.sysstats.system_ram", lambda: (32 * 1024 ** 3, None))
        assert LlamaCpp._state_copy_limit() is None
