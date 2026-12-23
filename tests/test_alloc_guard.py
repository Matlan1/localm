# SPDX-License-Identifier: AGPL-3.0-or-later
"""A context is created only while its device allocations fit the free video
memory under the budget Windows offers the card: the guard around
``alloc_buffer``, the room it judges against (read now, or read before the last
free), its restore on every exit, the places it does not act, that every context
create goes through it, and that a refused create with the KV cache in VRAM is
followed by the create with it in system RAM."""

from __future__ import annotations

import ctypes
import logging
import sys
from unittest.mock import MagicMock, patch

import threading

import pytest

from localm.inference.backends.llamacpp import _alloc_guard as G
from localm.inference.backends.llamacpp import _api
from localm.inference.backends.llamacpp import _weight_pieces as W
from tests._bare_llama import make_bare_llama

MIB = 1024 ** 2
CAP = 15419 * MIB
HELD = 885 * MIB
FREE = 9419 * MIB
CPU, GPU = 0, 1


class _Device:
    """One fake ggml device with a real BufferType struct in this process."""

    def __init__(self, handle, name, kind, *, alloc_n=None):
        self.handle = handle
        self.name = name.encode()
        self.kind = kind
        self.allocs = []
        self._alloc = W._ALLOC_BUFFER(self._real_alloc)
        self.st = W.BufferType()
        self.st.device = handle
        self.st.iface.alloc_buffer = ctypes.cast(self._alloc, ctypes.c_void_p).value
        if alloc_n:
            self.st.iface.alloc_buffer_n = alloc_n

    def _real_alloc(self, _buft, size):
        self.allocs.append(size)
        return 0x5000 + len(self.allocs)

    @property
    def buft(self):
        return ctypes.addressof(self.st)

    def snapshot(self):
        return bytes(self.st)

    def alloc(self, size):
        """The device allocation through the buffer type as it is now; 0 for NULL."""
        return W._ALLOC_BUFFER(self.st.iface.alloc_buffer)(self.buft, size) or 0


def _registry(devices):
    by_handle = {d.handle: d for d in devices}
    return {
        "ggml_backend_dev_count": lambda: len(devices),
        "ggml_backend_dev_get": lambda i: devices[i].handle,
        "ggml_backend_dev_name": lambda h: by_handle[h].name,
        "ggml_backend_dev_type": lambda h: by_handle[h].kind,
        "ggml_backend_dev_buffer_type": lambda h: by_handle[h].buft,
    }


@pytest.fixture
def gpu(monkeypatch):
    """One GPU device on Windows, 9419 MiB free under an idle budget of 15419
    MiB (``gpu.free`` and ``gpu.reads`` are the free figure and how often it was
    read)."""
    monkeypatch.setattr(sys, "platform", "win32")
    dev = _Device(0x1000, "ROCm0", GPU)
    dev.free = FREE
    dev.reads = 0
    dev.live = (1000 * MIB, 6000 * MIB)

    def free_and_cap():
        dev.reads += 1
        cap = None if dev.free is None else (CAP, HELD, "test reader")
        return dev.free, cap
    monkeypatch.setattr(G, "_registry", lambda: _registry([dev]))
    monkeypatch.setattr(G, "_free_and_cap", free_and_cap)
    monkeypatch.setattr(G, "_live_reading", lambda: dev.live)
    monkeypatch.setattr(G, "_suspended", 0)
    monkeypatch.setattr(G._state, "credit", None, raising=False)
    monkeypatch.setattr(G, "_context_bytes", {})
    return dev


def test_an_allocation_past_the_room_is_refused_and_one_within_it_is_not(gpu):
    room = FREE
    before = gpu.snapshot()
    with G.alloc_guard() as g:
        assert g.acted and g.room == room and g.basis == "read now"
        assert gpu.alloc(room - 100 * MIB) != 0
        assert gpu.alloc(200 * MIB) == 0
        assert gpu.alloc(100 * MIB) != 0
    assert gpu.allocs == [room - 100 * MIB, 100 * MIB]
    assert g.allocated == room
    assert g.refused == [(200 * MIB, room - 100 * MIB)]
    assert gpu.snapshot() == before


def test_the_buffer_type_is_restored_when_the_block_raises(gpu):
    before = gpu.snapshot()
    with pytest.raises(RuntimeError):
        with G.alloc_guard():
            assert gpu.snapshot() != before
            raise RuntimeError("create failed")
    assert gpu.snapshot() == before


def test_the_refusal_is_logged_with_its_figures(gpu, caplog):
    import logging
    with caplog.at_level(logging.INFO, logger="localm"):
        with G.alloc_guard():
            gpu.alloc(10_000 * MIB)
    assert ("a 10000 MiB video memory allocation was refused: 9419 MiB of the card's "
            "memory under the budget Windows offers it (15419 MiB, test reader) is free "
            "(read now) and 0 MiB of this context was already allocated") in caplog.text
    assert "live budget 1000 MiB, this process uses 6000 MiB" in caplog.text


def test_a_host_buffer_type_is_never_wrapped(gpu, monkeypatch):
    host = _Device(0x2000, "CPU", CPU)
    monkeypatch.setattr(G, "_registry", lambda: _registry([host, gpu]))
    host_before = host.snapshot()
    with G.alloc_guard() as g:
        assert g.acted
        assert host.snapshot() == host_before
        assert host.alloc(50_000 * MIB) != 0
    assert host.allocs == [50_000 * MIB]


@pytest.mark.parametrize("devices, why", [(2, "2 GPU devices"), (0, "0 GPU devices")])
def test_the_guard_acts_only_with_one_gpu_device(gpu, monkeypatch, devices, why):
    devs = [_Device(0x1000 + i, "ROCm%d" % i, GPU) for i in range(devices)]
    monkeypatch.setattr(G, "_registry", lambda: _registry(devs))
    before = [d.snapshot() for d in devs]
    with G.alloc_guard() as g:
        assert not g.acted and g.why == why
        assert [d.snapshot() for d in devs] == before


@pytest.mark.parametrize("patch_what, why", [
    (("_free_and_cap", lambda: (FREE, None)),
     "no idle video memory budget lowers the free figure"),
    (("_free_and_cap", lambda: (None, None)), "the free video memory is not readable"),
    (("_registry", lambda: None), "no device registry"),
])
def test_the_guard_says_why_it_does_not_act(gpu, monkeypatch, patch_what, why):
    monkeypatch.setattr(G, *patch_what)
    before = gpu.snapshot()
    with G.alloc_guard() as g:
        assert not g.acted and g.why == why
        assert gpu.alloc(100_000 * MIB) != 0
    assert gpu.snapshot() == before


def test_a_buffer_type_allocating_through_alloc_buffer_n_is_left_alone(gpu, monkeypatch):
    dev = _Device(0x1000, "ROCm0", GPU, alloc_n=0x99)
    monkeypatch.setattr(G, "_registry", lambda: _registry([dev]))
    before = dev.snapshot()
    with G.alloc_guard() as g:
        assert not g.acted and "alloc_buffer_n" in g.why
        assert dev.snapshot() == before


def test_off_windows_nothing_is_touched(gpu, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    before = gpu.snapshot()
    with G.alloc_guard() as g:
        assert not g.acted and g.why == "not Windows"
        assert gpu.snapshot() == before


def test_a_suspended_guard_does_not_act_and_resumes_after(gpu):
    with G.suspended():
        with G.alloc_guard() as g:
            assert not g.acted and g.why == "suspended"
    with G.alloc_guard() as g:
        assert g.acted


def test_the_room_is_never_below_zero(gpu):
    gpu.free = 0
    with G.alloc_guard() as g:
        assert g.room == 0
        assert gpu.alloc(1) == 0


def _native_create(gpu, kv_bytes, compute_bytes):
    """What llama_init_from_model does to the allocator: the KV cache on the
    device when the context asks for it, then the compute buffer; NULL when an
    allocation fails."""
    def create(_model, params):
        if params.offload_kqv and gpu.alloc(kv_bytes) == 0:
            return None
        if gpu.alloc(compute_bytes) == 0:
            return None
        return 0xC0DE
    return create


def _init_through_api(monkeypatch, create):
    """``_api.llama_init_from_model`` over *create* as the native function."""
    class Params:
        offload_kqv = True
        swa_full = False

        def __getattr__(self, name):
            return 0
    monkeypatch.setattr(_api, "_context_params_class", lambda: Params)
    monkeypatch.setattr(_api, "_bind", lambda *a, **k: create)

    def init(model, params):
        result = _api.llama_init_from_model(model, params)
        init.reads.append(G.last)
        return result
    init.reads = []
    return init, Params


def test_every_context_create_goes_through_the_guard(gpu, monkeypatch):
    create = _native_create(gpu, kv_bytes=10000 * MIB, compute_bytes=500 * MIB)
    init, Params = _init_through_api(monkeypatch, create)
    assert init(1, Params()) is None
    assert G.last.refused and G.last.refused[0][0] == 10000 * MIB
    small = Params()
    small.offload_kqv = False
    assert init(1, small) == 0xC0DE


def test_a_create_inside_the_room_is_not_refused(gpu, monkeypatch):
    create = _native_create(gpu, kv_bytes=4000 * MIB, compute_bytes=500 * MIB)
    init, Params = _init_through_api(monkeypatch, create)
    assert init(1, Params()) == 0xC0DE
    assert G.last.refused == [] and G.last.allocated == 4500 * MIB


@pytest.mark.parametrize("ram_fallback", [True, False])
def test_a_refused_vram_create_is_followed_by_the_ram_create_and_the_context_grows(
        gpu, monkeypatch, ram_fallback):
    create = _native_create(gpu, kv_bytes=10000 * MIB, compute_bytes=500 * MIB)
    init, _Params = _init_through_api(monkeypatch, create)
    api = MagicMock()
    cp = _Params()
    api.llama_context_default_params.return_value = cp
    api.llama_init_from_model.side_effect = init
    api.llama_decode.return_value = 0
    from tests._fake_batch import fake_batch_init
    api.llama_batch_init.side_effect = fake_batch_init
    llm = make_bare_llama(_model_ptr=111, _ctx_ptr=222, _n_ctx=4096, _n_ctx_max=65536,
                          _n_ctx_grow=4096, _ctx_capacity=4096, _offload_kqv=True,
                          _kv_supported=True)
    llm._vram_check = lambda t, c: True
    llm._tokenizer.is_eog.return_value = False
    with patch("localm.inference.backends.llamacpp.llama.api", api):
        llm._prefill_fresh_context(list(range(100)), needed=5000, ram_fallback=ram_fallback)
    assert api.llama_init_from_model.call_count == 2
    assert cp.offload_kqv is False
    assert llm._ctx_capacity == 8192 and llm._offload_kqv is False
    assert llm._kv_downgraded is True
    assert [bool(r.refused) for r in init.reads] == [True, False]


def _make(gpu, size_mib, pointer):
    with G.alloc_guard() as made:
        assert gpu.alloc(size_mib * MIB) != 0
    G.note_created(pointer, made)
    return made


def test_a_create_after_a_free_is_judged_against_the_figure_read_before_the_free(gpu):
    gpu.free = 4000 * MIB
    _make(gpu, 3000, 0xAA)

    @G.replaces_context
    def replace():
        G.note_free(0xAA)
        gpu.free = 4000 * MIB
        with G.alloc_guard() as g:
            assert g.room == 7000 * MIB and g.basis == "read before the free"
            assert gpu.alloc(6500 * MIB) != 0
            assert gpu.alloc(600 * MIB) == 0
        return g
    g = replace()
    assert g.refused == [(600 * MIB, 6500 * MIB)] and gpu.reads == 3


def test_two_contexts_freed_before_one_create_both_count(gpu):
    gpu.free = 4000 * MIB
    _make(gpu, 3000, 0xAA)
    _make(gpu, 1000, 0xAB)

    @G.replaces_context
    def replace():
        G.note_free(0xAA)
        G.note_free(0xAB)
        gpu.free = 4000 * MIB
        with G.alloc_guard() as g:
            return g.room
    assert replace() == 8000 * MIB


def test_another_program_closing_between_the_free_and_the_create_raises_the_room(gpu):
    gpu.free = 4000 * MIB
    _make(gpu, 3000, 0xAA)

    @G.replaces_context
    def replace():
        G.note_free(0xAA)
        gpu.free = 9000 * MIB
        with G.alloc_guard() as g:
            return g.room, g.basis
    assert replace() == (9000 * MIB, "read now")


def test_the_credit_belongs_to_its_operation_and_is_dropped_when_it_ends(gpu):
    gpu.free = 4000 * MIB
    _make(gpu, 3000, 0xAA)

    @G.replaces_context
    def replace_then_fail():
        G.note_free(0xAA)
        raise RuntimeError("create failed")
    with pytest.raises(RuntimeError):
        replace_then_fail()
    assert G._state.credit is None
    with G.alloc_guard() as g:
        assert g.room == 4000 * MIB and g.basis == "read now"


def test_a_free_with_no_create_behind_it_leaves_no_credit(gpu):
    gpu.free = 4000 * MIB
    _make(gpu, 3000, 0xAA)
    reads = gpu.reads
    G.note_free(0xAA)
    assert gpu.reads == reads and G._context_bytes == {}
    with G.alloc_guard() as g:
        assert g.room == 4000 * MIB and g.basis == "read now"


def test_a_nested_operation_shares_the_outer_credit(gpu):
    gpu.free = 4000 * MIB
    _make(gpu, 3000, 0xAA)

    @G.replaces_context
    def inner():
        with G.alloc_guard() as g:
            return g.room

    @G.replaces_context
    def outer():
        G.note_free(0xAA)
        gpu.free = 4000 * MIB
        return inner()
    assert outer() == 7000 * MIB
    assert G._state.credit is None


def test_a_free_of_a_context_the_guard_did_not_see_reads_nothing(gpu):
    @G.replaces_context
    def replace():
        G.note_free(0xBB)
        return G._state.credit.free_before
    assert replace() is None and gpu.reads == 0


def test_a_context_that_went_on_after_a_refused_optional_buffer_keeps_its_bytes(gpu):
    with G.alloc_guard() as g:
        assert gpu.alloc(9000 * MIB) != 0
        assert gpu.alloc(600 * MIB) == 0
    G.note_created(0xCC, g)
    assert G._context_bytes == {0xCC: 9000 * MIB}


def test_a_context_the_guard_did_not_act_on_leaves_nothing_to_release(gpu):
    with G.suspended():
        with G.alloc_guard() as g:
            gpu.alloc(100 * MIB)
    G.note_created(0xCC, g)
    assert G._context_bytes == {}





def test_the_live_budget_and_use_are_logged_and_decide_nothing(gpu, caplog):
    import logging
    gpu.live = (1 * MIB, 1 * MIB)
    with caplog.at_level(logging.DEBUG, logger="localm"):
        with G.alloc_guard() as g:
            assert gpu.alloc(9000 * MIB) != 0
    assert g.refused == [] and (g.budget, g.usage) == (1 * MIB, 1 * MIB)
    assert "live budget 1 MiB, this process uses 1 MiB" in caplog.text


def test_the_wrapper_is_not_in_the_buffer_type_after_a_create(gpu, monkeypatch):
    create = _native_create(gpu, kv_bytes=4000 * MIB, compute_bytes=500 * MIB)
    init, Params = _init_through_api(monkeypatch, create)
    before = gpu.snapshot()
    init(1, Params())
    assert gpu.snapshot() == before
    assert gpu.alloc(50_000 * MIB) != 0


def test_when_the_ram_create_fails_too_the_context_is_refused_and_nothing_is_left(
        gpu, monkeypatch):
    def create(_model, params):
        if params.offload_kqv:
            return None if gpu.alloc(10_000 * MIB) == 0 else 0xC0DE
        return None
    init, Params = _init_through_api(monkeypatch, create)
    api = MagicMock()
    api.llama_context_default_params.return_value = Params()
    api.llama_init_from_model.side_effect = init
    from tests._fake_batch import fake_batch_init
    api.llama_batch_init.side_effect = fake_batch_init
    llm = make_bare_llama(_model_ptr=111, _ctx_ptr=222, _n_ctx=4096, _n_ctx_max=65536,
                          _n_ctx_grow=4096, _ctx_capacity=4096, _offload_kqv=True,
                          _kv_supported=True)
    llm._vram_check = lambda t, c: True
    before = gpu.snapshot()
    with patch("localm.inference.backends.llamacpp.llama.api", api):
        with pytest.raises(RuntimeError, match="even with the KV cache in system RAM"):
            llm._prefill_fresh_context(list(range(100)), needed=5000, ram_fallback=True)
    # The new window and then the previous one, each in VRAM and then in RAM.
    assert api.llama_init_from_model.call_count == 4
    assert llm._ctx_ptr is None
    assert gpu.snapshot() == before


def test_the_check_after_a_create_still_acts_when_the_guard_let_the_create_through(
        gpu, monkeypatch, caplog):
    import logging
    from localm.gpu_usage import PagedVram
    from localm.inference.backends.llamacpp import llama as llama_mod
    create = _native_create(gpu, kv_bytes=4000 * MIB, compute_bytes=500 * MIB)
    init, _Params = _init_through_api(monkeypatch, create)
    api = MagicMock()
    api.llama_context_default_params.return_value = _Params()
    api.llama_init_from_model.side_effect = init
    readings = iter([PagedVram(300 * MIB, 0, 0, 0, ""), PagedVram(1900 * MIB, 0, 0, 0, "")])
    llm = make_bare_llama(_model_ptr=111, _ctx_ptr=None, n_parallel=2)
    with patch("localm.inference.backends.llamacpp.llama.api", api), \
            patch.object(llama_mod, "_paged_gpu_bytes", side_effect=lambda: next(readings)), \
            caplog.at_level(logging.INFO, logger="localm"):
        llm._recreate_slots_context(24576, True)
    assert init.reads[0].acted and init.reads[0].refused == []
    assert "moved 1600 MiB" in caplog.text and "it is left there" in caplog.text
    assert llm._offload_kqv is True


def _params(offload):
    class P:
        offload_kqv = offload
    return P()


def test_a_null_the_guard_did_not_cause_is_not_retried():
    calls = []

    def create(params):
        calls.append(params.offload_kqv)
        return None
    assert G.create_with_ram_retry(create, _params(True)) == (None, False)
    assert calls == [True]


def test_a_create_that_already_keeps_its_kv_in_ram_is_retried_only_without_the_guard(
        gpu, caplog):
    import logging
    calls = []

    def create(params):
        calls.append((params.offload_kqv, G._suspended))
        with G.alloc_guard():
            gpu.alloc(50_000 * MIB)
        return None
    with caplog.at_level(logging.WARNING, logger="localm"):
        assert G.create_with_ram_retry(create, _params(False)) == (None, True)
    assert calls == [(False, 0), (False, 1)]
    assert "creating it without the video memory guard" in caplog.text


def test_a_stale_refusal_does_not_trigger_a_retry(gpu):
    with G.alloc_guard():
        gpu.alloc(50_000 * MIB)
    assert G.last.refused
    calls = []

    def create(params):
        calls.append(params.offload_kqv)
        return None
    assert G.create_with_ram_retry(create, _params(True)) == (None, False)
    assert calls == [True]


def test_the_ram_retry_follows_a_refusal_and_reports_the_second_result(gpu):
    seen = []

    def create(params):
        seen.append(params.offload_kqv)
        with G.alloc_guard():
            ok = (not params.offload_kqv) or gpu.alloc(50_000 * MIB) != 0
        return 0xC0DE if ok else None
    p = _params(True)
    assert G.create_with_ram_retry(create, p) == (0xC0DE, True)
    assert seen == [True, False] and p.offload_kqv is False


def test_the_load_time_context_keeps_its_kv_in_ram_after_a_refusal(gpu, monkeypatch):
    create = _native_create(gpu, kv_bytes=10000 * MIB, compute_bytes=500 * MIB)
    init, Params = _init_through_api(monkeypatch, create)
    api = MagicMock()
    api.llama_init_from_model.side_effect = init
    llm = make_bare_llama(_model_ptr=111, _ctx_ptr=None)
    cp = Params()
    with patch("localm.inference.backends.llamacpp.llama.api", api):
        ctx = llm._init_context(111, cp)
    assert ctx == 0xC0DE and cp.offload_kqv is False and llm._kv_downgraded is True
    llm._place_kv(4096, True)
    assert llm._offload_kqv is False and llm.take_kv_ram_notice() == 4096


def test_a_context_knows_whether_it_was_made_after_the_loads_shared_memory_reading(
        gpu, monkeypatch):
    create = _native_create(gpu, kv_bytes=1000 * MIB, compute_bytes=500 * MIB)
    init, Params = _init_through_api(monkeypatch, create)
    api = MagicMock()
    api.llama_init_from_model.side_effect = init
    llm = make_bare_llama(_model_ptr=111, _ctx_ptr=None)
    with patch("localm.inference.backends.llamacpp.llama.api", api):
        llm._init_context(111, Params())
        assert llm._born_after_baseline is False
        llm._shared_baseline_taken = True
        llm._init_context(111, Params())
    assert llm._born_after_baseline is True


def test_a_create_that_fails_after_its_first_chunk_is_not_charged_to_the_next_one(
        gpu, monkeypatch):
    """Through ``_api.llama_init_from_model``: a create that allocated its KV
    cache and was refused its compute buffer leaves nothing in the operation's
    credit, so the create after it is judged against the figure it was given."""
    gpu.free = 4000 * MIB
    _make(gpu, 3000, 0xAA)
    fail = _native_create(gpu, kv_bytes=5000 * MIB, compute_bytes=5000 * MIB)
    init, Params = _init_through_api(monkeypatch, fail)

    @G.replaces_context
    def replace():
        G.note_free(0xAA)
        assert init(1, Params()) is None
        assert G.last.allocated == 5000 * MIB and G.last.refused
        assert G._state.credit.allocated == 0
        monkeypatch.setattr(_api, "_bind", lambda *a, **k: _native_create(gpu, 3000 * MIB, 0))
        assert init(1, Params()) == 0xC0DE
        assert G._state.credit.allocated == 3000 * MIB
        assert G._context_bytes == {0xC0DE: 3000 * MIB}
    replace()


class _MoeCreate:
    """What a create with the MoE cache does to the allocator: the KV cache on
    the device when asked for, then the cache's device buffer, then the compute
    buffer. The cache's buffer is the one the guard refuses."""

    def __init__(self, gpu, kv=2000, moe=9000, compute=300, driver_null_on=None):
        self.gpu, self.kv, self.moe, self.compute = gpu, kv * MIB, moe * MIB, compute * MIB
        self.driver_null_on = driver_null_on
        self.calls = []

    def __call__(self, params):
        self.calls.append((params.offload_kqv, G._suspended))
        steps = ([self.kv] if params.offload_kqv else []) + [self.moe, self.compute]
        with G.alloc_guard():
            for size in steps:
                if size == self.driver_null_on or self.gpu.alloc(size) == 0:
                    return None
        return 0xC0DE


def test_a_moe_cache_buffer_the_guard_refuses_is_created_without_the_guard(gpu, caplog):
    import logging
    gpu.free = 6000 * MIB
    create = _MoeCreate(gpu)
    with caplog.at_level(logging.WARNING, logger="localm"):
        ctx, in_ram = G.create_with_ram_retry(create, _params(True))
    assert (ctx, in_ram) == (0xC0DE, True)
    assert create.calls == [(True, 0), (False, 0), (False, 1)]
    assert "refused: 6000 MiB" in caplog.text
    assert "creating it without the video memory guard" in caplog.text


def test_a_real_allocation_failure_is_not_taken_round_the_loop_again(gpu):
    gpu.free = 20_000 * MIB
    create = _MoeCreate(gpu, moe=9000, driver_null_on=9000 * MIB)
    assert G.create_with_ram_retry(create, _params(True)) == (None, False)
    assert create.calls == [(True, 0)]


def test_a_real_failure_of_the_ram_create_after_a_refusal_is_not_retried_without_the_guard(
        gpu):
    gpu.free = 4000 * MIB
    create = _MoeCreate(gpu, kv=5000, moe=900, compute=300, driver_null_on=900 * MIB)
    assert G.create_with_ram_retry(create, _params(True)) == (None, True)
    assert create.calls == [(True, 0), (False, 0)]


@pytest.mark.parametrize("patch_what, why", [
    (("_free_and_cap", lambda: (FREE, None)),
     "no idle video memory budget lowers the free figure"),
    (("_free_and_cap", lambda: (None, None)), "the free video memory is not readable"),
    (("_registry", lambda: None), "no device registry"),
])
def test_a_guard_that_cannot_act_on_windows_says_so_once_at_warning(
        gpu, monkeypatch, caplog, patch_what, why):
    monkeypatch.setattr(G, "_warned", set())
    monkeypatch.setattr(G, *patch_what)
    with caplog.at_level(logging.DEBUG):
        for _ in range(2):
            with G.alloc_guard():
                pass
    warnings = [r for r in caplog.records
                if r.levelno == logging.WARNING and why in r.getMessage()]
    assert len(warnings) == 1


def test_a_gpu_count_the_guard_is_not_built_for_is_not_a_warning(gpu, monkeypatch, caplog):
    devs = [_Device(0x1000 + i, "ROCm%d" % i, GPU) for i in range(2)]
    monkeypatch.setattr(G, "_registry", lambda: _registry(devs))
    monkeypatch.setattr(G, "_warned", set())
    with caplog.at_level(logging.DEBUG):
        with G.alloc_guard():
            pass
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_the_cap_a_thread_read_is_not_taken_over_by_another_threads_reading(monkeypatch):
    import threading
    from localm.inference.backends.llamacpp._sizing import VramSizingMixin
    monkeypatch.setattr(VramSizingMixin, "_idle_vram_cap",
                        classmethod(lambda cls, total: (total - 100, "reader")))
    VramSizingMixin._within_idle_cap(500, 1000)
    mine = VramSizingMixin._idle_cap_thread.note
    seen = []

    def other():
        monkeypatch.setattr(VramSizingMixin, "_idle_vram_cap",
                            classmethod(lambda cls, total: None))
        VramSizingMixin._within_idle_cap(500, 1000)
        seen.append(VramSizingMixin._idle_cap_thread.note)
    t = threading.Thread(target=other)
    t.start()
    t.join()
    assert seen == [None] and VramSizingMixin._idle_cap_thread.note == mine is not None


def test_bytes_let_be_created_outside_are_remembered_for_that_creation_only(gpu):
    def create(params):
        with G.alloc_guard():
            ok = gpu.alloc(50_000 * MIB) != 0
        return 0xC0DE if ok or G._suspended else None
    assert G.create_with_ram_retry(create, _params(False)) == (0xC0DE, True)
    assert G.born_outside == 50_000 * MIB
    assert G.create_with_ram_retry(lambda params: 0xC0DE, _params(True)) == (0xC0DE, False)
    assert G.born_outside == 0


@pytest.mark.parametrize("ram_holds, offloads, expected", [
    (False, [True], (None, False)), (True, [True, False], (0xC0DE, True)),
])
def test_the_kv_cache_moves_to_system_ram_only_when_ram_holds_it(
        gpu, ram_holds, offloads, expected):
    seen = []

    def create(params):
        seen.append(params.offload_kqv)
        with G.alloc_guard():
            ok = (not params.offload_kqv) or gpu.alloc(50_000 * MIB) != 0
        return 0xC0DE if ok else None
    assert G.create_with_ram_retry(create, _params(True), lambda: ram_holds) == expected
    assert seen == offloads


def _in_thread(fn):
    done = threading.Event()

    def run():
        fn()
        done.set()
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, done


def test_a_suspension_on_one_thread_never_switches_the_guard_off_for_another(gpu):
    seen = []

    def guarded():
        with G.alloc_guard() as result:
            seen.append(result.why)
    with G.suspended():
        thread, done = _in_thread(guarded)
        assert not done.wait(0.2)
    thread.join(5)
    assert done.is_set() and seen == [""]


def test_a_suspension_waits_for_a_guarded_creation_on_another_thread(gpu):
    order = []

    def measuring():
        with G.suspended():
            order.append("measured")
    with G.alloc_guard():
        thread, done = _in_thread(measuring)
        assert not done.wait(0.2)
        order.append("created")
    thread.join(5)
    assert order == ["created", "measured"]
