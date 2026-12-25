# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model weights in pieces of at most 1 GiB on unbounded Windows GPU buffer types:
the patch, its guards, its restore, and that both model loads run inside it."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from localm.inference.backends.llamacpp import _weight_pieces as W

PTR = ctypes.sizeof(ctypes.c_void_p)
CPU, GPU = 0, 1


class _Device:
    """One fake ggml device with a real BufferType struct in this process."""

    def __init__(self, handle, name, kind, *, limit=None, device_field=None):
        self.handle = handle
        self.name = name.encode()
        self.kind = kind
        self.allocs = []
        self._alloc = W._ALLOC_BUFFER(self._real_alloc)
        self.st = W.BufferType()
        self.st.device = handle if device_field is None else device_field
        self.st.context = 0x77
        self.st.iface.get_name = 0x11
        self.st.iface.alloc_buffer = ctypes.cast(self._alloc, ctypes.c_void_p).value
        self._limit = None
        if limit is not None:
            self._limit = W._GET_MAX_SIZE(lambda _b: limit)
            self.st.iface.get_max_size = ctypes.cast(self._limit, ctypes.c_void_p).value

    def _real_alloc(self, buft, size):
        self.allocs.append(size)
        return 0x5000 + len(self.allocs)

    @property
    def buft(self):
        return ctypes.addressof(self.st)

    def snapshot(self):
        return bytes(self.st)


def _registry(devices, *, honour_slot=True):
    """Registry functions over *devices*; with honour_slot False the max-size
    query ignores the iface slot (a limit that does not take)."""
    by_handle = {d.handle: d for d in devices}

    def get_max(buft):
        st = W.BufferType.from_address(buft)
        if honour_slot and st.iface.get_max_size:
            return W._GET_MAX_SIZE(st.iface.get_max_size)(buft)
        return W._SIZE_MAX
    return {
        "ggml_backend_dev_count": lambda: len(devices),
        "ggml_backend_dev_get": lambda i: devices[i].handle,
        "ggml_backend_dev_name": lambda h: by_handle[h].name,
        "ggml_backend_dev_type": lambda h: by_handle[h].kind,
        "ggml_backend_dev_buffer_type": lambda h: by_handle[h].buft,
        "ggml_backend_buft_get_max_size": get_max,
    }


def _alloc_through(dev, size):
    return W._ALLOC_BUFFER(dev.st.iface.alloc_buffer)(dev.buft, size)


@pytest.fixture
def win(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")


def test_the_ctypes_layout_is_eight_pointers_then_device_and_context():
    assert ctypes.sizeof(W.BufferTypeIface) == 8 * PTR
    assert W.BufferTypeIface.get_max_size.offset == 4 * PTR
    assert W.BufferType.device.offset == 8 * PTR
    assert W.BufferType.context.offset == 9 * PTR
    assert ctypes.sizeof(W.BufferType) == 10 * PTR


def test_an_unbounded_gpu_buffer_type_is_capped_counted_and_restored(win, monkeypatch, caplog):
    gpu = _Device(0x1000, "ROCm0", GPU)
    before = gpu.snapshot()
    fns = _registry([gpu])
    monkeypatch.setattr(W, "_registry", lambda: fns)
    with caplog.at_level(logging.INFO, logger="localm"):
        with W.weight_pieces() as res:
            assert fns["ggml_backend_buft_get_max_size"](gpu.buft) == W.PIECE_BYTES
            assert _alloc_through(gpu, 1000) == 0x5001
            assert _alloc_through(gpu, 0) == 0x5002
            assert _alloc_through(gpu, 645) == 0x5003
    assert gpu.allocs == [1000, 0, 645]
    assert res.devices == ["ROCm0"] and res.pieces == [1000, 645] and res.skipped == []
    assert gpu.snapshot() == before
    assert fns["ggml_backend_buft_get_max_size"](gpu.buft) == W._SIZE_MAX
    assert "ROCm0 weights in 2 allocation(s) (limit 1024 MiB each" in caplog.text


@pytest.mark.parametrize("dev, reason", [
    (lambda: _Device(0x1000, "Vulkan0", GPU, limit=1 << 30), "has a size limit"),
    (lambda: _Device(0x1000, "ROCm0", GPU, device_field=0x2222),
     "buffer type layout not recognised"),
])
def test_a_gpu_buffer_type_that_fails_a_guard_is_never_written(win, monkeypatch, dev, reason):
    d = dev()
    before = d.snapshot()
    monkeypatch.setattr(W, "_registry", lambda: _registry([d]))
    with W.weight_pieces() as res:
        assert d.snapshot() == before
    assert res.devices == [] and res.skipped == [(d.name.decode(), reason)]
    assert d.snapshot() == before


def test_a_cpu_device_is_left_alone(win, monkeypatch):
    cpu = _Device(0x1000, "CPU", CPU)
    before = cpu.snapshot()
    monkeypatch.setattr(W, "_registry", lambda: _registry([cpu]))
    with W.weight_pieces() as res:
        assert cpu.snapshot() == before
    assert res.devices == [] and res.skipped == []


def test_a_limit_that_does_not_take_is_undone_at_once(win, monkeypatch):
    gpu = _Device(0x1000, "CUDA0", GPU)
    before = gpu.snapshot()
    monkeypatch.setattr(W, "_registry", lambda: _registry([gpu], honour_slot=False))
    with W.weight_pieces() as res:
        assert gpu.snapshot() == before
    assert res.skipped == [("CUDA0", "size limit did not take")] and res.devices == []


def test_the_buffer_type_is_restored_when_the_load_raises(win, monkeypatch):
    gpu = _Device(0x1000, "ROCm0", GPU)
    before = gpu.snapshot()
    monkeypatch.setattr(W, "_registry", lambda: _registry([gpu]))
    with pytest.raises(OSError, match="load failed"):
        with W.weight_pieces():
            assert gpu.snapshot() != before
            raise OSError("load failed")
    assert gpu.snapshot() == before


def test_a_failed_allocation_is_not_counted_as_a_piece(win, monkeypatch):
    gpu = _Device(0x1000, "ROCm0", GPU)
    gpu._real_alloc = lambda buft, size: 0
    gpu._alloc = W._ALLOC_BUFFER(gpu._real_alloc)
    gpu.st.iface.alloc_buffer = ctypes.cast(gpu._alloc, ctypes.c_void_p).value
    monkeypatch.setattr(W, "_registry", lambda: _registry([gpu]))
    with W.weight_pieces() as res:
        assert _alloc_through(gpu, 1000) is None
    assert res.pieces == []


def test_an_interrupt_while_patching_restores_what_was_written(win, monkeypatch):
    a, b = _Device(0x1000, "ROCm0", GPU), _Device(0x2000, "ROCm1", GPU)
    before = a.snapshot()
    fns = _registry([a, b])
    real_name = fns["ggml_backend_dev_name"]

    def name(h):
        if h == b.handle:
            raise KeyboardInterrupt
        return real_name(h)
    fns["ggml_backend_dev_name"] = name
    monkeypatch.setattr(W, "_registry", lambda: fns)
    with pytest.raises(KeyboardInterrupt):
        with W.weight_pieces():
            pass
    assert a.snapshot() == before


def test_two_gpus_are_each_capped(win, monkeypatch):
    a, b = _Device(0x1000, "ROCm0", GPU), _Device(0x2000, "ROCm1", GPU)
    fns = _registry([a, b])
    monkeypatch.setattr(W, "_registry", lambda: fns)
    with W.weight_pieces() as res:
        _alloc_through(a, 3)
        _alloc_through(b, 4)
        assert fns["ggml_backend_buft_get_max_size"](b.buft) == W.PIECE_BYTES
    assert res.devices == ["ROCm0", "ROCm1"] and res.pieces == [3, 4]


def test_nothing_is_patched_off_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    called = []
    monkeypatch.setattr(W, "_registry", lambda: called.append(1))
    with W.weight_pieces() as res:
        pass
    assert called == [] and res.devices == []


def test_nothing_is_patched_without_a_loaded_runtime(win, monkeypatch):
    from localm.inference.backends.llamacpp import _loader
    monkeypatch.setattr(_loader, "_loaded_lib", None)
    with W.weight_pieces() as res:
        pass
    assert res.devices == [] and res.skipped == []


@contextlib.contextmanager
def _recording(state):
    state["active"] = True
    try:
        yield W.WeightPieces()
    finally:
        state["active"] = False


def test_the_main_model_load_runs_inside_weight_pieces(monkeypatch):
    from localm.inference.backends.llamacpp import llama as llama_mod
    from tests.test_mmap_decision import _native_default
    from localm.inference.backends.llamacpp._structs import LlamaModelParamsV3
    state = {"active": False}
    seen = []
    monkeypatch.setattr(W, "weight_pieces", lambda: _recording(state))
    monkeypatch.setattr(llama_mod.api, "llama_backend_init", lambda: None)
    monkeypatch.setattr(llama_mod.api, "llama_model_default_params",
                        lambda: _native_default(LlamaModelParamsV3))
    monkeypatch.setattr(llama_mod.api, "llama_model_load_from_file",
                        lambda path, params: seen.append(state["active"]))
    with patch("localm.discover.apply_main_gpu", lambda mp, **_k: None), \
         patch("localm.discover.apply_gpu_split", lambda mp, ratios_override=None: None):
        with pytest.raises(RuntimeError, match="Failed to load model"):
            llama_mod.LlamaCpp("m.gguf", n_ctx=64, verbose=False, n_gpu_layers=99)
    assert seen == [True] and state["active"] is False


def test_the_draft_model_load_runs_inside_weight_pieces(tmp_path, monkeypatch):
    from tests.test_draft_model_drafting import _loading_llama, _view_api
    llm, path, llama_mod = _loading_llama(tmp_path)
    state = {"active": False}
    seen = []
    monkeypatch.setattr(W, "weight_pieces", lambda: _recording(state))
    with patch.object(llama_mod, "api") as api, \
         patch.object(llama_mod, "set_use_mmap"), \
         patch("localm.discover.apply_gpu_split", return_value=None):
        api.llama_model_default_params.return_value = SimpleNamespace(
            n_gpu_layers=-1, split_mode=1, main_gpu=0)
        _view_api(api)
        api.llama_model_load_from_file.side_effect = (
            lambda p, mp: seen.append(state["active"]) or None)
        llm._load_draft_model(path, None, True, on_gpu=False)
    assert seen == [True] and state["active"] is False


def test_every_context_creation_allocates_its_buffers_in_256_mib_pieces(monkeypatch):
    import contextlib
    import ctypes

    from localm.inference.backends.llamacpp import _alloc_guard, _api
    from localm.inference.backends.llamacpp import _weight_pieces as W

    class _Params(ctypes.Structure):
        _fields_ = [("swa_full", ctypes.c_bool)]
    opened = []
    state = {"in_guard": False}
    real_guard = _alloc_guard.alloc_guard

    @contextlib.contextmanager
    def _guard():
        with real_guard() as guarded:
            state["in_guard"] = True
            try:
                yield guarded
            finally:
                state["in_guard"] = False

    @contextlib.contextmanager
    def _pieces(piece_bytes, what="weights", until_line=None, again=()):
        opened.append((piece_bytes, what, until_line, again, state["in_guard"]))
        yield W.WeightPieces()
    monkeypatch.setattr(_alloc_guard, "alloc_guard", _guard)
    monkeypatch.setattr(W, "weight_pieces", _pieces)
    monkeypatch.setattr(_api, "_context_params_class", lambda: _Params)
    monkeypatch.setattr(_api, "_bind", lambda *a, **k: (
        lambda model, params: opened.append("created") or None))
    _api.llama_init_from_model(1, _Params())
    assert W.CONTEXT_PIECE_BYTES == 256 * 1024 ** 2
    assert opened == [(W.CONTEXT_PIECE_BYTES, "context buffers", W.MEMORY_DONE_LINE,
                       W.MEMORY_AGAIN_LINES, True),
                      "created"]


def test_context_buffers_are_logged_at_debug_and_weights_at_info(monkeypatch, caplog):
    import logging

    from localm.inference.backends.llamacpp import _weight_pieces as W
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(W, "_registry", lambda: (_ for _ in ()).throw(OSError("none")))
    with caplog.at_level(logging.DEBUG, logger="localm"):
        with W.weight_pieces(W.CONTEXT_PIECE_BYTES, "context buffers"):
            pass
        with W.weight_pieces():
            pass
    levels = [r.levelno for r in caplog.records if "device registry unavailable" in r.getMessage()]
    assert levels == [logging.DEBUG, logging.INFO]


def _llama_context(fns, gpu, kv_bytes, compute_bytes, *, log_marker=True):
    """What llama_init_from_model does on *gpu*: the memory module's tensors split at
    the buffer type's size limit, the memory-done line, then the scheduler reading
    the limit once and allocating its compute buffer in chunks of at most that."""
    from localm.inference.backends.llamacpp import _logtap
    limit = fns["ggml_backend_buft_get_max_size"](gpu.buft)
    left = kv_bytes
    while left:
        _alloc_through(gpu, min(left, limit))
        left -= min(left, limit)
    if log_marker:
        _logtap._on_log(1, (W.MEMORY_DONE_LINE + "\n").encode(), None)
    limit = fns["ggml_backend_buft_get_max_size"](gpu.buft)
    left = compute_bytes
    while left:
        _alloc_through(gpu, min(left, limit))
        left -= min(left, limit)


@pytest.fixture
def tap(monkeypatch):
    from localm.inference.backends.llamacpp import _logtap
    monkeypatch.setattr(_logtap, "_installed_lib", object())
    return _logtap


MIB = 1 << 20


def test_a_context_splits_its_kv_cache_and_makes_its_compute_buffer_one_allocation(
        win, monkeypatch, tap):
    gpu = _Device(0x1000, "ROCm0", GPU)
    fns = _registry([gpu])
    monkeypatch.setattr(W, "_registry", lambda: fns)
    with W.weight_pieces(W.CONTEXT_PIECE_BYTES, "context buffers",
                         until_line=W.MEMORY_DONE_LINE) as res:
        _llama_context(fns, gpu, 600 * MIB, 1710 * MIB)
    assert res.pieces == [256 * MIB, 256 * MIB, 88 * MIB]
    assert res.lifted and res.after == [1710 * MIB]
    assert gpu.allocs == [256 * MIB, 256 * MIB, 88 * MIB, 1710 * MIB]
    assert fns["ggml_backend_buft_get_max_size"](gpu.buft) == W._SIZE_MAX
    assert tap._listeners == []


def test_a_memory_that_is_made_a_second_time_is_split_again(win, monkeypatch, tap):
    gpu = _Device(0x1000, "Vulkan0", GPU)
    fns = _registry([gpu])
    monkeypatch.setattr(W, "_registry", lambda: fns)

    def _log(line):
        tap._on_log(1, f"{line}\n".encode(), None)
    with W.weight_pieces(W.CONTEXT_PIECE_BYTES, "context buffers",
                         until_line=W.MEMORY_DONE_LINE, again=W.MEMORY_AGAIN_LINES) as res:
        _llama_context(fns, gpu, 300 * MIB, 10 * MIB)
        _log("sched_reserve: flash attention disabled, recreating the memory with transposed V")
        for size in (256 * MIB, 44 * MIB):
            assert fns["ggml_backend_buft_get_max_size"](gpu.buft) == 256 * MIB
            _alloc_through(gpu, size)
        _log("graph_reserve: reserving a graph for ubatch with n_tokens =  512")
        assert fns["ggml_backend_buft_get_max_size"](gpu.buft) == W._SIZE_MAX
        _alloc_through(gpu, 900 * MIB)
    assert res.pieces == [256 * MIB, 44 * MIB] * 2
    assert res.lifted and res.after == [10 * MIB, 900 * MIB]


def test_a_context_whose_memory_done_line_never_comes_is_split_whole_and_warned(
        win, monkeypatch, tap, caplog):
    gpu = _Device(0x1000, "ROCm0", GPU)
    fns = _registry([gpu])
    monkeypatch.setattr(W, "_registry", lambda: fns)
    with caplog.at_level(logging.WARNING, logger="localm"):
        with W.weight_pieces(W.CONTEXT_PIECE_BYTES, "context buffers",
                             until_line=W.MEMORY_DONE_LINE) as res:
            _llama_context(fns, gpu, 300 * MIB, 600 * MIB, log_marker=False)
    assert not res.lifted and res.after == []
    assert res.pieces == [256 * MIB, 44 * MIB, 256 * MIB, 256 * MIB, 88 * MIB]
    assert "did not log 'llama_context: enumerating backends'" in caplog.text
    assert tap._listeners == []


def test_without_the_log_tap_a_context_is_left_whole_and_warned(win, monkeypatch, caplog):
    from localm.inference.backends.llamacpp import _logtap
    monkeypatch.setattr(_logtap, "_installed_lib", None)
    gpu = _Device(0x1000, "ROCm0", GPU)
    before = gpu.snapshot()
    fns = _registry([gpu])
    monkeypatch.setattr(W, "_registry", lambda: fns)
    with caplog.at_level(logging.WARNING, logger="localm"):
        with W.weight_pieces(W.CONTEXT_PIECE_BYTES, "context buffers",
                             until_line=W.MEMORY_DONE_LINE) as res:
            assert fns["ggml_backend_buft_get_max_size"](gpu.buft) == W._SIZE_MAX
    assert res.devices == [] and gpu.snapshot() == before
    assert "log tap is not installed" in caplog.text
