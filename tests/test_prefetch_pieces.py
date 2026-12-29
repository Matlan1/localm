# SPDX-License-Identifier: AGPL-3.0-or-later
"""``_prefetch_pieces``: llama.cpp's prefetch of a mapped model file is made in pieces.

The import that is replaced here is the one of ``_ctypes``, which looks every
function of a DLL up with ``GetProcAddress``: inside the block ``ctypes.WinDLL``
gets what llama.dll would get."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import mmap
import random
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.inference.backends.llamacpp import _prefetch_pieces as pp

windows = pytest.mark.skipif(sys.platform != "win32", reason="PrefetchVirtualMemory is a Windows call")
MIB = 1 << 20


@pytest.mark.parametrize("ranges, piece, expected", [
    ([(100, 25)], 10, [[(100, 10)], [(110, 10)], [(120, 5)]]),
    ([(0, 3), (50, 4), (90, 3), (200, 1)], 10, [[(0, 3), (50, 4), (90, 3)], [(200, 1)]]),
    ([(0, 6), (50, 9)], 10, [[(0, 6), (50, 4)], [(54, 5)]]),
    ([(7, 0), (0, 10), (9, 0)], 10, [[(0, 10)]]),
    ([], 10, []),
])
def test_big_ranges_are_cut_and_small_ones_share_a_piece(ranges, piece, expected):
    assert list(pp.split(ranges, piece)) == expected


def test_the_pieces_cover_every_byte_once_in_order():
    rng = random.Random(1)
    for _ in range(200):
        at, ranges = 0, []
        for _ in range(rng.randrange(1, 12)):
            at += rng.randrange(1, 40)
            size = rng.choice([1, 5, 30, 64, 65, 500])
            ranges.append((at, size))
            at += size
        pieces = list(pp.split(ranges, 64))
        assert all(0 < sum(n for _, n in p) <= 64 for p in pieces)
        assert all(sum(n for _, n in p) == 64 for p in pieces[:-1])
        covered = [a + i for p in pieces for a, n in p for i in range(n)]
        assert covered == [a + i for a, n in ranges for i in range(n)]


@pytest.fixture
def library():
    """The module handle of ``_ctypes``."""
    get = ctypes.WinDLL("kernel32").GetModuleHandleW
    get.argtypes, get.restype = [ctypes.c_wchar_p], ctypes.c_void_p
    handle = get(Path(sys.modules["_ctypes"].__file__).name)
    assert handle
    yield handle
    assert pp._open == {}


def _held(handle):
    return [ctypes.c_uint64.from_address(s).value for s in pp.import_slots(handle)]


def _looked_up(name):
    """The address a fresh ``ctypes.WinDLL("kernel32")`` gets for *name*."""
    return ctypes.cast(ctypes.WinDLL("kernel32")[name], ctypes.c_void_p).value


def _never():
    return False


@windows
def test_the_import_is_replaced_inside_the_block_and_restored_after_it(library):
    before = _held(library)
    real = _looked_up("PrefetchVirtualMemory")
    assert before and all(before)
    with pp.prefetch_in_pieces(library, _never) as record:
        assert record.hooked and record.why == ""
        assert not set(_held(library)) & set(before)
        assert _looked_up("PrefetchVirtualMemory") == pp._addresses()[1] != real
    assert _held(library) == before
    assert _looked_up("PrefetchVirtualMemory") == real


@windows
def test_the_import_is_restored_after_an_exception(library, caplog):
    before = _held(library)
    with caplog.at_level(logging.DEBUG, logger="localm"), pytest.raises(KeyError):
        with pp.prefetch_in_pieces(library, lambda: pytest.fail("asked after a failed load")):
            raise KeyError("x")
    assert _held(library) == before and not caplog.records


@windows
def test_every_other_request_gets_what_the_real_function_gives(library):
    names = ["CreateFileW", "GetLastError", "PrefetchVirtualMemor", "PrefetchVirtualMemoryX",
             "prefetchvirtualmemory", "NoSuchFunction", 1, 5, 60000]

    def ask():
        out = []
        for name in names:
            dll = ctypes.WinDLL("kernel32")
            try:
                out.append(ctypes.cast(dll[name], ctypes.c_void_p).value)
            except AttributeError as e:
                out.append(str(e))
        return out

    before = ask()
    assert any(isinstance(b, int) for b in before) and any(isinstance(b, str) for b in before)
    with pp.prefetch_in_pieces(library, _never):
        assert ask() == before


@windows
def test_the_error_code_of_a_missing_function_reaches_the_caller(library):
    with pp.prefetch_in_pieces(library, _never):
        ask = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p,
                                 use_last_error=True)(_held(library)[0])
        ctypes.set_last_error(0)
        assert not ask(ctypes.WinDLL("kernel32")._handle, b"NoSuchFunction")
        assert ctypes.get_last_error() == 127   # ERROR_PROC_NOT_FOUND


@windows
def test_a_prefetch_through_the_import_is_made_in_pieces(library, caplog):
    with mmap.mmap(-1, 150 * MIB) as memory:
        address = ctypes.addressof(ctypes.c_char.from_buffer(memory))
        entry = pp._Range(address, 150 * MIB)
        with caplog.at_level(logging.DEBUG, logger="localm"), \
                pp.prefetch_in_pieces(library, lambda: True) as record:
            call = ctypes.WinDLL("kernel32").PrefetchVirtualMemory
            call.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulong]
            assert call(ctypes.c_void_p(-1), 1, ctypes.byref(entry), 0) == 1
    assert (record.calls, record.bytes, record.pieces) == (1, 150 * MIB, 3)
    assert [r.levelno for r in caplog.records] == [logging.DEBUG]


class _Kernel:
    """Stands in for ``kernel32``: records each prefetch, refusing the calls in *refuse*."""

    def __init__(self, refuse=()):
        self.calls, self.refuse = [], refuse

    def PrefetchVirtualMemory(self, process, count, entries, flags):
        table = ctypes.cast(entries, ctypes.POINTER(pp._Range))
        self.calls.append((process, [(table[i].address or 0, table[i].size) for i in range(count)], flags))
        return 0 if len(self.calls) in self.refuse else 1


def _call(kernel, monkeypatch, ranges, flags=0):
    monkeypatch.setattr(pp, "_load_kernel32", lambda: kernel)
    table = (pp._Range * len(ranges))(*ranges)
    return pp._prefetch(77, len(ranges), ctypes.addressof(table), flags)


def test_process_flags_and_ranges_are_passed_on(monkeypatch):
    k = _Kernel()
    assert _call(k, monkeypatch, [(4096, 70 * MIB), (1 << 40, MIB)], flags=3) == 1
    assert k.calls == [(77, [(4096, 64 * MIB)], 3),
                       (77, [(4096 + 64 * MIB, 6 * MIB), (1 << 40, MIB)], 3)]


def test_it_stops_at_a_refused_piece_and_says_so(monkeypatch):
    k = _Kernel(refuse=(2,))
    assert _call(k, monkeypatch, [(4096, 300 * MIB)]) == 0
    assert len(k.calls) == 2


def test_when_the_pieces_cannot_be_made_the_whole_is_prefetched(monkeypatch, caplog):
    k = _Kernel()
    monkeypatch.setattr(pp, "split", lambda ranges: 1 / 0)
    with caplog.at_level(logging.WARNING, logger="localm"):
        assert _call(k, monkeypatch, [(4096, 300 * MIB)]) == 1
    assert k.calls == [(77, [(4096, 300 * MIB)], 0)]
    assert "ZeroDivisionError" in caplog.text


@windows
def test_a_block_opened_during_another_gets_pieces_and_keeps_the_import(library):
    """The first block ends while the second, on another thread, is still open."""
    before = _held(library)
    first_open, second_open, first_done = threading.Event(), threading.Event(), threading.Event()
    seen = {}

    def second():
        first_open.wait(10)
        with pp.prefetch_in_pieces(library, _never) as record:
            second_open.set()
            first_done.wait(10)
            seen["still replaced"] = not set(_held(library)) & set(before)
            with mmap.mmap(-1, 100 * MIB) as memory:
                entry = pp._Range(ctypes.addressof(ctypes.c_char.from_buffer(memory)), 100 * MIB)
                call = ctypes.WinDLL("kernel32").PrefetchVirtualMemory
                call.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulong]
                seen["returned"] = call(ctypes.c_void_p(-1), 1, ctypes.byref(entry), 0)
        seen["record"] = record

    thread = threading.Thread(target=second)
    thread.start()
    with pp.prefetch_in_pieces(library, _never) as first:
        first_open.set()
        assert second_open.wait(10)
    first_done.set()
    thread.join(20)
    assert seen["still replaced"] and seen["returned"] == 1
    assert (seen["record"].calls, seen["record"].pieces) == (1, 2)
    assert first.calls == 0, "a prefetch of another thread was counted for this load"
    assert _held(library) == before


@pytest.mark.parametrize("mapped", [True, False])
@windows
def test_a_mapped_load_without_pieces_is_reported(library, caplog, mapped):
    with caplog.at_level(logging.DEBUG, logger="localm"), \
            pp.prefetch_in_pieces(library, lambda: mapped):
        pass
    assert [r.levelno for r in caplog.records] == ([logging.WARNING] if mapped else [])


@windows
def test_a_mapped_load_llama_cpp_does_not_prefetch_is_a_debug_line_with_the_reason(library, caplog):
    with caplog.at_level(logging.DEBUG, logger="localm"), \
            pp.prefetch_in_pieces(library, lambda: True, lambda: "the reason"):
        pass
    assert [r.levelno for r in caplog.records] == [logging.DEBUG]
    assert caplog.records[0].getMessage().endswith("prefetches nothing: the reason")


@windows
def test_a_load_that_was_not_mapped_is_not_asked_why(library, caplog):
    with caplog.at_level(logging.DEBUG, logger="localm"), \
            pp.prefetch_in_pieces(library, _never, lambda: pytest.fail("asked")):
        pass
    assert not caplog.records


@windows
def test_a_library_without_the_import_loads_as_before_and_is_reported(library, caplog, monkeypatch):
    assert pp.import_slots(library, b"NoSuchImport") == []
    monkeypatch.setattr(pp, "import_slots", lambda base: [])
    with caplog.at_level(logging.WARNING, logger="localm"), \
            pp.prefetch_in_pieces(library, lambda: True, lambda: "the reason") as record:
        assert not record.hooked
    assert "does not import GetProcAddress" in caplog.text


def test_off_windows_nothing_is_touched(monkeypatch, caplog):
    monkeypatch.setattr(pp, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(pp, "_enter", lambda base: pytest.fail("touched the library"))
    with caplog.at_level(logging.DEBUG, logger="localm"), \
            pp.prefetch_in_pieces(1, lambda: True) as record:
        pass
    assert not record.hooked and not caplog.records


def _params(**fields):
    from localm.inference.backends.llamacpp import _structs
    params = _structs.LlamaModelParamsV3()
    for name, value in fields.items():
        setattr(params, name, value)
    return params


@pytest.mark.parametrize("fields, viewed, expected", [
    ({"load_mode": 1}, False, True),          # told to map: a full GPU load unmaps the file again
    ({"load_mode": 0}, True, False),          # told not to: a table read on demand is mapped anyway
    ({"load_mode": -1}, True, True),
    ({"load_mode": -1}, False, False),
    ({"load_mode": 1, "vocab_only": True}, True, False),
    ({"load_mode": 1, "no_alloc": True}, True, False),
])
def test_whether_a_load_mapped_the_file(monkeypatch, fields, viewed, expected):
    from localm.inference.backends.llamacpp import _api, _mapped_pages
    monkeypatch.setattr(_mapped_pages, "_mapped_views",
                        lambda names: [(1, 2)] if viewed and names == {"m.gguf"} else [])
    assert _api._file_was_mapped("D:/x/M.gguf", _params(**fields)) is expected


EXPERTS, LARGER = "MoE experts are kept in system RAM", "the model files are larger than the RAM"


@pytest.mark.parametrize("fields, experts, gpu, ram, expected", [
    ({"n_gpu_layers": 99, "tensor_buft_overrides": 1}, 8, True, 1000, EXPERTS),
    ({"n_gpu_layers": 10}, 8, True, 1000, EXPERTS),       # 10 of 24 layers on the card
    ({"n_gpu_layers": 24}, 8, True, 1000, EXPERTS),       # the first layer in RAM
    ({"n_gpu_layers": 25}, 8, True, 1000, ""),            # every expert on the card
    ({"n_gpu_layers": -1}, 8, True, 1000, ""),
    ({"n_gpu_layers": 10}, None, True, 1000, ""),         # no experts in the model
    ({"n_gpu_layers": 99}, None, True, 59, LARGER),       # both parts together: 60 bytes
    ({"n_gpu_layers": 99}, None, True, 60, ""),
    ({"n_gpu_layers": 0}, 8, True, 59, ""),
    ({"n_gpu_layers": 99, "tensor_buft_overrides": 1}, 8, False, 59, ""),
    ({"n_gpu_layers": 99, "tensor_buft_overrides": 1, "load_mode": 3}, 8, True, 59, ""),
    ({"n_gpu_layers": 99}, None, True, None, ""),
])
def test_why_llama_cpp_prefetches_nothing(monkeypatch, tmp_path, fields, experts, gpu, ram, expected):
    from localm import sysstats
    from localm.inference.backends.llamacpp import _api, _loader
    monkeypatch.setattr(_loader, "build_in_use", lambda: "b13800")
    for part, size in ((1, 20), (2, 40)):
        (tmp_path / f"m-0000{part}-of-00002.gguf").write_bytes(b"x" * size)
    meta = {"general.architecture": "qwen3moe", "qwen3moe.block_count": "24",
            "qwen3moe.expert_count": None if experts is None else str(experts)}
    monkeypatch.setattr(_api, "llama_supports_gpu_offload", lambda: gpu)
    monkeypatch.setattr(_api, "llama_model_meta_val_str", lambda model, key: meta[key])
    monkeypatch.setattr(_api, "llama_model_n_layer", lambda model: 23)      # without its draft layer
    monkeypatch.setattr(sysstats, "system_ram", lambda: (ram, None))
    path = str(tmp_path / "m-00001-of-00002.gguf")
    assert _api._prefetch_left_out(5, path, _params(**{"load_mode": 1, **fields})) == expected


@pytest.mark.parametrize("build, expected", [
    ("b13697", ""), ("b13698", EXPERTS), ("b1415-cpu-b13614", ""), ("b1422-cpu-b13800", EXPERTS),
    ("my-own-build", EXPERTS), (None, EXPERTS)])
def test_a_build_that_prefetches_with_experts_in_ram_is_not_given_that_reason(monkeypatch, build, expected):
    from localm.inference.backends.llamacpp import _api, _loader
    meta = {"general.architecture": "qwen3moe", "qwen3moe.expert_count": "8"}
    monkeypatch.setattr(_loader, "build_in_use", lambda: build)
    monkeypatch.setattr(_api, "llama_supports_gpu_offload", lambda: True)
    monkeypatch.setattr(_api, "llama_model_meta_val_str", lambda model, key: meta[key])
    monkeypatch.setattr("localm.inference.backends.llamacpp._sizing.ram_reading", lambda: (None, None))
    monkeypatch.setattr("localm.inference.backends.llamacpp._mapped_pages.model_file_names", lambda path: [])
    params = _params(load_mode=1, n_gpu_layers=99, tensor_buft_overrides=1)
    assert _api._prefetch_left_out(5, "m.gguf", params) == expected


def test_a_reason_that_cannot_be_read_is_none(monkeypatch):
    """The warning stays, and the loaded model is not lost."""
    from localm.inference.backends.llamacpp import _api

    def fail(*a):
        raise OSError("gone")
    monkeypatch.setattr(_api, "llama_supports_gpu_offload", lambda: True)
    monkeypatch.setattr(_api, "llama_model_meta_val_str", fail)
    assert _api._prefetch_left_out(5, "m.gguf", _params(n_gpu_layers=99)) == ""


@pytest.mark.parametrize("model", [5, None])
def test_the_native_load_runs_inside_the_block(monkeypatch, model):
    from localm.inference.backends.llamacpp import _api
    order, asked = [], []

    @contextlib.contextmanager
    def block(handle, was_mapped, left_out):
        order.append(("open", handle))
        yield
        order.append("close")
        asked.append((was_mapped(), left_out()))

    monkeypatch.setattr(pp, "prefetch_in_pieces", block)
    monkeypatch.setattr(_api, "load_lib", lambda: SimpleNamespace(_handle=7))
    monkeypatch.setattr(_api, "_model_params_class", lambda: type(_params()))
    monkeypatch.setattr(_api, "keep_weights_out_of_amx", lambda params: False)
    monkeypatch.setattr(_api, "_prefetch_left_out", lambda model, path, params: (model, path))
    monkeypatch.setattr(_api, "_bind", lambda *a, **k: lambda path, params: order.append("load") or model)
    assert _api.llama_model_load_from_file("m.gguf", _params(load_mode=1)) == model
    assert order == [("open", 7 if sys.platform == "win32" else 0), "load", "close"]
    assert asked == [(model is not None, (model, "m.gguf"))]


_REAL_LOAD = """
import ctypes, logging, sys, threading
from pathlib import Path
from localm.inference.backends.llamacpp import _api as api, _prefetch_pieces as pp, _structs
from localm.inference.backends.llamacpp._loader import load_lib
from localm.setup_llama import tiny_model

lines = []
class Keep(logging.Handler):
    def emit(self, record): lines.append((record.levelname, record.getMessage()))
log = logging.getLogger("localm"); log.setLevel(logging.DEBUG); log.addHandler(Keep())
path = str(tiny_model.write(Path(sys.argv[1]) / "tiny.gguf"))
api.llama_backend_init()
handle = load_lib()._handle
held = [ctypes.c_uint64.from_address(s).value for s in pp.import_slots(handle)]
assert held
def load(mapped):
    params = api.llama_model_default_params()
    none = (ctypes.c_void_p * 1)(None)
    params.devices, params.n_gpu_layers = ctypes.cast(none, ctypes.c_void_p).value, 0
    if mapped is not None: _structs.set_use_mmap(params, mapped)
    model = api.llama_model_load_from_file(path, params)
    assert model
    api.llama_model_free(model)
for mapped in (True, None, False): load(mapped)
said = [m for lvl, m in lines if m.startswith("model file:")]
print("SAID", len(said), all("prefetched in 1 piece" in m for m in said))
print("RESTORED", held == [ctypes.c_uint64.from_address(s).value for s in pp.import_slots(handle)])
"""


@windows
def test_the_real_llama_library_prefetches_a_mapped_model_through_it(tmp_path):
    """Mapped on request and by the build's own default; not when the file is read."""
    from tests._real_gguf import native_runtime_lib_path
    if native_runtime_lib_path() is None:
        pytest.skip("native llama runtime not provisioned")
    out = subprocess.run([sys.executable, "-c", _REAL_LOAD, str(tmp_path)], capture_output=True,
                         text=True, timeout=180, cwd=Path(pp.__file__).parents[4],
                         creationflags=0x08000000)
    assert "SAID 2 True" in out.stdout and "RESTORED True" in out.stdout, out.stdout + out.stderr[-3000:]
