# SPDX-License-Identifier: AGPL-3.0-or-later
"""localm/inference/backends/llamacpp/_breakdown.py: reading llama.cpp's
per-device memory breakdown (a std::map returned by value) in each standard
library's layout, and refusing a read whose structure or content does not hold.
"""

from __future__ import annotations

import ctypes
import struct
import sys
from types import SimpleNamespace

import pytest

from localm.inference.backends.llamacpp import _breakdown as bd

MiB = 1024 * 1024
MSVC_SYMBOL = ("?llama_get_memory_breakdown@@YA?AV?$map@PEAUggml_backend_buffer_type@@"
               "Ullama_memory_breakdown_data@@U?$less@PEAUggml_backend_buffer_type@@@std@@"
               "V?$allocator@U?$pair@QEAUggml_backend_buffer_type@@Ullama_memory_breakdown_data"
               "@@@std@@@4@@std@@PEBUllama_context@@@Z")
ITANIUM_SYMBOL = "_Z25llama_get_memory_breakdownPK13llama_context"

ENTRIES = [(0x1000, 100 * MiB, 8 * MiB, 3 * MiB),
           (0x2000, 7 * MiB, 0, 0),
           (0x3000, 0, 1 * MiB, 2 * MiB)]


def _addr(buf) -> int:
    return ctypes.addressof(buf)


class _Tree:
    """Memory for a std::map of ENTRIES-shaped rows in one layout: the nodes
    stay alive as long as the object does."""

    def __init__(self, layout: str, rows, size_field=None):
        self.layout = layout
        self.nodes = [ctypes.create_string_buffer(64) for _ in rows]
        self.head = ctypes.create_string_buffer(64)
        n = len(rows)
        # a balanced shape: node 0 is the root, node 1 its left, node 2 its right
        links = {0: (1 if n > 1 else None, 2 if n > 2 else None), 1: (None, None), 2: (None, None)}
        sentinel = _addr(self.head) if layout == "msvc" else 0
        for i, row in enumerate(rows):
            raw = bytearray(64)
            left, right = links[i]
            lp = _addr(self.nodes[left]) if left is not None else sentinel
            rp = _addr(self.nodes[right]) if right is not None else sentinel
            if layout == "msvc":
                struct.pack_into("<Q", raw, 0, lp)
                struct.pack_into("<Q", raw, 16, rp)
            elif layout == "libstdc++":
                struct.pack_into("<Q", raw, 16, lp)
                struct.pack_into("<Q", raw, 24, rp)
            else:
                struct.pack_into("<Q", raw, 0, lp)
                struct.pack_into("<Q", raw, 8, rp)
            struct.pack_into("<QQQQ", raw, 32, *row)
            ctypes.memmove(self.nodes[i], bytes(raw), 64)
        root = _addr(self.nodes[0]) if n else sentinel
        size = n if size_field is None else size_field
        if layout == "msvc":
            head = bytearray(64)
            head[25] = 1
            struct.pack_into("<Q", head, 8, root)
            ctypes.memmove(self.head, bytes(head), 64)
            self.obj = struct.pack("<QQ", _addr(self.head), size).ljust(32, b"\0")
        elif layout == "libstdc++":
            obj = bytearray(48)
            struct.pack_into("<Q", obj, 16, root)
            struct.pack_into("<Q", obj, 40, size)
            self.obj = bytes(obj)
        else:
            obj = bytearray(24)
            struct.pack_into("<Q", obj, 8, root)
            struct.pack_into("<Q", obj, 16, size)
            self.obj = bytes(obj)


LAYOUTS = ["msvc", "libstdc++", "libc++"]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_parse_map_reads_every_entry(layout):
    tree = _Tree(layout, ENTRIES)
    entries, why = bd.parse_map(tree.obj, layout)
    assert why == ""
    assert sorted(entries) == sorted(ENTRIES)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_parse_map_reads_an_empty_map(layout):
    tree = _Tree(layout, [])
    assert bd.parse_map(tree.obj, layout) == ([], "")


@pytest.mark.parametrize("layout", LAYOUTS)
def test_parse_map_refuses_a_size_field_that_disagrees_with_the_nodes(layout):
    tree = _Tree(layout, ENTRIES, size_field=2)
    entries, why = bd.parse_map(tree.obj, layout)
    assert entries is None and "size field" in why


@pytest.mark.parametrize("layout", LAYOUTS)
def test_parse_map_refuses_an_absurd_entry_count(layout):
    tree = _Tree(layout, ENTRIES, size_field=10 ** 6)
    entries, why = bd.parse_map(tree.obj, layout)
    assert entries is None and "claims" in why


@pytest.mark.parametrize("layout", LAYOUTS)
def test_parse_map_refuses_an_unreadable_node(layout):
    tree = _Tree(layout, ENTRIES)
    obj = bytearray(tree.obj)
    root_at = {"msvc": None, "libstdc++": 16, "libc++": 8}[layout]
    if root_at is None:
        struct.pack_into("<Q", obj, 0, 0x10)
    else:
        struct.pack_into("<Q", obj, root_at, 0x10)
    entries, why = bd.parse_map(bytes(obj), layout)
    assert entries is None and why


@pytest.mark.parametrize("layout", ["libstdc++", "libc++"])
def test_parse_map_refuses_a_cycle(layout):
    tree = _Tree(layout, ENTRIES)
    raw = bytearray(ctypes.string_at(_addr(tree.nodes[1]), 64))
    left_at = 16 if layout == "libstdc++" else 0
    struct.pack_into("<Q", raw, left_at, _addr(tree.nodes[0]))
    ctypes.memmove(tree.nodes[1], bytes(raw), 64)
    entries, why = bd.parse_map(tree.obj, layout)
    assert entries is None and "cycle" in why


def test_parse_map_refuses_an_unknown_layout():
    entries, why = bd.parse_map(b"\0" * 64, "weird")
    assert entries is None and "layout" in why


def test_safe_read_answers_none_for_unmapped_memory_and_bytes_for_mapped():
    buf = ctypes.create_string_buffer(b"abcdefgh", 8)
    assert bd.safe_read(_addr(buf), 8) == b"abcdefgh"
    assert bd.safe_read(0x10, 8) is None
    assert bd.safe_read(0, 8) is None


def test_layout_for_msvc_symbol():
    assert bd.layout_for(MSVC_SYMBOL, []) == "msvc"
    assert bd.layout_for("?llama_get_memory_breakdown@@YAXXZ", []) is None


def test_layout_for_itanium_uses_platform_and_runtime_library():
    assert bd.layout_for(ITANIUM_SYMBOL, [], platform="darwin") == "libc++"
    assert bd.layout_for("_" + ITANIUM_SYMBOL, [], platform="darwin") == "libc++"
    assert bd.layout_for(ITANIUM_SYMBOL, ["libstdc++.so.6", "libc.so.6"], platform="linux") == "libstdc++"
    assert bd.layout_for(ITANIUM_SYMBOL, ["libc++.so.1"], platform="linux") == "libc++"
    assert bd.layout_for(ITANIUM_SYMBOL, ["libc.so.6"], platform="linux") is None


def test_layout_for_plain_name_has_no_layout():
    assert bd.layout_for("llama_get_memory_breakdown", ["libstdc++.so.6"], platform="linux") is None


def _figures(**kw):
    return {name: bd.BufferFigures(*v) for name, v in kw.items()}


def test_check_accepts_matching_compute_and_model_within_the_file():
    figs = _figures(ROCm0=(9902 * MiB, 890 * MiB, 2100 * MiB), ROCm_Host=(0, 0, 240 * MiB))
    logged = [("ROCm0", 2100 * MiB), ("ROCm_Host", 240 * MiB)]
    assert bd.check_breakdown(figs, logged) == ""


def test_check_refuses_a_compute_figure_the_runtime_did_not_log():
    figs = _figures(ROCm0=(0, 0, 2100 * MiB))
    why = bd.check_breakdown(figs, [("ROCm0", 2000 * MiB)])
    assert "ROCm0 compute is" in why


def test_check_refuses_compute_bytes_for_a_buffer_the_runtime_never_logged():
    figs = _figures(ROCm0=(0, 0, 2000 * MiB), CPU=(0, 0, 300 * MiB))
    why = bd.check_breakdown(figs, [("ROCm0", 2000 * MiB)])
    assert "CPU compute is" in why


def test_check_refuses_a_logged_buffer_the_map_lacks():
    figs = _figures(CPU=(0, 0, 0))
    why = bd.check_breakdown(figs, [("ROCm0", 2000 * MiB)])
    assert "lacks" in why


def test_check_refuses_when_nothing_was_logged_to_compare_with():
    assert "no compute buffer line" in bd.check_breakdown(_figures(CPU=(1, 0, 0)), [])


def test_check_refuses_an_implausible_figure():
    figs = _figures(ROCm0=(1 << 41, 0, 1 * MiB))
    why = bd.check_breakdown(figs, [("ROCm0", 1 * MiB)])
    assert "implausible" in why


def test_check_accepts_model_bytes_above_the_file_of_a_tied_embedding_model():
    figs = _figures(ROCm0=(536_529_152, 0, 1 * MiB))
    assert bd.check_breakdown(figs, [("ROCm0", 1 * MiB)]) == ""


def test_read_breakdown_refuses_a_runtime_without_the_export(monkeypatch):
    from localm.inference.backends.llamacpp import _symbols
    monkeypatch.setattr(_symbols, "mangled_name", lambda image, plain: None)

    class _Lib:
        _name = "libllama-stub.so"

    out = bd.read_breakdown(1, logged_compute=[], lib=_Lib())
    assert out.figures is None and "does not export" in out.why


def test_read_breakdown_refuses_an_export_with_no_known_layout(monkeypatch):
    from localm.inference.backends.llamacpp import _symbols
    monkeypatch.setattr(_symbols, "mangled_name", lambda image, plain: ITANIUM_SYMBOL)
    monkeypatch.setattr(_symbols, "exported_names", lambda image: ["libc.so.6"])

    class _Lib:
        _name = "libllama-stub.so"

    monkeypatch.setattr(sys, "platform", "linux")
    out = bd.read_breakdown(1, logged_compute=[], lib=_Lib())
    assert out.figures is None and "no known map layout" in out.why


@pytest.mark.parametrize("logged, fits", [
    ([("CPU", 10000000), ("CPU", 10216544)], True),
    ([("CPU", 20216544)], False),
])
def test_each_logged_compute_line_brings_its_own_rounding(logged, fits):
    figures = {"CPU": bd.BufferFigures(0, 0, 20226048)}
    assert (bd.check_breakdown(figures, logged) == "") is fits


@pytest.mark.parametrize("logged, compute", [
    ([("CPU", 10108144), ("CPU", 10108144)], 10108144),
    ([("CPU", 10108144), ("CPU", 10108143)], 20216288),
    ([("CPU", 20216288)], 20216288),
])
def test_a_shared_compute_buffer_is_counted_once(logged, compute):
    figures = {"CPU": bd.BufferFigures(5, 6, 20216288), "MTL0": bd.BufferFigures(1, 2, 3)}
    got = bd.count_shared_compute_once(figures, logged)
    assert got["CPU"] == bd.BufferFigures(5, 6, compute)
    assert got["MTL0"] == figures["MTL0"]


def test_the_read_counts_a_shared_compute_buffer_once(monkeypatch):
    from localm.inference.backends.llamacpp import _symbols
    compute = 10 * 1024 ** 2
    monkeypatch.setattr(_symbols, "mangled_name", lambda path, name: "?mangled")
    monkeypatch.setattr(_symbols, "exported_names", lambda path: [])
    monkeypatch.setattr(bd, "layout_for", lambda symbol, names: "msvc")
    monkeypatch.setattr(bd, "_buft_name_fn", lambda: lambda key: b"CPU")
    monkeypatch.setattr(bd, "_bind", lambda lib, symbol, layout:
                        lambda ctx: SimpleNamespace(raw=b""))
    monkeypatch.setattr(bd, "parse_map", lambda raw, layout: ([(1, 5, 6, 2 * compute)], ""))
    monkeypatch.setattr(bd, "safe_read", lambda address, size: b"")
    lib = SimpleNamespace(_name="llama.dll")
    out = bd.read_breakdown(1, logged_compute=[("CPU", compute)] * 2, lib=lib)
    assert out.why == ""
    assert out.figures["CPU"] == bd.BufferFigures(5, 6, compute)
