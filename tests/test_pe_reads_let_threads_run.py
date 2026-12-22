# SPDX-License-Identifier: AGPL-3.0-or-later
"""``pe_deps`` and ``card_family`` search a DLL through ordinary file reads, block by
block, and find what a search of the whole file finds."""

from __future__ import annotations

import io
import random
import struct
import sys
from pathlib import Path

import pytest

from localm import pe_deps
from localm.setup_llama import card_family


@pytest.fixture
def opened(tmp_path):
    files = []

    def make(raw: bytes, block: int):
        path = tmp_path / f"{len(files)}.bin"
        path.write_bytes(raw)
        f = open(path, "rb")
        files.append(f)
        view = pe_deps._FileBytes(f)
        view.BLOCK = block
        return view
    yield make
    for f in files:
        f.close()


def test_find_and_slices_answer_as_bytes_do(opened):
    rng = random.Random(3)
    for block in (1, 2, 3, 7, 64):
        raw = bytes(rng.choice(b"ab\0") for _ in range(100))
        view = opened(raw, block)
        assert len(view) == 100
        for what in (b"a", b"ab", b"abab", b"\0\0\0", b"zz", raw[90:], raw):
            for start in (0, 1, 50, 99, 100):
                assert view.find(what, start) == raw.find(what, start), (block, what, start)
        for a, b in ((0, 4), (95, 200), (200, 300), (5, 5)):
            assert view[a:b] == raw[a:b]


def test_a_short_or_negative_read_is_a_struct_error(opened):
    view = opened(b"12345", 4)
    assert pe_deps._unpack("<I", view, 1) == struct.unpack_from("<I", b"12345", 1)
    for at in (2, 50, -4):
        with pytest.raises(struct.error):
            pe_deps._unpack("<I", view, at)


@pytest.mark.skipif(sys.platform != "win32", reason="reads a DLL of this Python")
def test_a_real_dll_reads_as_its_bytes_do():
    dll = Path(sys.base_prefix) / f"python3{sys.version_info[1]}.dll"
    raw = dll.read_bytes()
    assert "KERNEL32.dll" in pe_deps.imported_dlls(dll)
    assert pe_deps.imported_dlls(dll) == pe_deps.imported_dlls(raw)
    assert pe_deps.machine(dll) == pe_deps.machine(raw) is not None
    assert pe_deps.file_version(dll)[:2] == sys.version_info[:2]


def test_a_file_whose_read_fails_counts_as_not_readable(tmp_path, monkeypatch):
    path = tmp_path / "x.dll"
    path.write_bytes(b"MZ" + bytes(200))

    def broken(self, part):
        raise OSError("the disk")
    monkeypatch.setattr(pe_deps._FileBytes, "__getitem__", broken)
    monkeypatch.setattr(pe_deps._FileBytes, "find", lambda self, what, start=0: broken(self, None))
    assert pe_deps.machine(path) is None
    assert pe_deps.imported_dlls(path) == []
    assert pe_deps.file_version(path) is None
    (tmp_path / "empty").write_bytes(b"")
    assert pe_deps.machine(tmp_path / "empty") is None


@pytest.mark.parametrize("block", [1, 2, 3, 5, 7, 8, 1000])
def test_gpu_names_are_found_whole_across_blocks(block, monkeypatch):
    raw = b"..gfx1030\0gfx90a gfx103\0xgfxgfx1201zzgfx10 gfx906gfx1100"
    monkeypatch.setattr(card_family, "_BLOCK", block)
    assert card_family._targets_in(io.BytesIO(raw)) == {
        m.decode() for m in card_family._TARGET_RE.findall(raw)}
