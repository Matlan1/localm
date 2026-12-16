# SPDX-License-Identifier: AGPL-3.0-or-later
"""After a memory-mapped model load on Windows, the pages the load read leave
this process's working set: the views of the model's files are found by name
and released, the data still reads back, and a load that is not mapped is left
alone."""

import mmap
import sys
from types import SimpleNamespace

import pytest

from localm.inference.backends.llamacpp import _mapped_pages
from localm.inference.backends.llamacpp._mapped_pages import (model_file_names,
                                                               release_mapped_views)

MIB = 1024 ** 2


class TestModelFileNames:
    def test_a_single_file(self):
        assert model_file_names("D:/m/Qwen2.5-7B-Q4_K_M.gguf") == {"qwen2.5-7b-q4_k_m.gguf"}

    def test_every_part_of_a_split_model(self):
        assert model_file_names("D:/m/Qwen4-35B-00001-of-00002.gguf") == {
            "qwen4-35b-00001-of-00002.gguf", "qwen4-35b-00002-of-00002.gguf"}


@pytest.mark.skipif(sys.platform != "win32", reason="the working set release is Windows-only")
class TestRelease:
    def test_a_read_view_leaves_the_working_set_and_still_reads_back(self, tmp_path):
        import psutil
        path = tmp_path / "probe-model.gguf"
        data = bytes(range(256)) * (32 * MIB // 256)
        path.write_bytes(data)
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            total = sum(m[i] for i in range(0, len(m), 4096))
            me = psutil.Process()
            before = me.memory_full_info()
            released = release_mapped_views({"probe-model.gguf"})
            after = me.memory_full_info()
            assert released >= 32 * MIB
            assert (before.rss - before.uss) - (after.rss - after.uss) >= 24 * MIB
            assert sum(m[i] for i in range(0, len(m), 4096)) == total

    def test_no_view_of_another_file_is_touched(self, tmp_path):
        path = tmp_path / "other.gguf"
        path.write_bytes(b"\0" * MIB)
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ):
            assert release_mapped_views({"probe-model.gguf"}) == 0


def test_other_platforms_release_nothing(monkeypatch):
    monkeypatch.setattr(_mapped_pages.sys, "platform", "linux")
    assert release_mapped_views({"x.gguf"}) is None


def _worker(released):
    from localm.inference.backends.llamacpp._worker import GgufWorker
    w = GgufWorker.__new__(GgufWorker)
    w._llm = SimpleNamespace(load_releaser=SimpleNamespace(released=released))
    return w


@pytest.mark.parametrize("released, lines", [(4 * 1024 * MIB, 1), (0, 0)])
def test_the_worker_reports_what_the_load_released(caplog, released, lines):
    import logging
    with caplog.at_level(logging.INFO, logger="localm"):
        _worker(released)._report_released_pages()
    said = [r for r in caplog.records if "released the working-set pages" in r.getMessage()]
    assert len(said) == lines
    if lines:
        assert "4096 MiB" in said[0].getMessage()


class TestWhichLoadsRelease:
    def _make(self, monkeypatch, **kw):
        monkeypatch.setattr(_mapped_pages.sys, "platform", "win32")
        args = dict(use_mmap=None, gpu_layers=99, mlock=False)
        args.update(kw)
        return _mapped_pages.load_releaser("D:/m/a.gguf", **args)

    def test_a_mapped_gpu_load_releases(self, monkeypatch):
        assert isinstance(self._make(monkeypatch), _mapped_pages.LoadReleaser)
        assert isinstance(self._make(monkeypatch, use_mmap=True), _mapped_pages.LoadReleaser)

    def test_a_load_with_no_layer_on_a_gpu_does_not(self, monkeypatch):
        assert self._make(monkeypatch, gpu_layers=0) is None

    def test_a_read_load_does_not(self, monkeypatch):
        assert self._make(monkeypatch, use_mmap=False) is None

    def test_a_locked_load_does_not(self, monkeypatch):
        assert self._make(monkeypatch, mlock=True) is None

    def test_other_platforms_do_not(self, monkeypatch):
        monkeypatch.setattr(_mapped_pages.sys, "platform", "linux")
        assert _mapped_pages.load_releaser("D:/m/a.gguf", use_mmap=None, gpu_layers=99,
                                           mlock=False) is None


def test_mlock_is_read_from_every_params_layout():
    from localm.inference.backends.llamacpp import _structs
    for cls in _structs._LOAD_MODE_LAYOUTS:
        mp = cls()
        mp.load_mode = _structs.LLAMA_LOAD_MODE_MMAP_MLOCK
        assert _structs.get_use_mlock(mp) is True
        mp.load_mode = _structs.LLAMA_LOAD_MODE_MMAP
        assert _structs.get_use_mlock(mp) is False
    assert _structs.get_use_mlock(SimpleNamespace(use_mlock=True)) is True


class TestLoadReleaser:
    def _releaser(self, monkeypatch, views):
        listed, unlocked = [], []
        monkeypatch.setattr(_mapped_pages.sys, "platform", "win32")
        monkeypatch.setattr(_mapped_pages, "_mapped_views",
                            lambda names: listed.append(names) or list(views))
        monkeypatch.setattr(_mapped_pages, "_unlock",
                            lambda v: unlocked.append(list(v)) or sum(s for _b, s in v))
        return _mapped_pages.LoadReleaser({"m.gguf"}), listed, unlocked

    def test_the_views_are_released_every_step_and_listed_once(self, monkeypatch):
        rel, listed, unlocked = self._releaser(monkeypatch, [(4096, 8 * MIB)])
        for progress in (0.0, 0.005, 0.01, 0.021, 0.03, 0.05, 1.0):
            rel.step(progress)
        assert len(listed) == 1
        assert len(unlocked) == 4
        assert rel.released == 8 * MIB

    @pytest.mark.parametrize("before", [[0.99], [0.0, 0.985], [0.5, 0.995], []])
    def test_the_end_of_the_load_always_releases(self, monkeypatch, before):
        rel, _listed, unlocked = self._releaser(monkeypatch, [(4096, MIB)])
        for progress in before:
            rel.step(progress)
        done = len(unlocked)
        rel.step(1.0)
        assert len(unlocked) == done + 1

    def test_a_load_that_maps_no_view_is_not_looked_at_again(self, monkeypatch):
        rel, listed, unlocked = self._releaser(monkeypatch, [])
        for progress in (0.0, 0.5, 1.0):
            rel.step(progress)
        assert len(listed) == 1 and unlocked == []

    def test_a_failure_never_raises(self, monkeypatch):
        monkeypatch.setattr(_mapped_pages.sys, "platform", "win32")

        def boom(_names):
            raise OSError("VirtualQuery failed")
        monkeypatch.setattr(_mapped_pages, "_mapped_views", boom)
        _mapped_pages.LoadReleaser({"m.gguf"}).step(0.5)

    def test_other_platforms_do_nothing(self, monkeypatch):
        rel, listed, unlocked = self._releaser(monkeypatch, [(4096, MIB)])
        monkeypatch.setattr(_mapped_pages.sys, "platform", "linux")
        rel.step(0.5)
        assert listed == [] and unlocked == []


@pytest.mark.skipif(sys.platform != "win32", reason="the private working set is Windows-only")
class TestFileBackedResident:
    def test_committed_memory_never_touched_does_not_hide_resident_file_pages(self, tmp_path):
        import ctypes
        from ctypes import wintypes
        path = tmp_path / "resident-probe.gguf"
        path.write_bytes(bytes(range(256)) * (64 * MIB // 256))
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.VirtualAlloc.restype = ctypes.c_void_p
        k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD,
                                     wintypes.DWORD]
        k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            sum(m[i] for i in range(0, len(m), 4096))
            read = _mapped_pages.file_backed_resident_bytes()
            block = k32.VirtualAlloc(None, 512 * MIB, 0x3000, 0x04)
            try:
                committed = _mapped_pages.file_backed_resident_bytes()
                ctypes.memset(block, 1, 128 * MIB)
                touched = _mapped_pages.file_backed_resident_bytes()
            finally:
                k32.VirtualFree(block, 0, 0x8000)
        assert read >= 60 * MIB
        assert committed >= 60 * MIB and touched >= 60 * MIB
        assert abs(committed - read) < 16 * MIB and abs(touched - read) < 16 * MIB

    def test_without_the_private_working_set_the_unique_set_is_used(self, monkeypatch):
        import psutil
        monkeypatch.setattr(_mapped_pages, "_private_working_set", lambda: None)
        monkeypatch.setattr(psutil.Process, "memory_full_info",
                            lambda self: SimpleNamespace(rss=900 * MIB, uss=300 * MIB))
        assert _mapped_pages.file_backed_resident_bytes() == 600 * MIB

    def test_the_resident_pages_of_named_files_alone_are_counted(self, tmp_path):
        own, other = tmp_path / "model.gguf", tmp_path / "draft.gguf"
        own.write_bytes(bytes(48 * MIB))
        other.write_bytes(bytes(range(256)) * (16 * MIB // 256))
        with open(own, "rb") as fa, open(other, "rb") as fb, \
                mmap.mmap(fa.fileno(), 0, access=mmap.ACCESS_READ) as ma, \
                mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ) as mb:
            sum(ma[i] for i in range(0, len(ma), 4096))
            sum(mb[i] for i in range(0, 8 * MIB, 4096))
            draft = _mapped_pages.resident_bytes_of({"draft.gguf"})
            both = _mapped_pages.resident_bytes_of({"draft.gguf", "model.gguf"})
            none = _mapped_pages.resident_bytes_of({"absent.gguf"})
        assert 8 * MIB <= draft <= 9 * MIB
        assert 56 * MIB <= both <= 57 * MIB
        assert none == 0

