# SPDX-License-Identifier: AGPL-3.0-or-later
"""After a memory-mapped model load on Windows, the pages the load read leave
this process's working set: the views of the model's files are found by name
and released, the data still reads back, and a load that is not mapped is left
alone."""

import mmap
import sys
from types import SimpleNamespace
from unittest.mock import patch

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


def _worker(mapped):
    from localm.inference.backends.llamacpp._worker import GgufWorker
    w = GgufWorker.__new__(GgufWorker)
    w.model_path = "D:/m/Qwen2.5-7B-Q4_K_M.gguf"
    w._llm = SimpleNamespace(mmap_mapped=mapped)
    return w


@pytest.mark.parametrize("mapped, calls", [(True, 1), (False, 0), (None, 0)])
def test_the_worker_releases_only_after_a_mapped_load(mapped, calls):
    seen = []
    with patch.object(_mapped_pages, "release_mapped_views",
                      side_effect=lambda names: seen.append(names) or 0):
        _worker(mapped)._release_mapped_pages()
    assert len(seen) == calls
    if calls:
        assert seen[0] == {"qwen2.5-7b-q4_k_m.gguf"}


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
