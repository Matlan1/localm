# SPDX-License-Identifier: AGPL-3.0-or-later
"""The host-weight pinning choice of a load (decide_host_pinning) and how
LlamaCpp applies it: no_host=True sets llama_model_params.no_host, which keeps
the weights held in system RAM out of the GPU backend's pinned host buffer;
the default keeps the runtime's pinned buffer."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from localm.inference.backends.llamacpp import _sizing as sizing
from localm.inference.backends.llamacpp import llama as llama_mod
from localm.inference.backends.llamacpp.llama import LlamaCpp


def _no_host(monkeypatch, no_host, use_mmap=False):
    seen = {}
    api = MagicMock()
    api.llama_model_default_params.return_value = SimpleNamespace(
        main_gpu=0, n_gpu_layers=0, use_mmap=True, devices=None, split_mode=1,
        tensor_split=None, no_host=False)
    api.llama_context_default_params.return_value = MagicMock()

    def load(path, mp):
        seen["no_host"] = mp.no_host
        return None
    api.llama_model_load_from_file.side_effect = load
    kwargs = {} if no_host is None else {"no_host": no_host}
    with patch.object(llama_mod, "api", api), \
            patch("localm.discover.apply_main_gpu"), \
            patch("localm.discover.apply_gpu_split", return_value=None), \
            patch("localm.discover.apply_gpu_devices", return_value=None), \
            pytest.raises(RuntimeError, match="Failed to load model"):
        LlamaCpp("m.gguf", n_ctx=512, n_gpu_layers=99, use_mmap=use_mmap, verbose=True,
                 **kwargs)
    return seen["no_host"]


@pytest.mark.parametrize("use_mmap", [False, True, None])
def test_no_host_true_keeps_host_weights_unpinned(monkeypatch, use_mmap):
    assert _no_host(monkeypatch, True, use_mmap) is True


@pytest.mark.parametrize("no_host", [False, None])
def test_the_default_keeps_the_runtime_pinned_buffer(monkeypatch, no_host):
    assert _no_host(monkeypatch, no_host) is False


GIB = 1024 ** 3
MARGIN = sizing.HOST_BUFFER_MARGIN_BYTES
HEADROOM = sizing.HOST_RAM_HEADROOM_BYTES


class TestTheDecision:
    def test_a_load_read_into_memory_that_fits_both_budgets_is_pinned(self):
        p = sizing.decide_host_pinning(True, 99, False, 4 * GIB, 4 * GIB + MARGIN,
                                       4 * GIB + HEADROOM)
        assert p.pinned and p.reason == "fits"

    def test_one_byte_over_the_shared_budget_is_not_pinned(self):
        p = sizing.decide_host_pinning(True, 99, False, 4 * GIB, 4 * GIB + MARGIN - 1,
                                       64 * GIB)
        assert not p.pinned and p.reason == "exceeds_shared_budget"

    def test_one_byte_over_the_ram_is_not_pinned(self):
        p = sizing.decide_host_pinning(True, 99, False, 4 * GIB, 64 * GIB,
                                       4 * GIB + HEADROOM - 1)
        assert not p.pinned and p.reason == "exceeds_ram"

    @pytest.mark.parametrize("use_mmap", [True, None])
    def test_a_memory_mapped_load_is_never_pinned(self, use_mmap):
        p = sizing.decide_host_pinning(True, 99, use_mmap, GIB, 64 * GIB, 64 * GIB)
        assert not p.pinned and p.reason == "mmap"

    @pytest.mark.parametrize("host,room,ram", [(None, 64 * GIB, 64 * GIB),
                                               (GIB, None, 64 * GIB), (GIB, 64 * GIB, None)])
    def test_an_unknown_reading_is_not_pinned(self, host, room, ram):
        p = sizing.decide_host_pinning(True, 99, False, host, room, ram)
        assert not p.pinned and p.reason == "unknown"

    @pytest.mark.parametrize("windows,layers,host,reason", [
        (False, 99, 30 * GIB, "not_windows"), (True, 0, 30 * GIB, "no_gpu"),
        (True, 99, 0, "nothing_held")])
    def test_other_loads_keep_the_runtime_default(self, windows, layers, host, reason):
        p = sizing.decide_host_pinning(windows, layers, False, host, 0, 0)
        assert p.pinned and p.reason == reason

    def test_every_reason_has_a_log_line(self):
        for reason in ("not_windows", "no_gpu", "nothing_held", "mmap", "unknown",
                       "exceeds_shared_budget", "exceeds_ram", "fits"):
            line = sizing.describe_host_pinning(sizing.HostPinning(False, reason, GIB, GIB, GIB))
            assert line.startswith("host weights: ") and reason in line


class TestTheLoadsReadings:
    def _resolve(self, monkeypatch, decision, room):
        import sys
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr("localm.gpu_usage.shared_video_memory_room", lambda: room)
        owner = SimpleNamespace(
            _mmap_byte_counts=lambda layers, on_gpu, moe: (6 * GIB, 6 * GIB, True),
            _load_n_cpu_moe=lambda: 20, _ram_reading=lambda: (32 * GIB, 20 * GIB))
        return sizing.VramSizingMixin._resolve_host_pinning(owner, 99, decision), owner

    def test_a_load_read_into_memory_is_decided_on_the_shared_room_and_logged(
            self, monkeypatch, caplog):
        import logging
        decision = sizing.MmapDecision(False, "fits_ram", 6 * GIB, 32 * GIB, 20 * GIB)
        with caplog.at_level(logging.INFO, logger="localm"):
            pinning, owner = self._resolve(monkeypatch, decision, 6 * GIB + MARGIN)
        assert pinning == sizing.HostPinning(True, "fits", 6 * GIB, 6 * GIB + MARGIN, 20 * GIB)
        assert owner.last_host_pinning is pinning
        assert any("host weights: pinned" in r.getMessage() for r in caplog.records)

    def test_a_shared_room_short_by_one_byte_unpins(self, monkeypatch):
        decision = sizing.MmapDecision(False, "fits_ram", 6 * GIB, 32 * GIB, 20 * GIB)
        pinning, _owner = self._resolve(monkeypatch, decision, 6 * GIB + MARGIN - 1)
        assert not pinning.pinned and pinning.reason == "exceeds_shared_budget"

    def test_a_memory_mapped_load_reads_nothing_and_is_unpinned(self, monkeypatch):
        decision = sizing.MmapDecision(None, "cpu_exceeds_ram", 30 * GIB, 32 * GIB, 20 * GIB)
        pinning, _owner = self._resolve(monkeypatch, decision, None)
        assert not pinning.pinned and pinning.reason == "mmap"
