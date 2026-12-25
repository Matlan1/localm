# SPDX-License-Identifier: AGPL-3.0-or-later
"""A load is sized with LocaLM's own video memory contexts counted: the probe
daemon holds its context before the first free figure is read, and the model
process on Linux with CUDA reads the driver instead of starting a daemon."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from localm import discover
from localm.inference.backends import gguf as gguf_backend
from localm.inference.backends.gguf import GgufBackend, _driver_card_for_worker
from localm.inference.backends.llamacpp import _loader
from localm.inference.backends.llamacpp import _sizing as sizing
from tests.test_gguf_architecture_roles import _gguf
from tests.test_gguf_worker import _worker

MIB = 1024 ** 2
TOTAL = 11910 * MIB
CONTEXT = 255 * MIB
_REAL_START = sizing.VramSizingMixin.__dict__["_start_probe_helper"]


@pytest.fixture
def card(monkeypatch):
    """A card whose free figure drops by one context once the probe daemon has
    been asked for a reading."""
    state = SimpleNamespace(daemon=False)

    def ask():
        state.daemon = True
        return (11651 * MIB - 2 * CONTEXT, TOTAL)

    monkeypatch.setattr(_loader, "gpu_memory_isolated", ask)
    monkeypatch.setattr(_loader, "native_lib_loaded", lambda: False)
    monkeypatch.setattr(sizing.VramSizingMixin, "_start_probe_helper", _REAL_START)
    monkeypatch.setattr(GgufBackend, "_free_total_vram_bytes", staticmethod(
        lambda: (11651 * MIB - (CONTEXT if state.daemon else 0), TOTAL)))
    monkeypatch.setattr(GgufBackend, "_idle_vram_cap", classmethod(lambda cls, total: None))
    monkeypatch.setattr(GgufBackend, "_device_global_free_bytes",
                        staticmethod(lambda total: None))
    return state


def _file(tmp_path):
    return str(_gguf(tmp_path / "model.gguf", "llama"))


def _sized_load(tmp_path, monkeypatch, **options):
    """``load()`` with the native load left out; the free figure its sizing read."""
    b = GgufBackend(_file(tmp_path), **options)
    seen = []

    def size():
        seen.append(GgufBackend._free_vram_bytes())
        return 99

    monkeypatch.setattr(b, "_effective_gpu_layers", size)
    monkeypatch.setattr(b, "_check_vram", lambda: None)
    monkeypatch.setattr(b, "_load_native_repairing_scales", lambda: None)
    b.load()
    return seen[0]


def test_the_first_free_figure_of_a_load_already_counts_the_probe_daemon(
        tmp_path, monkeypatch, card):
    assert _sized_load(tmp_path, monkeypatch) == 11651 * MIB - CONTEXT


def test_a_cpu_only_load_starts_no_probe_daemon(tmp_path, monkeypatch, card):
    _sized_load(tmp_path, monkeypatch, n_gpu_layers=0)

    assert card.daemon is False


def test_the_model_switch_figure_starts_the_probe_daemon_too(tmp_path, monkeypatch, card):
    b = GgufBackend(_file(tmp_path), n_gpu_layers=99)
    monkeypatch.setattr(b, "_model_bytes", lambda: 8 * 1024 * MIB)
    monkeypatch.setattr(b, "_placement_full_offload_need", lambda *a, **k: 1)

    b.gpu_offload_needs()

    assert card.daemon is True


# ---- the model process -------------------------------------------------------


@pytest.fixture
def driver(monkeypatch):
    """Torch does not answer (the native runtime is loaded); the driver knows the
    card on PCI bus 8 and the daemon must not be needed."""
    state = SimpleNamespace(daemon_asked=0, boards={8: (12288 * MIB, 400 * MIB)})

    def ask():
        state.daemon_asked += 1
        return (5 * MIB, TOTAL)

    monkeypatch.setattr(sizing, "_driver_card", None)
    monkeypatch.setattr(_loader, "gpu_memory_isolated", ask)
    monkeypatch.setattr(discover, "nvidia_smi_used_by_bus", lambda: dict(state.boards))
    monkeypatch.setattr(GgufBackend, "_free_total_vram_bytes",
                        staticmethod(lambda: (None, None)))
    monkeypatch.setattr(GgufBackend, "_idle_vram_cap", classmethod(lambda cls, total: None))
    monkeypatch.setattr(GgufBackend, "_device_global_free_bytes",
                        staticmethod(lambda total: None))
    return state


def test_the_model_process_reads_the_drivers_free_figure(driver):
    _worker("m.gguf", driver_card=(8, TOTAL))

    assert GgufBackend._free_vram_bytes() == (12288 - 400) * MIB
    assert driver.daemon_asked == 0


def test_a_card_the_driver_does_not_list_is_asked_of_the_daemon(driver):
    _worker("m.gguf", driver_card=(3, TOTAL))

    assert GgufBackend._free_vram_bytes() == 5 * MIB
    assert driver.daemon_asked == 1


def test_a_model_process_without_a_card_handed_over_asks_the_daemon(driver):
    _worker("m.gguf", driver_card=(8, TOTAL))
    _worker("m.gguf")

    assert GgufBackend._free_vram_bytes() == 5 * MIB


# ---- what the parent hands over ----------------------------------------------


def _gpu(**over):
    return {"index": 0, "name": "card", "total": TOTAL, "free": TOTAL, "pci_bus_id": 8, **over}


@pytest.mark.parametrize("platform, names, layers, gpus, expected", [
    ("linux", ["libggml-cuda.so"], 99, [_gpu()], (8, TOTAL)),
    ("win32", ["ggml-cuda.dll"], 99, [_gpu()], None),
    ("linux", ["libggml-vulkan.so"], 99, [_gpu()], None),
    ("linux", ["libggml-cuda.so"], 0, [_gpu()], None),
    ("linux", ["libggml-cuda.so"], 99, [_gpu(), _gpu(index=1, pci_bus_id=9)], None),
    ("linux", ["libggml-cuda.so"], 99, [_gpu(pci_bus_id=None)], None),
])
def test_which_loads_hand_the_card_to_the_model_process(monkeypatch, platform, names,
                                                        layers, gpus, expected):
    monkeypatch.setattr(gguf_backend.sys, "platform", platform)
    monkeypatch.setattr(discover, "_native_backend_ggml_names", lambda: names)

    assert _driver_card_for_worker(layers, gpus) == expected


def test_the_card_reaches_the_model_process(tmp_path, monkeypatch):
    f = tmp_path / "model.gguf"
    f.write_bytes(b"\0" * 4096)
    b = GgufBackend(str(f), n_gpu_layers=99, n_ctx=512)
    b.effective_gpu_layers = 99
    monkeypatch.setattr(gguf_backend, "_driver_card_for_worker",
                        lambda layers, gpus: (8, TOTAL))
    monkeypatch.setattr(_loader, "gpu_memory_isolated", lambda: None)
    monkeypatch.setattr(GgufBackend, "_free_total_vram_bytes",
                        staticmethod(lambda: (None, None)))
    monkeypatch.setattr(discover, "load_device_memory_isolated", lambda *a, **k: None)
    sent = []

    def spawn(*args, **kwargs):
        sent.extend(a for a in [*args, *kwargs.values()] if isinstance(a, dict))
        return {"n_layers": 32, "kv_bytes_per_token": 0, "supports_images": False}

    with patch("localm.discover.list_gpus", return_value=([], "ok")), \
         patch("localm.inference.backends.llamacpp._runner.ModelRunner.spawn_and_load",
               side_effect=spawn):
        b._load_native()

    assert sent[0]["driver_card"] == (8, TOTAL)


def test_a_bus_number_two_boards_share_names_neither(monkeypatch):
    lines = ("00000001:08:00.0, 100, 40\n00000002:08:00.0, 100, 90\n"
             "00000000:09:00.0, 100, 70\n")
    monkeypatch.setattr("localm.sysprog.find", lambda name: name)
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: SimpleNamespace(
        communicate=lambda timeout: (lines, ""), returncode=0, kill=lambda: None))

    assert discover.nvidia_smi_used_by_bus() == {9: (100 * MIB, 30 * MIB)}
