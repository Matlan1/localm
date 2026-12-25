# SPDX-License-Identifier: AGPL-3.0-or-later
"""A card whose runtime answers 0 of 0 bytes (no video memory left, or a driver
that does not answer) is sized as having no room: no layer goes on it, no memory
breakdown is asked of it, and another LocaLM holding it is named."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace

import pytest

from localm import discover, gpu_registry
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _loader, _measured

GB = 1024 ** 3
MB = 1024 ** 2


@pytest.fixture
def home(tmp_path, monkeypatch):
    from localm import config
    folder = tmp_path / "home"
    folder.mkdir()
    monkeypatch.setattr(config, "HOME_DIR", folder)
    monkeypatch.setattr(_measured, "_KEPT", {})
    monkeypatch.setattr(_measured, "_FAILED", {})
    monkeypatch.setattr(_measured, "_warned_reasons", set())
    monkeypatch.setattr(_measured, "_disk_read", False)
    monkeypatch.setattr(_loader, "runtime_identity", lambda: "runtime-1")
    return folder


@pytest.fixture
def card(home, monkeypatch):
    """One 12 GB card as the readings see it. ``probe`` is what the runtime
    probe answers; torch never answers. ``peers`` are the other LocaLMs."""
    state = SimpleNamespace(probe=_loader.NO_ROOM, peers=[], breakdowns=[])
    board = [{"index": 0, "name": "card", "total": 12 * GB, "free": 228 * MB}]
    monkeypatch.setattr(_loader, "gpu_memory_isolated", lambda: state.probe)
    monkeypatch.setattr(_loader, "breakdown_isolated",
                        lambda *a, **k: state.breakdowns.append(a))
    monkeypatch.setattr(_loader, "last_probe_error", lambda: "")
    monkeypatch.setattr(discover, "list_gpus", lambda *a, **k: board)
    monkeypatch.setattr(discover, "last_gpu_reading", lambda: board)
    monkeypatch.setattr(discover, "resolve_load_gpu_index", lambda *a, **k: 0)
    monkeypatch.setattr(gpu_registry, "list_gpu_peers", lambda **kw: list(state.peers))
    monkeypatch.setattr(gpu_registry, "own_status", lambda: None)
    monkeypatch.setattr(GgufBackend, "_free_total_vram_bytes",
                        staticmethod(lambda: (None, None)))
    monkeypatch.setattr(GgufBackend, "_split_free_total_bytes",
                        classmethod(lambda cls: (None, None, 0)))
    monkeypatch.setattr(GgufBackend, "_plan_gpu_placement", lambda self: None)
    monkeypatch.setattr(GgufBackend, "_idle_vram_cap", classmethod(lambda cls, total: None))
    monkeypatch.setattr(GgufBackend, "_device_global_free_bytes",
                        staticmethod(lambda total: None))
    return state


def _backend(tmp_path, *, size=8 * GB):
    f = tmp_path / "model.gguf"
    f.write_bytes(b"GGUF\x03".ljust(4096, b"\0"))
    b = GgufBackend(str(f), n_gpu_layers=99, n_gpu_layers_auto=True, n_ctx=4096)
    b._model_bytes = lambda: size
    return b


def _peer():
    return {"instance_id": "peer", "pid": 1, "port": 9111, "model": "peer-model",
            "gpu_index": 0}


def test_a_card_that_answers_zero_of_zero_takes_no_layer(tmp_path, card, capsys):
    b = _backend(tmp_path)

    assert b._effective_gpu_layers() == 0

    assert b.last_gpu_sizing["mode"] == "auto"
    assert b.last_gpu_sizing["total_bytes"] == 12 * GB
    said = " ".join(capsys.readouterr().out.split())
    assert "0 of 0 bytes" in said and "its driver does not answer" in said
    assert b.held_by is None


def test_no_breakdown_is_asked_of_a_card_with_no_room(tmp_path, card):
    b = _backend(tmp_path)

    b._effective_gpu_layers()
    assert b.gpu_offload_needs() is not None

    assert card.breakdowns == []


def test_the_other_localm_that_holds_the_card_is_named(tmp_path, card, capsys):
    card.peers = [_peer()]
    b = _backend(tmp_path)

    assert b._effective_gpu_layers() == 0

    assert b.held_by == {"port": 9111, "model": "peer-model"}
    said = " ".join(capsys.readouterr().out.split())
    assert "another LocaLM on this computer (port 9111, 'peer-model')" in said


def test_the_next_load_reads_the_card_again(tmp_path, card):
    card.peers = [_peer()]
    b = _backend(tmp_path, size=2 * GB)
    assert b._effective_gpu_layers() == 0

    card.probe = (11 * GB, 12 * GB)

    assert b._effective_gpu_layers() == 99
    assert b.held_by is None


def test_an_unanswered_probe_still_counts_as_unmeasured(tmp_path, card, monkeypatch):
    card.probe = None
    monkeypatch.setattr(discover, "load_device_memory_isolated", lambda *a, **k: None)
    b = _backend(tmp_path)

    assert b._effective_gpu_layers() == 99

    assert b.last_gpu_sizing["mode"] == "unmeasurable"


def test_a_layer_count_set_by_hand_blames_no_other_localm(tmp_path, card, capsys):
    card.probe, card.peers = (2 * GB, 12 * GB), [_peer()]
    b = _backend(tmp_path)
    b.n_gpu_layers = 10

    assert b._effective_gpu_layers() == 10
    b._check_vram()

    assert "another LocaLM" in " ".join(capsys.readouterr().out.split())
    assert b.held_by is None


def test_no_room_forgets_an_earlier_video_memory_budget(tmp_path, card):
    GgufBackend._idle_cap_thread.note = (1, 2, "earlier")

    assert GgufBackend._free_vram_bytes() == 0

    assert GgufBackend._idle_cap_thread.note is None


@pytest.mark.parametrize("kind, expected", [
    (_loader.GGML_DEV_TYPE_GPU, True),
    (_loader.GGML_DEV_TYPE_ACCEL, False),
])
def test_an_accelerator_alone_is_no_graphics_card(monkeypatch, kind, expected):
    def function(result):
        def call(*args):
            return result
        return call

    fakes = {"ggml_backend_dev_count": function(1), "ggml_backend_dev_get": function(7),
             "ggml_backend_dev_type": function(kind),
             "ggml_backend_dev_memory": function(None)}
    monkeypatch.setattr(_loader, "_ggml_dev_handles", lambda: [])
    monkeypatch.setattr(_loader, "_ggml_sym", lambda handles, name: fakes[name])

    assert (_loader._resolve_gpu_memory() is not None) is expected


@pytest.mark.parametrize("free, total, expected", [
    (0, 0, _loader.NO_ROOM),
    (5, 0, None),
    (3, 8, (3, 8)),
])
def test_what_the_runtime_answers_for_its_one_gpu(monkeypatch, free, total, expected):
    def reads(device, free_out, total_out):
        ctypes.cast(free_out, ctypes.POINTER(ctypes.c_size_t))[0] = free
        ctypes.cast(total_out, ctypes.POINTER(ctypes.c_size_t))[0] = total
    monkeypatch.setattr(_loader, "_loaded_lib", object())
    monkeypatch.setattr(_loader, "_gpu_mem_cache", (None, reads))

    assert _loader.gpu_memory() == expected


def test_a_reading_refused_for_no_room_is_asked_again_once_there_is_room(tmp_path, card):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    params = {"model_path": str(f), "n_gpu_layers": 99, "n_cpu_moe": 0}

    figures, why = _measured.read(params, 4096)
    assert figures is None and "no room" in why
    assert card.breakdowns == []

    card.probe = (8 * GB, 12 * GB)
    _measured.read(params, 4096)

    assert len(card.breakdowns) == 1


def test_figures_already_read_are_used_on_a_card_with_no_room(tmp_path, card):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    params = {"model_path": str(f), "n_gpu_layers": 99, "n_cpu_moe": 0}
    kept = _measured.Measured(3, 2, 1, 0)
    _measured._KEPT[_measured._key(params, 4096)] = kept

    assert _measured.read(params, 4096) == (kept, "")


@pytest.mark.parametrize("offloaded, expected", [
    (0, {"port": 9111, "model": "peer-model"}),
    (32, None),
])
def test_the_load_result_names_the_holder_only_when_layers_left_the_card(offloaded, expected):
    from localm.inference.engine import Engine
    engine = object.__new__(Engine)
    engine._backend = SimpleNamespace(
        gpu_layers_offloaded=offloaded, gpu_layers_total=32,
        held_by={"port": 9111, "model": "peer-model"})

    assert engine.gpu_placement.get("held_by") == expected
