# SPDX-License-Identifier: AGPL-3.0-or-later
"""On Windows, a model load whose CPU device offers llama.cpp's AMX weight
buffer type turns the CPU extra buffer types off when the build is older than b13800,
so no weight lands in a buffer whose free corrupts the heap (llama.cpp issue 33655);
every other load keeps the runtime's default."""

import contextlib
import ctypes
import logging
import sys
from types import SimpleNamespace

import pytest

from localm.inference.backends.llamacpp import _api, _loader, _prefetch_pieces


@pytest.fixture
def offered(monkeypatch):
    state = {"names": ["AMX", "CPU_REPACK"], "build": "b13683"}
    monkeypatch.setattr(_loader, "cpu_extra_buffer_type_names", lambda: state["names"])
    monkeypatch.setattr(_loader, "build_in_use", lambda: state["build"])
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(_api, "_amx_said", False)
    return state


def test_an_amx_cpu_on_windows_loads_without_the_extra_buffer_types(offered, caplog):
    params = SimpleNamespace(use_extra_bufts=True)
    with caplog.at_level(logging.DEBUG, logger="localm"):
        assert _api.keep_weights_out_of_amx(params) is True
        assert _api.keep_weights_out_of_amx(SimpleNamespace(use_extra_bufts=True)) is True
    assert params.use_extra_bufts is False
    said = [r.getMessage() for r in caplog.records if "AMX weight buffer type" in r.getMessage()]
    assert len(said) == 1 and "33655" in said[0] and "AMX, CPU_REPACK" in said[0]


@pytest.mark.parametrize("build, off", [
    ("b13799", True), ("b13800", False), ("b20000", False),
    ("b1415-cpu-b13614", True), ("b1422-cpu-b13800", False),
    ("b1422", True), ("my-b13800-build", True), ("", True), (None, True)])
def test_amx_stays_off_unless_the_build_is_known_to_free_it_right(offered, build, off):
    offered["build"] = build
    params = SimpleNamespace(use_extra_bufts=True)
    assert _api.keep_weights_out_of_amx(params) is off
    assert params.use_extra_bufts is not off


def test_a_build_that_cannot_be_read_keeps_amx_off(offered, monkeypatch):
    def fail():
        raise OSError("gone")
    monkeypatch.setattr(_loader, "build_in_use", fail)
    assert _api.keep_weights_out_of_amx(SimpleNamespace(use_extra_bufts=True)) is True


@pytest.mark.parametrize("names", [["CPU_REPACK"], [], None])
def test_a_cpu_without_amx_keeps_the_extra_buffer_types(offered, names):
    offered["names"] = names
    params = SimpleNamespace(use_extra_bufts=True)
    assert _api.keep_weights_out_of_amx(params) is False
    assert params.use_extra_bufts is True


def test_linux_keeps_the_extra_buffer_types_with_amx(offered, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    params = SimpleNamespace(use_extra_bufts=True)
    assert _api.keep_weights_out_of_amx(params) is False
    assert params.use_extra_bufts is True


def test_a_layout_without_the_field_is_left_alone(offered):
    params = SimpleNamespace()
    assert _api.keep_weights_out_of_amx(params) is False
    assert not hasattr(params, "use_extra_bufts")


def test_every_native_model_load_passes_through_the_check(offered, monkeypatch):
    class _Params(ctypes.Structure):
        _fields_ = [("use_extra_bufts", ctypes.c_bool)]
    seen = []
    monkeypatch.setattr(_api, "_model_params_class", lambda: _Params)
    monkeypatch.setattr(_api, "_bind", lambda *a, **k: (
        lambda path, params: seen.append(bool(params.use_extra_bufts)) or None))
    monkeypatch.setattr(_api, "load_lib", lambda: SimpleNamespace(_handle=0))
    monkeypatch.setattr(_prefetch_pieces, "prefetch_in_pieces", lambda *a: contextlib.nullcontext())
    _api.llama_model_load_from_file("m.gguf", _Params(use_extra_bufts=True))
    assert seen == [False]


def test_the_load_calls_in_localm_all_go_through_the_binding():
    import pathlib
    import re
    root = pathlib.Path(_api.__file__).resolve().parents[3]
    direct = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"(\w+)\.llama_model_load_from_file\(", text):
            if m.group(1) not in ("api", "_api"):
                direct.append(f"{path.name}: {m.group(0)}")
    assert direct == []
