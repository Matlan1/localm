# SPDX-License-Identifier: AGPL-3.0-or-later
"""``preflight()`` holds the refusals a backend can decide without VRAM or a worker, so a switch
can refuse before it frees room, and ``load()`` still runs them first."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from localm.inference.backends import hf as hf_backend
from localm.inference.backends.base import (
    AdapterLoadError,
    CustomCodeRefusedError,
    ModelRefusedError,
    UnsupportedModelRoleError,
)
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.hf import HFBackend
from localm.inference.engine import Engine
from tests.test_gguf_architecture_roles import _gguf


def _custom_code_folder(folder: Path) -> Path:
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(
        {"model_type": "no_such_type", "auto_map": {"AutoModelForCausalLM": "modeling_x.X"}}),
        encoding="utf-8")
    return folder


@pytest.fixture
def setting_off(monkeypatch):
    monkeypatch.setattr(hf_backend, "_trust_remote_code_enabled", lambda: False)


def test_a_custom_code_folder_is_refused_by_preflight_as_a_model_refusal(tmp_path, setting_off):
    backend = HFBackend(str(_custom_code_folder(tmp_path / "m")))
    with pytest.raises(CustomCodeRefusedError) as caught:
        backend.preflight()
    assert isinstance(caught.value, ModelRefusedError)
    assert caught.value.code == "custom_code"
    assert "requires custom code" in str(caught.value)
    assert getattr(backend, "_runner", None) is None


def test_hf_load_runs_preflight_before_it_builds_a_runner(tmp_path, monkeypatch):
    backend = HFBackend(str(tmp_path))

    class Marker(Exception):
        pass

    def refuse():
        raise Marker

    monkeypatch.setattr(backend, "preflight", refuse)
    monkeypatch.setattr(hf_backend, "HFRunner",
                        lambda *a, **k: pytest.fail("a runner was built before preflight"))
    with pytest.raises(Marker):
        backend.load()


def test_a_non_chat_gguf_is_refused_by_preflight(tmp_path):
    backend = GgufBackend(str(_gguf(tmp_path / "m.gguf", "flux")))
    with pytest.raises(UnsupportedModelRoleError):
        backend.preflight()


def test_gguf_load_runs_preflight_before_any_sizing(tmp_path, monkeypatch):
    backend = GgufBackend(str(_gguf(tmp_path / "m.gguf", "llama")))

    class Marker(Exception):
        pass

    def refuse():
        raise Marker

    monkeypatch.setattr(backend, "preflight", refuse)
    monkeypatch.setattr(backend, "_effective_gpu_layers",
                        lambda *a, **k: pytest.fail("sizing ran before preflight"))
    with pytest.raises(Marker):
        backend.load()


def test_a_missing_split_part_is_refused_by_preflight(tmp_path):
    first = tmp_path / "m-00001-of-00002.gguf"
    _gguf(first, "llama")
    with pytest.raises(OSError):
        GgufBackend(str(first)).preflight()


def test_engine_preflight_refuses_a_fresh_engine_like_its_load_would(tmp_path, setting_off):
    engine = Engine(str(_custom_code_folder(tmp_path / "m")), display_name="m")
    with pytest.raises(CustomCodeRefusedError):
        engine.preflight()
    assert not engine.loaded


def test_engine_preflight_sees_the_registered_adapters_of_a_fresh_engine(tmp_path, monkeypatch):
    engine = Engine(str(_gguf(tmp_path / "m.gguf", "llama")), display_name="m")
    gone = tmp_path / "gone.gguf"
    monkeypatch.setattr("localm.model_manager.get_model_adapters", lambda name: [(str(gone), 1.0)])
    monkeypatch.setattr("localm.model_manager.get_model_info",
                        lambda name: (str(tmp_path / "m.gguf"), "hint"))
    with pytest.raises(AdapterLoadError) as caught:
        engine.preflight()
    assert "gone.gguf" in str(caught.value)


def test_a_backend_without_preflight_is_accepted_by_the_engine(tmp_path):
    engine = Engine(str(_gguf(tmp_path / "m.gguf", "llama")), display_name="m")
    engine._backend = object()
    engine.preflight()
