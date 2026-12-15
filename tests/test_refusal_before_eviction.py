# SPDX-License-Identifier: AGPL-3.0-or-later
"""A switch to a model the backend refuses leaves the loaded models loaded.

The refusals that need no VRAM and no worker (custom code, unsupported folder
format, unsafe tokenizer or shard index, a GGUF that is not a chat model) are
decided by ``Engine.preflight`` before ``switch_engine`` frees room for the
load.
"""

import asyncio

import pytest
from fastapi import HTTPException

from localm.inference import http_server as hs
from tests.conftest import probe_double


class _Resident:
    def __init__(self, name):
        self.display_name = name
        self._loaded = True
        self.active_requests = 0
        self.unloading = False
        self.model_path = f"models/{name}.gguf"
        self.unload_calls = 0

    @property
    def loaded(self):
        return self._loaded

    def set_load_cancel(self, ev):
        pass

    def unload(self):
        self.unload_calls += 1
        self._loaded = False


class _Refusing:
    """An engine whose backend refuses the model: ``preflight`` and ``load`` both raise."""

    def __init__(self, name, refusal):
        self.display_name = name
        self._loaded = False
        self.active_requests = 0
        self.unloading = False
        self.model_path = f"models/{name}.gguf"
        self._refusal = refusal
        self.load_calls = 0

    @property
    def loaded(self):
        return self._loaded

    def set_load_cancel(self, ev):
        pass

    def preflight(self):
        raise self._refusal

    def load(self):
        self.load_calls += 1
        raise self._refusal

    def unload(self):
        self._loaded = False


@pytest.fixture
def tight_box(monkeypatch):
    """Free VRAM below what the incoming model needs, so loading it must evict the resident."""
    vram = {"free": 3 * 1024 ** 3}
    monkeypatch.setattr("localm.discover.vram_capacity",
                        probe_double(lambda: {"free": vram["free"], "total": 16 * 1024 ** 3}))
    monkeypatch.setattr("localm.discover.gpu_split_shortfall",
                        lambda need, **k: ([], False) if k.get("return_shares_adaptive") else [])
    monkeypatch.setattr("localm.discover.split_device_count", lambda: 1)
    monkeypatch.setattr("localm.vram.wait_for_vram_release",
                        lambda free_fn, before_bytes=None: (0, before_bytes))
    reg = {"resident": {"path": "models/resident.gguf", "source": "local"},
           "incoming": {"path": "models/incoming.gguf", "source": "local"}}
    monkeypatch.setattr("localm.config.load_registry", lambda: reg)
    monkeypatch.setattr("localm.model_manager.get_model_info",
                        lambda n: (f"models/{n}.gguf", "hint"))
    for d in (hs._engines, hs._engines_lru, hs._inference_sems, hs._last_activity_per_model):
        d.clear()
    hs._active_model_name = None
    hs._last_active_model_name = None
    hs._engine = None
    hs._inference_sem = None
    hs._switch_desired = None
    hs._switch_loading = None
    hs._switch_cancel = None
    yield vram
    for d in (hs._engines, hs._engines_lru, hs._inference_sems, hs._last_activity_per_model):
        d.clear()
    hs._active_model_name = None
    hs._last_active_model_name = None


def _seat_resident():
    resident = _Resident("resident")
    hs._engines["resident"] = resident
    hs._engines_lru.append("resident")
    hs._inference_sems["resident"] = hs.InferenceGate()
    hs._active_model_name = "resident"
    return resident


def test_a_refused_switch_evicts_nothing(tight_box):
    resident = _seat_resident()
    refusing = _Refusing("incoming", RuntimeError("'incoming' requires custom code"))

    async def switch():
        return await hs.switch_engine("incoming", lambda n: refusing)

    with pytest.raises(HTTPException) as caught:
        asyncio.run(switch())

    assert caught.value.status_code == 503
    assert "requires custom code" in str(caught.value.detail)
    assert resident.loaded and resident.unload_calls == 0
    assert hs._engines.get("resident") is resident
    assert hs._active_model_name == "resident"
    assert refusing.load_calls == 0
