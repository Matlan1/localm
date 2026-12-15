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


def test_a_refused_switch_cancels_no_other_switch(tight_box):
    import threading
    _seat_resident()
    other = threading.Event()
    hs._switch_desired = "other"
    hs._switch_cancel = other
    hs._switch_loading = "other"
    refusing = _Refusing("incoming", RuntimeError("'incoming' requires custom code"))
    try:
        with pytest.raises(HTTPException):
            asyncio.run(hs.switch_engine("incoming", lambda n: refusing))
        assert not other.is_set()
        assert hs._switch_desired == "other"
    finally:
        hs._switch_cancel = None
        hs._switch_loading = None
        hs._switch_desired = None


class _Passing(_Refusing):
    def __init__(self, name):
        super().__init__(name, None)
        self.preflight_calls = 0

    def preflight(self):
        self.preflight_calls += 1

    def load(self):
        self.load_calls += 1
        self._loaded = True


def test_a_passing_preflight_still_evicts_when_room_is_needed(tight_box):
    resident = _seat_resident()
    incoming = _Passing("incoming")
    result = asyncio.run(hs.switch_engine("incoming", lambda n: incoming))
    assert result["status"] == "loaded"
    assert incoming.preflight_calls == 1 and incoming.load_calls == 1
    assert not resident.loaded and resident.unload_calls == 1


def test_a_loaded_model_is_not_preflighted_again(tight_box):
    incoming = _Passing("incoming")
    incoming._loaded = True
    hs._engines["incoming"] = incoming
    hs._engines_lru.append("incoming")
    hs._inference_sems["incoming"] = hs.InferenceGate()
    hs._active_model_name = "incoming"
    result = asyncio.run(hs.switch_engine("incoming", lambda n: pytest.fail("built a second engine")))
    assert result["status"] == "already_active"
    assert incoming.preflight_calls == 0


def test_a_refusal_is_recorded_as_a_failed_load(tight_box):
    _seat_resident()
    refusing = _Refusing("incoming", RuntimeError("'incoming' requires custom code"))
    hs._routing_latch.clear()
    with pytest.raises(HTTPException):
        asyncio.run(hs.switch_engine("incoming", lambda n: refusing))
    failure = hs._routing_latch.failure("incoming")
    assert failure is not None and "requires custom code" in failure.reason


def test_an_oserror_refusal_is_a_503_too(tight_box):
    resident = _seat_resident()
    refusing = _Refusing("incoming", FileNotFoundError("Split GGUF is incomplete"))
    with pytest.raises(HTTPException) as caught:
        asyncio.run(hs.switch_engine("incoming", lambda n: refusing))
    assert caught.value.status_code == 503
    assert "Split GGUF is incomplete" in str(caught.value.detail)
    assert resident.loaded


def test_the_engine_built_for_preflight_is_the_one_that_loads(tight_box):
    _seat_resident()
    built = []

    def factory(name):
        built.append(name)
        return _Passing(name)

    asyncio.run(hs.switch_engine("incoming", factory))
    assert built == ["incoming"]


def test_a_resident_that_would_now_be_refused_is_kept_as_loaded(tight_box):
    resident = _seat_resident()
    resident.preflight = lambda: (_ for _ in ()).throw(RuntimeError("requires custom code"))

    async def ask():
        return await hs._switch_reload_allowed(asyncio.get_running_loop(), "resident", resident)

    assert asyncio.run(ask()) is False
    assert resident.loaded
