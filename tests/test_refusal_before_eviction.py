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
    result = asyncio.run(hs.switch_engine("incoming", lambda n: incoming, preempt=False))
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


def test_a_resident_whose_preflight_raises_anything_is_kept_as_loaded(tight_box):
    resident = _seat_resident()
    resident.preflight = lambda: (_ for _ in ()).throw(ValueError("unknown backend"))

    async def ask():
        return await hs._switch_reload_allowed(asyncio.get_running_loop(), "resident", resident)

    assert asyncio.run(ask()) is False
    assert resident.loaded


def test_no_await_separates_a_due_check_from_the_detach_that_follows_it():
    import inspect
    lines = inspect.getsource(hs._switch_engine_leased).splitlines()
    detaches = [i for i, line in enumerate(lines) if "_switch_detach_victim(name, resident" in line]
    assert len(detaches) == 3
    for at in detaches:
        start = next(i for i in range(at, -1, -1)
                     if any(f"{due}(" in lines[i] for due in ("_context_grow_due", "_placement_heal_due", "_cards_moved")))
        between = [line for line in lines[start:at] if "await " in line and not line.lstrip().startswith("#")]
        assert between == [], f"an await sits between the due check and the detach at line {at}: {between}"


def test_a_latched_routed_model_is_skipped_before_it_is_preflighted(tight_box):
    from localm.inference.http_server import LoadSkipped
    _seat_resident()
    refusing = _Refusing("incoming", RuntimeError("'incoming' requires custom code"))
    hs._routing_latch.clear()
    hs._routing_latch.record_failure("incoming", "earlier failure", fingerprint=hs._routing_latch.fingerprint("incoming"))
    with pytest.raises(LoadSkipped):
        asyncio.run(hs.switch_engine("incoming", lambda n: refusing, preempt=False,
                                     routed=True, skip_if_latched=True))
    hs._routing_latch.clear()


def test_a_loaded_model_that_would_now_be_refused_is_not_recorded_as_a_failed_load(tight_box):
    from localm.inference import load_notices
    load_notices.reset()
    hs._routing_latch.clear()
    resident = _seat_resident()
    resident.preflight = lambda: (_ for _ in ()).throw(RuntimeError("requires custom code"))

    async def ask():
        return await hs._switch_reload_allowed(asyncio.get_running_loop(), "resident", resident)

    assert asyncio.run(ask()) is False
    assert hs._routing_latch.failure("resident") is None
    assert load_notices._NOTICES == {}


def test_an_engine_built_before_the_load_settings_changed_is_built_again(tight_box):
    built = []

    def factory(name):
        built.append(name)
        return _Passing(name)

    readings = iter(["before", "before", "after", "after", "after", "after"])
    real = hs._routing_latch.fingerprint
    hs._routing_latch.fingerprint = lambda name: next(readings, "after")
    try:
        asyncio.run(hs.switch_engine("incoming", factory))
    finally:
        hs._routing_latch.fingerprint = real
    assert built == ["incoming", "incoming"]


def test_a_registered_model_whose_engine_cannot_be_built_leaves_a_notice(tight_box):
    from localm.inference import load_notices
    load_notices.reset()
    resident = _seat_resident()

    def factory(name):
        raise RuntimeError("no backend can run this folder")

    with pytest.raises(HTTPException) as caught:
        asyncio.run(hs.switch_engine("incoming", factory))
    assert caught.value.status_code == 503
    assert "no backend can run this folder" in caught.value.detail
    assert "no backend can run this folder" in load_notices._NOTICES["incoming"].reason
    assert resident.loaded
    load_notices.reset()


def test_a_folder_model_whose_engine_cannot_be_built_evicts_nothing(tight_box, monkeypatch):
    from localm.inference import load_notices
    load_notices.reset()
    monkeypatch.setattr("localm.model_manager.get_model_info",
                        lambda n: (f"models/{n}", "hint"))
    resident = _seat_resident()
    built = []

    def factory(name):
        built.append(name)
        raise ValueError("Cannot determine backend")

    with pytest.raises(HTTPException) as caught:
        asyncio.run(hs.switch_engine("incoming", factory))
    assert caught.value.status_code == 503
    assert resident.loaded and resident.unload_calls == 0
    assert hs._engines.get("resident") is resident
    assert built == ["incoming"]
    load_notices.reset()


class _NotingRefusing(_Refusing):
    """Refuses in ``preflight`` and keeps the refusal as ``Engine`` does."""

    def preflight(self):
        from localm.inference.engine import Engine
        try:
            raise self._refusal
        except Exception as exc:
            Engine._note_failed_load(self, exc, "")
            raise


class _NotingFailing(_Passing):
    """Passes ``preflight`` and fails in ``load``, keeping the failure as ``Engine`` does."""

    def load(self):
        from localm.inference.engine import Engine
        self.load_calls += 1
        exc = RuntimeError("no memory for it")
        Engine._note_failed_load(self, exc, "")
        raise exc


@pytest.mark.parametrize("routed", [True, False])
def test_a_load_that_fails_is_kept_as_a_notice_unless_capability_routing_made_it(tight_box, routed):
    from localm.inference import load_notices
    load_notices.reset()
    try:
        with pytest.raises(HTTPException):
            asyncio.run(hs.switch_engine(
                "incoming", lambda n: _NotingFailing(n), preempt=False, routed=routed))
        assert ("incoming" in load_notices._NOTICES) is (not routed)
    finally:
        load_notices.reset()


@pytest.mark.parametrize("routed_first", [True, False])
def test_a_routed_and_an_explicit_load_of_one_model_each_keep_their_own_outcome(tight_box, routed_first):
    from localm.inference import load_notices
    from localm.inference.backends.base import ModelRefusedError
    load_notices.reset()
    engine = _NotingRefusing("incoming", ModelRefusedError("no"))
    hs._engines.pop("incoming", None)
    try:
        for routed in ([True, False] if routed_first else [False, True]):
            load_notices.reset()
            with pytest.raises(HTTPException):
                asyncio.run(hs.switch_engine(
                    "incoming", lambda n: engine, preempt=False, routed=routed))
            assert ("incoming" in load_notices._NOTICES) is (not routed)
    finally:
        load_notices.reset()


def test_a_refusal_of_a_capability_routed_load_leaves_no_notice_and_an_explicit_one_does(tight_box):
    from localm.inference import load_notices
    from localm.inference.backends.base import ModelRefusedError
    load_notices.reset()
    try:
        _seat_resident()
        with pytest.raises(HTTPException):
            asyncio.run(hs.switch_engine(
                "incoming", lambda n: _NotingRefusing(n, ModelRefusedError("no")),
                preempt=False, routed=True))
        assert load_notices._NOTICES == {}
        with pytest.raises(HTTPException):
            asyncio.run(hs.switch_engine(
                "incoming", lambda n: _NotingRefusing(n, ModelRefusedError("no"))))
        assert "incoming" in load_notices._NOTICES
    finally:
        load_notices.reset()


def test_a_registered_model_whose_files_are_missing_is_kept_as_a_notice_and_evicts_nothing(
        tight_box, monkeypatch):
    from localm.inference import load_notices
    load_notices.reset()
    resident = _seat_resident()
    monkeypatch.setattr("localm.model_manager.get_model_info",
                        lambda n: None if n == "incoming" else (f"models/{n}.gguf", "hint"))

    with pytest.raises(HTTPException) as caught:
        asyncio.run(hs.switch_engine("incoming", lambda n: _Passing(n)))
    assert caught.value.status_code == 404
    assert "Model files not found: incoming" in load_notices._NOTICES["incoming"].reason
    assert resident.loaded and resident.unload_calls == 0
    load_notices.loaded("resident")
    assert "incoming" in load_notices._NOTICES, "another model loading fixes no missing file"
    load_notices.reset()


def test_the_load_budget_refuses_a_registered_model_whose_files_are_gone(monkeypatch):
    monkeypatch.setattr("localm.config.load_registry", lambda: {"gone": {}})
    monkeypatch.setattr("localm.model_manager.get_model_info", lambda name: None)
    with pytest.raises(hs.SwitchRefused) as caught:
        hs._switch_load_budget("gone")
    assert caught.value.status_code == 404
    assert caught.value.momentary is False


def test_a_registered_model_whose_files_are_missing_claims_nothing_before_it_is_refused(
        tight_box, monkeypatch):
    import threading
    from localm.inference import load_notices
    load_notices.reset()
    _seat_resident()
    monkeypatch.setattr("localm.model_manager.get_model_info",
                        lambda n: None if n == "incoming" else (f"models/{n}.gguf", "hint"))
    other_load = threading.Event()
    hs._switch_cancel, hs._switch_loading, hs._switch_desired = other_load, "resident", "resident"
    media_stops, lease_takes = [], []

    async def stop_media(loop, name):
        media_stops.append(name)
        return False, []

    async def take(self, loop, *, timeout=None):
        lease_takes.append(self.name)

    monkeypatch.setattr(hs, "_stop_idle_media_for", stop_media)
    monkeypatch.setattr(hs._SwitchLease, "take", take)
    try:
        with pytest.raises(HTTPException) as caught:
            asyncio.run(hs.switch_engine("incoming", lambda n: _Passing(n)))
        assert caught.value.status_code == 404
        assert not other_load.is_set()
        assert hs._switch_desired == "resident"
        assert media_stops == [] and lease_takes == []
        assert "incoming" in load_notices._NOTICES
    finally:
        hs._switch_cancel = hs._switch_loading = hs._switch_desired = None
        load_notices.reset()


def test_a_capability_routed_switch_with_missing_files_leaves_no_notice(tight_box, monkeypatch):
    from localm.inference import load_notices
    load_notices.reset()
    _seat_resident()
    monkeypatch.setattr("localm.model_manager.get_model_info",
                        lambda n: None if n == "incoming" else (f"models/{n}.gguf", "hint"))
    with pytest.raises(HTTPException):
        asyncio.run(hs.switch_engine("incoming", lambda n: _Passing(n), preempt=False, routed=True))
    assert load_notices._NOTICES == {}


def test_a_name_that_is_not_registered_leaves_no_notice(tight_box, monkeypatch):
    from localm.inference import load_notices
    load_notices.reset()
    _seat_resident()
    monkeypatch.setattr("localm.model_manager.get_model_info",
                        lambda n: None if n == "typo" else (f"models/{n}.gguf", "hint"))
    with pytest.raises(HTTPException) as caught:
        asyncio.run(hs.switch_engine("typo", lambda n: _Passing(n)))
    assert caught.value.status_code == 404
    assert load_notices._NOTICES == {}


class _SlowPreflight(_Passing):
    """An engine whose ``preflight`` returns only once ``release`` is set."""

    def __init__(self, name):
        super().__init__(name)
        import threading
        self.checking = threading.Event()
        self.release = threading.Event()

    def preflight(self):
        self.checking.set()
        assert self.release.wait(10)


async def _pick_while_an_older_one_is_checked(older, factory, newer_name, older_name):
    """Pick *older_name*, pick *newer_name* while *older* is still in its preflight,
    then let that preflight end. Returns ``(older result, newer result or error)``."""
    first = asyncio.create_task(hs.switch_engine(older_name, factory))
    assert await asyncio.get_running_loop().run_in_executor(None, older.checking.wait, 10)
    try:
        newer = await hs.switch_engine(newer_name, factory)
    except HTTPException as exc:
        newer = exc
    finally:
        older.release.set()
    return await first, newer


def test_an_older_slow_pick_does_not_override_a_newer_one(tight_box):
    tight_box["free"] = 14 * 1024 ** 3
    engines = {"older": _SlowPreflight("older"), "newer": _Passing("newer")}

    result, newer = asyncio.run(_pick_while_an_older_one_is_checked(
        engines["older"], engines.__getitem__, "newer", "older"))

    assert newer["status"] == "loaded"
    assert result == {"status": "superseded", "model": "older", "by": "newer"}
    assert hs._active_model_name == "newer" and engines["older"].load_calls == 0


def test_a_refused_newer_pick_leaves_the_older_one_to_load(tight_box):
    tight_box["free"] = 14 * 1024 ** 3
    engines = {"older": _SlowPreflight("older"),
               "newer": _Refusing("newer", RuntimeError("'newer' requires custom code"))}

    result, newer = asyncio.run(_pick_while_an_older_one_is_checked(
        engines["older"], engines.__getitem__, "newer", "older"))

    assert newer.status_code == 503
    assert result["status"] == "loaded" and hs._active_model_name == "older"


def test_two_picks_of_one_model_are_both_answered(tight_box):
    tight_box["free"] = 14 * 1024 ** 3
    older = _SlowPreflight("same")
    built = [older, _Passing("same")]

    result, newer = asyncio.run(_pick_while_an_older_one_is_checked(
        older, lambda name: built.pop(0), "same", "same"))

    assert newer["status"] == "loaded"
    assert result["status"] == "already_active"
