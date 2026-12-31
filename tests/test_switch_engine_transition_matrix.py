# SPDX-License-Identifier: AGPL-3.0-or-later
"""Characterization of http_server.switch_engine() as a transition matrix.

Every row drives switch_engine() from one starting state (who is resident,
what the VRAM probe reports, how the split and residency knobs are set) and
pins what a caller and the rest of the server can observe afterwards:

  - the returned dict, or the HTTPException status and its exact detail text;
  - the live registries (_engines, _engines_lru, _inference_sems) and the
    active-model pointers (_active_model_name, _last_active_model_name,
    _engine, _inference_sem);
  - which fake engines were built, loaded, unloaded or signalled to cancel,
    and how many VRAM probes the transition took.

The rows are grouped by transition: already active, load success (with and
without eviction), superseded, cancelled, missing model files, VRAM that
cannot be measured, an inconclusive probe (retry, refuse, restart, recover),
pinned and busy victims, the unload race, load errors, and the static vs
adaptive multi-GPU split handling.

Patched boundaries: localm.discover.vram_capacity and gpu_split_shortfall,
the registry and config readers, residency.cancel_all, the embedder's
loaded_dim, the shared models' resident_vram_hold and
localm.vram.wait_for_vram_release.
"""

import asyncio
import dataclasses
import re
import threading
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from localm.discover import GPU_PROBE_OK, GPU_PROBE_TIMEOUT
from localm.inference import http_server as hs
from localm.inference import residency
from tests.conftest import probe_double
from tests.test_eviction_victim_race import GatedEngine, _RacyVictim, _wait_entered
from tests.test_gpu_load_placement_reporting import _FakeEngine as PlacementEngine
from tests.test_gpu_registry import _UnfittableEngine
from tests.test_model_switch_preempt import FakeEngine as GateableLoadEngine
from tests.test_model_switch_preempt import _AlwaysCancelsEngine, _await_started
from tests.test_vram_eviction_safety import _FakeHangAlarm, _knobs

MB = 1024 ** 2
GB = 1024 ** 3

# The registered fake paths do not exist on disk, so every load is sized at
# residency's unknown-footprint default. NEED is the whole-model estimate
# switch_engine demands; a resident fake model occupies exactly that much in
# the simulated device below. At the default 10 GB total, one model fits
# (10 GB free >= NEED + headroom) and a second one does not.
NEED = residency.required_vram_bytes(residency.UNKNOWN_FOOTPRINT_BYTES)
HEADROOM = residency.DEFAULT_HEADROOM_BYTES


@pytest.fixture(autouse=True)
def _fresh_switch_state(monkeypatch):
    """Every row starts from an empty server and leaves one behind."""
    def _clear():
        for d in (hs._engines, hs._engines_lru, hs._inference_sems,
                  hs._last_activity_per_model, hs._evicting_names):
            d.clear()

    _clear()
    for name, value in (("_active_model_name", None),
                        ("_last_active_model_name", None),
                        ("_engine", None),
                        ("_inference_sem", None),
                        ("_switch_desired", None),
                        ("_switch_loading", None),
                        ("_switch_cancel", None),
                        ("_hang_alarm_instance", None),
                        ("_gpu_coord", None),
                        ("_engine_factory", hs._engine_factory),
                        ("_INCONCLUSIVE_LOAD_RETRY_DELAY", 0),
                        ("_BUSY_VICTIM_IDLE_WAIT_S", 0.2),
                        ("_VICTIM_RELEASE_EXTRA_WAIT_S", 0)):
        monkeypatch.setattr(hs, name, value)
    yield
    _clear()


def _install(monkeypatch, engines, *, total=10 * GB, measurable=True,
             statuses=(GPU_PROBE_OK,), reading=None, registered=None,
             suffix=".gguf", shortfall=(), adaptive=False, on_cancel=None):
    """Wire switch_engine's collaborators to a simulated box.

    *engines* maps a model name to the fake engine the factory hands out for
    it. *registered* names the registry entries (default: every engine; pass
    () for the empty-registry startup). The device reports *total* bytes and,
    when *measurable*, free = total minus NEED per loaded fake engine (or
    whatever *reading* returns). *statuses* is the probe status per probe,
    the last one repeating. *shortfall* (a list, or a callable returning one)
    and *adaptive* are the configured split's per-device answer.

    Returns a namespace recording what happened: ``built`` (factory calls),
    ``probes`` (VRAM probes taken), ``release_waits`` ((before, after) free
    readings of each post-eviction wait), ``shortfall_calls`` and
    ``cancelled`` (models whose generations were signalled to stop)."""
    env = SimpleNamespace(built=[], probes=0, release_waits=[],
                          shortfall_calls=0, cancelled=[])

    names = list(engines) if registered is None else list(registered)
    registry = {n: {"path": f"models/{n}{suffix}", "source": "local"} for n in names}
    monkeypatch.setattr("localm.config.load_registry", lambda: registry)
    monkeypatch.setattr(
        "localm.model_manager.get_model_info",
        lambda name: (f"models/{name}{suffix}", "hint") if name in registry else None)

    def _default_reading():
        info = {"total": total}
        if measurable:
            loaded = sum(1 for e in engines.values() if e.loaded)
            info["free"] = total - loaded * NEED
        return info

    read = reading or _default_reading

    def _probe(*args, **kwargs):
        if kwargs.get("return_status"):
            env.probes += 1
            status = statuses[min(env.probes, len(statuses)) - 1]
            return probe_double(read, status=status)(*args, **kwargs)
        return read()

    monkeypatch.setattr("localm.discover.vram_capacity", _probe)

    def _split(vram_required, *args, **kwargs):
        env.shortfall_calls += 1
        found = list(shortfall() if callable(shortfall) else shortfall)
        return (found, adaptive) if kwargs.get("return_shares_adaptive") else found

    monkeypatch.setattr("localm.discover.gpu_split_shortfall", _split)

    def _wait_for_release(read_free, *, before_bytes, **kwargs):
        after = read_free()
        env.release_waits.append((before_bytes, after))
        return True, after

    monkeypatch.setattr("localm.vram.wait_for_vram_release", _wait_for_release)
    monkeypatch.setattr("localm.inference.embedder.loaded_dim", lambda: None)
    for module in ("embedder", "reranker", "speech"):
        monkeypatch.setattr(f"localm.inference.{module}.resident_vram_hold",
                            lambda: (False, None))

    real_cancel_all = residency.cancel_all

    def _cancel_all(name):
        env.cancelled.append(name)
        if on_cancel is not None:
            on_cancel(name)
        return real_cancel_all(name)

    monkeypatch.setattr(residency, "cancel_all", _cancel_all)

    def _factory(name):
        env.built.append(name)
        return engines[name]

    env.factory = _factory
    return env


def _seat(name, engine, *, active=False, busy=0):
    """Make *engine* resident exactly as a completed earlier load leaves it."""
    engine._loaded = True
    if busy:
        engine.active_requests = busy
    hs._engines[name] = engine
    hs._engines_lru.append(name)
    sem = hs._inference_sems.setdefault(name, asyncio.Semaphore(1))
    if active:
        hs._active_model_name = name
        hs._engine = engine
        hs._inference_sem = sem


def _registered_anywhere(name):
    """Which live registries or active pointers still name *name*."""
    return {where for where, hit in (
        ("engines", name in hs._engines),
        ("lru", name in hs._engines_lru),
        ("sems", name in hs._inference_sems),
        ("active", hs._active_model_name == name),
    ) if hit}


def _inconclusive_refusal(name, attempts):
    return re.compile(
        rf"Cannot load '{re.escape(name)}': tried measuring free VRAM {attempts} "
        r"times over about \d+s without a conclusive reading, could not free "
        r"anything, and automatic recovery is unavailable\. Please file a bug "
        r"report if this keeps happening\.")


def _estimate_confirm(name, free_bytes, unloaded=(), *, shared=False, peers=False,
                      needed=NEED + HEADROOM):
    """The degraded-load confirmation for *name* sized at the whole-model
    estimate (*needed*), the fake engines having no backend sizing."""
    from localm.inference import switch_admission as sa
    budget = sa.LoadBudget(name=name, vram_required=needed - HEADROOM, headroom=HEADROOM,
                           resident_cap=None, pinned=frozenset(), check_split_fit=True)
    return sa.degraded_load_confirm(name, budget, free_bytes, list(unloaded),
                                    shared=shared, peers=peers)


# --------------------------------------------------------------------------- #
#  Already active                                                             #
# --------------------------------------------------------------------------- #

class TestAlreadyActive:
    def test_resident_model_is_reactivated_without_probing_or_loading(self, monkeypatch):
        placement = {"gpu_layers_offloaded": 20, "gpu_layers_total": 32,
                     "degraded": True}
        a = PlacementEngine("model-a", gpu_placement=placement)
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a)
        _seat("model-b", b, active=True)
        hs._last_active_model_name = "model-gone"
        seen = []

        res = asyncio.run(hs.switch_engine("model-a", env.factory, on_active=seen.append))

        assert res == {"status": "already_active", "model": "model-a", **placement}
        assert env.built == [] and env.probes == 0
        assert hs._engines_lru == ["model-b", "model-a"], "touched to most recent"
        assert hs._active_model_name == "model-a"
        assert hs._last_active_model_name is None
        assert hs._engine is a
        assert hs._inference_sem is hs._inference_sems["model-a"]
        assert seen == ["model-a"]
        assert b.loaded and b.unload_calls == 0

    def test_non_activating_call_leaves_the_active_model_alone(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a)
        _seat("model-b", b, active=True)
        seen = []

        res = asyncio.run(hs.switch_engine("model-a", env.factory, activate=False,
                                           on_active=seen.append))

        assert res == {"status": "already_active", "model": "model-a"}
        assert hs._engines_lru == ["model-b", "model-a"]
        assert hs._active_model_name == "model-b" and hs._engine is b
        assert seen == []

    def test_a_registered_engine_mid_unload_is_reloaded_not_reported_active(
            self, monkeypatch):
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a}, total=20 * GB)
        _seat("model-a", a)
        a.unloading = True

        res = asyncio.run(hs.switch_engine("model-a", env.factory, preempt=False))

        assert res == {"status": "loaded", "model": "model-a"}
        assert env.built == [], "the registered engine object is reused"
        assert env.probes == 1
        assert hs._engines["model-a"] is a


# --------------------------------------------------------------------------- #
#  Load success                                                               #
# --------------------------------------------------------------------------- #

class TestLoadSuccess:
    def test_fresh_load_that_fits_registers_and_activates(self, monkeypatch):
        placement = {"gpu_layers_offloaded": 32, "gpu_layers_total": 32,
                     "degraded": False}
        a = PlacementEngine("model-a", gpu_placement=placement)
        env = _install(monkeypatch, {"model-a": a})
        seen = []

        res = asyncio.run(hs.switch_engine("model-a", env.factory, on_active=seen.append))

        assert res == {"status": "loaded", "model": "model-a", **placement}
        assert env.built == ["model-a"] and env.probes == 1
        assert hs._engines == {"model-a": a} and a.loaded
        assert hs._engines_lru == ["model-a"]
        assert hs._active_model_name == "model-a" and hs._engine is a
        assert hs._inference_sem is hs._inference_sems["model-a"]
        assert "model-a" in hs._last_activity_per_model
        assert seen == ["model-a"]
        assert env.release_waits == []
        assert hs._switch_desired == "model-a"
        assert hs._switch_cancel is None and hs._switch_loading is None

    def test_fresh_load_without_placement_reports_no_placement_keys(self, monkeypatch):
        a = PlacementEngine("model-a", gpu_placement=None)
        env = _install(monkeypatch, {"model-a": a})

        res = asyncio.run(hs.switch_engine("model-a", env.factory, preempt=False))

        assert res == {"status": "loaded", "model": "model-a"}

    def test_empty_registry_loads_with_no_vram_gate_at_all(self, monkeypatch):
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a}, registered=(),
                       statuses=(GPU_PROBE_TIMEOUT,))

        res = asyncio.run(hs.switch_engine("model-a", env.factory))

        assert res == {"status": "loaded", "model": "model-a"}
        assert env.probes == 0 and env.shortfall_calls == 0
        assert hs._engines == {"model-a": a} and a.loaded

    def test_non_activating_load_keeps_the_current_active_model(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=20 * GB)
        _seat("model-b", b, active=True)
        seen = []

        res = asyncio.run(hs.switch_engine("model-a", env.factory, preempt=False,
                                           activate=False, on_active=seen.append))

        assert res == {"status": "loaded", "model": "model-a"}
        assert hs._engines_lru == ["model-b", "model-a"]
        assert hs._active_model_name == "model-b" and hs._engine is b
        assert seen == []

    def test_non_activating_load_still_activates_when_nothing_else_would_answer(
            self, monkeypatch):
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a})
        seen = []

        res = asyncio.run(hs.switch_engine("model-a", env.factory, preempt=False,
                                           activate=False, on_active=seen.append))

        assert res == {"status": "loaded", "model": "model-a"}
        assert hs._active_model_name == "model-a" and hs._engine is a
        assert seen == ["model-a"]

    def test_idle_victim_is_detached_from_live_registries_before_its_native_unload(
            self, monkeypatch):
        a = GatedEngine("model-a", gate=True)
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True)
        free_before = 10 * GB - NEED

        async def scenario():
            task = asyncio.create_task(hs.switch_engine("model-b", env.factory))
            try:
                await _wait_entered(a)
                during = {
                    "registered": _registered_anywhere("model-a"),
                    "engine_pointer_cleared": hs._engine is None,
                    "sem_pointer_cleared": hs._inference_sem is None,
                    "flagged_unloading": a.unloading,
                    "still_natively_loaded": a.loaded,
                }
            finally:
                a.release.set()
            return during, await task

        during, res = asyncio.run(scenario())

        assert during == {"registered": set(), "engine_pointer_cleared": True,
                          "sem_pointer_cleared": True, "flagged_unloading": True,
                          "still_natively_loaded": True}
        assert res == {"status": "loaded", "model": "model-b"}
        assert a.unload_calls == 1 and not a.loaded
        assert hs._engines == {"model-b": b} and hs._engines_lru == ["model-b"]
        assert hs._active_model_name == "model-b" and hs._engine is b
        assert env.probes == 2
        assert env.release_waits == [(free_before, 10 * GB)], (
            "the release wait starts from the pre-eviction reading, after the free")

    def test_evicting_the_active_model_for_a_non_activating_load_remembers_it(
            self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False,
                                           activate=False))

        assert res == {"status": "loaded", "model": "model-b"}
        assert _registered_anywhere("model-a") == set()
        assert hs._active_model_name is None and hs._engine is None
        assert hs._last_active_model_name == "model-a"
        assert hs._engines == {"model-b": b}

    def test_resident_cap_evicts_an_idle_model_even_though_vram_fits(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=20 * GB)
        _knobs(monkeypatch, max_resident_models=1)
        _seat("model-a", a)

        res = asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        assert res == {"status": "loaded", "model": "model-b"}
        assert a.unload_calls == 1 and _registered_anywhere("model-a") == set()
        assert hs._engines == {"model-b": b}


# --------------------------------------------------------------------------- #
#  Superseded                                                                 #
# --------------------------------------------------------------------------- #

class TestSuperseded:
    def test_newer_switch_aborts_the_in_flight_load(self, monkeypatch):
        never = threading.Event()
        ready = threading.Event()
        ready.set()
        a = GateableLoadEngine("model-a", load_gate=never)
        b = GateableLoadEngine("model-b", load_gate=ready)
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=20 * GB)

        async def scenario():
            ta = asyncio.create_task(hs.switch_engine("model-a", env.factory))
            await _await_started(a)
            tb = asyncio.create_task(hs.switch_engine("model-b", env.factory))
            return await asyncio.gather(ta, tb)

        res_a, res_b = asyncio.run(scenario())

        assert res_a == {"status": "superseded", "model": "model-a", "by": "model-b"}
        assert res_b == {"status": "loaded", "model": "model-b"}
        assert not a.loaded and "model-a" not in hs._engines
        assert hs._engines_lru == ["model-b"]
        assert hs._active_model_name == "model-b" and hs._engine is b
        assert hs._switch_desired == "model-b"
        assert hs._switch_cancel is None and hs._switch_loading is None

    def test_queued_switch_overtaken_before_its_turn_does_no_work(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=20 * GB)
        # An earlier load of model-a still holds that model's slot.
        slot = asyncio.Semaphore(1)
        hs._inference_sems["model-a"] = slot

        async def scenario():
            await slot.acquire()
            ta = asyncio.create_task(hs.switch_engine("model-a", env.factory))
            while hs._switch_desired != "model-a":
                await asyncio.sleep(0)
            res_b = await hs.switch_engine("model-b", env.factory)
            probes_before_turn = env.probes
            slot.release()
            return await ta, res_b, probes_before_turn

        res_a, res_b, probes_before_turn = asyncio.run(scenario())

        assert res_a == {"status": "superseded", "model": "model-a", "by": "model-b"}
        assert res_b == {"status": "loaded", "model": "model-b"}
        assert env.probes == probes_before_turn, "no probe once overtaken"
        assert env.built == ["model-a", "model-b"], "model-a's engine is built once, for its preflight"
        assert not a.loaded and "model-a" not in hs._engines
        assert hs._active_model_name == "model-b"


# --------------------------------------------------------------------------- #
#  Cancelled                                                                  #
# --------------------------------------------------------------------------- #

class TestCancelled:
    @pytest.mark.parametrize("preempt", [False, True])
    def test_cancellation_not_caused_by_a_newer_switch_reports_its_reason(
            self, monkeypatch, preempt):
        reason = "the model was unloaded while it was still loading"
        a = _AlwaysCancelsEngine("model-a", reason)
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=20 * GB)
        _seat("model-b", b, active=True)

        res = asyncio.run(hs.switch_engine("model-a", env.factory, preempt=preempt))

        assert res == {"status": "cancelled", "model": "model-a", "reason": reason}
        assert "model-a" not in hs._engines and hs._engines_lru == ["model-b"]
        assert hs._active_model_name == "model-b" and hs._engine is b
        assert hs._switch_cancel is None and hs._switch_loading is None


# --------------------------------------------------------------------------- #
#  Missing model files                                                        #
# --------------------------------------------------------------------------- #

class TestMissingModelFiles:
    def test_registered_registry_without_the_models_files_is_a_404(self, monkeypatch):
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a})
        _seat("model-a", a, active=True)

        with pytest.raises(HTTPException) as ei:
            asyncio.run(hs.switch_engine("ghost", env.factory))

        assert ei.value.status_code == 404
        assert ei.value.detail == "Model files not found: ghost"
        assert env.built == [] and env.probes == 0
        assert hs._engines == {"model-a": a} and hs._engines_lru == ["model-a"]
        assert hs._active_model_name == "model-a" and a.unload_calls == 0


# --------------------------------------------------------------------------- #
#  VRAM that cannot be measured (probe OK, no free figure)                    #
# --------------------------------------------------------------------------- #

class TestCannotMeasure:
    def test_idle_residents_are_evicted_then_the_load_goes_ahead_best_effort(
            self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, measurable=False)
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == {"status": "loaded", "model": "model-b"}
        assert a.unload_calls == 1 and _registered_anywhere("model-a") == set()
        assert hs._engines == {"model-b": b}
        assert env.release_waits == [], "nothing measurable to wait on"
        assert env.probes == 2

    def test_a_busy_resident_is_left_alone_even_for_an_explicit_switch(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, measurable=False)
        _seat("model-a", a, busy=1)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == {"status": "loaded", "model": "model-b"}
        assert env.cancelled == []
        assert hs._engines == {"model-a": a, "model-b": b}
        assert a.loaded and a.unload_calls == 0 and a.active_requests == 1


# --------------------------------------------------------------------------- #
#  Inconclusive probe                                                         #
# --------------------------------------------------------------------------- #

class TestInconclusiveProbe:
    @pytest.mark.parametrize("measurable", [False, True],
                             ids=["no-reading", "stale-high-reading"])
    def test_refuses_after_the_automatic_retries(self, monkeypatch, measurable):
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a}, total=16 * GB,
                       measurable=measurable, statuses=(GPU_PROBE_TIMEOUT,))
        attempts = hs._INCONCLUSIVE_LOAD_RETRIES + 1

        with pytest.raises(HTTPException) as ei:
            asyncio.run(hs.switch_engine("model-a", env.factory))

        assert ei.value.status_code == 503
        assert _inconclusive_refusal("model-a", attempts).fullmatch(ei.value.detail), (
            ei.value.detail)
        assert env.probes == attempts
        assert env.built == ["model-a"] and not a.loaded and hs._engines == {}

    def test_a_probe_that_clears_within_the_retries_loads(self, monkeypatch):
        a = GatedEngine("model-a")
        retries = hs._INCONCLUSIVE_LOAD_RETRIES
        env = _install(monkeypatch, {"model-a": a},
                       statuses=(GPU_PROBE_TIMEOUT,) * retries + (GPU_PROBE_OK,))

        res = asyncio.run(hs.switch_engine("model-a", env.factory))

        assert res == {"status": "loaded", "model": "model-a"}
        assert env.probes == retries + 1
        assert hs._engines == {"model-a": a}

    def test_idle_residents_are_evicted_before_the_refusal(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b},
                       measurable=False, statuses=(GPU_PROBE_TIMEOUT,))
        _seat("model-a", a, active=True)
        attempts = hs._INCONCLUSIVE_LOAD_RETRIES + 1

        with pytest.raises(HTTPException) as ei:
            asyncio.run(hs.switch_engine("model-b", env.factory))

        assert ei.value.status_code == 503
        assert _inconclusive_refusal("model-b", attempts).fullmatch(ei.value.detail), (
            ei.value.detail)
        assert a.unload_calls == 1 and _registered_anywhere("model-a") == set()
        assert env.probes == attempts + 1, "the eviction pass is not a retry"
        assert hs._engines == {} and not b.loaded

    def test_a_busy_resident_is_never_cancelled_on_an_inconclusive_probe(
            self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b},
                       measurable=False, statuses=(GPU_PROBE_TIMEOUT,))
        _seat("model-a", a, busy=1)

        with pytest.raises(HTTPException) as ei:
            asyncio.run(hs.switch_engine("model-b", env.factory, force=True))

        assert ei.value.status_code == 503
        assert env.cancelled == []
        assert hs._engines == {"model-a": a} and a.loaded and a.unload_calls == 0

    def test_exhausted_retries_escalate_to_the_self_restart(self, monkeypatch):
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a}, statuses=(GPU_PROBE_TIMEOUT,))
        alarm = _FakeHangAlarm(will_restart=True)
        monkeypatch.setattr(hs, "_hang_alarm_instance", alarm)
        attempts = hs._INCONCLUSIVE_LOAD_RETRIES + 1

        with pytest.raises(HTTPException) as ei:
            asyncio.run(hs.switch_engine("model-a", env.factory))

        assert ei.value.status_code == 503
        assert ei.value.detail == (
            "Cannot load 'model-a' right now: the server detected a stuck GPU "
            "check and is restarting automatically. This page will reconnect "
            "once it comes back up.")
        assert alarm.calls == [
            f"GPU probe still inconclusive after {attempts} attempts loading 'model-a'"]
        assert hs._engines == {}

    def test_a_declined_self_restart_falls_back_to_the_plain_refusal(self, monkeypatch):
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a}, statuses=(GPU_PROBE_TIMEOUT,))
        alarm = _FakeHangAlarm(will_restart=False)
        monkeypatch.setattr(hs, "_hang_alarm_instance", alarm)
        attempts = hs._INCONCLUSIVE_LOAD_RETRIES + 1

        with pytest.raises(HTTPException) as ei:
            asyncio.run(hs.switch_engine("model-a", env.factory))

        assert ei.value.status_code == 503
        assert _inconclusive_refusal("model-a", attempts).fullmatch(ei.value.detail), (
            ei.value.detail)
        assert len(alarm.calls) == 1


# --------------------------------------------------------------------------- #
#  Pinned victim                                                              #
# --------------------------------------------------------------------------- #

class TestPinnedVictim:
    def test_api_routed_load_defers_to_the_backend_and_keeps_the_pin(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _knobs(monkeypatch, pinned_models=["model-a"])
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        assert res == {"status": "loaded", "model": "model-b"}
        assert hs._engines == {"model-a": a, "model-b": b}
        assert a.loaded and a.unload_calls == 0
        assert env.cancelled == []

    def test_explicit_switch_asks_before_a_degraded_load(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _knobs(monkeypatch, pinned_models=["model-a"])
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == _estimate_confirm("model-b", 10 * GB - NEED)
        assert env.built == ["model-b"] and env.cancelled == []
        assert hs._engines == {"model-a": a} and a.unload_calls == 0
        assert hs._active_model_name == "model-a"

    def test_force_loads_without_ever_touching_the_pinned_model(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _knobs(monkeypatch, pinned_models=["model-a"])
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory, force=True))

        assert res == {"status": "loaded", "model": "model-b"}
        assert env.cancelled == []
        assert hs._engines == {"model-a": a, "model-b": b}
        assert a.loaded and a.unload_calls == 0
        assert hs._active_model_name == "model-b"

    def test_an_unmeetable_cap_loads_over_it_instead_of_evicting_the_pin(
            self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=20 * GB)
        _knobs(monkeypatch, max_resident_models=1, pinned_models=["model-a"])
        _seat("model-a", a)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == {"status": "loaded", "model": "model-b"}
        assert hs._engines == {"model-a": a, "model-b": b}
        assert a.unload_calls == 0 and env.cancelled == []


# --------------------------------------------------------------------------- #
#  Busy victim                                                                #
# --------------------------------------------------------------------------- #

class TestBusyVictim:
    def test_api_routed_load_never_cancels_a_busy_model(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True, busy=1)

        res = asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        assert res == {"status": "loaded", "model": "model-b"}
        assert env.cancelled == []
        assert hs._engines == {"model-a": a, "model-b": b}
        assert a.loaded and a.unload_calls == 0 and a.active_requests == 1

    def test_explicit_switch_asks_when_the_busy_model_does_not_stop(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True, busy=1)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == {"status": "confirm_required", "model": "model-b",
                       "detail": "loading 'model-b' needs to free 'model-a', "
                                 "which is 1 other active request; loading it "
                                 "anyway stops 'model-a' and cuts off the reply "
                                 "it is writing"}
        assert env.cancelled == [], "its generation was left running"
        assert a.active_requests == 1
        assert env.built == ["model-b"]
        assert hs._engines == {"model-a": a} and hs._engines_lru == ["model-a"]
        assert a.loaded and a.unload_calls == 0 and a.unloading is False
        assert hs._active_model_name == "model-a"

    def test_explicit_switch_evicts_a_busy_model_that_finishes_during_the_wait(
            self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True, busy=1)

        def _reply_finishes():
            a.active_requests = 0

        _flip_once_the_wait_starts(monkeypatch, _reply_finishes)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == {"status": "loaded", "model": "model-b"}
        assert env.cancelled == []
        assert a.unload_calls == 1 and _registered_anywhere("model-a") == set()
        assert hs._engines == {"model-b": b} and hs._active_model_name == "model-b"

    def test_explicit_switch_never_cancels_a_busy_model_before_asking(
            self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True, busy=1)
        reply = residency.GenerationCancel()
        residency.register_cancel("model-a", reply)
        real_wait = hs._wait_for_pin_clear
        cancelled_during_wait = []

        async def _short_wait(engine, **kwargs):
            cancelled_during_wait.append(reply.is_set())
            return await real_wait(engine, timeout=0.05, poll_interval=0.01)

        monkeypatch.setattr(hs, "_wait_for_pin_clear", _short_wait)
        try:
            asked = asyncio.run(hs.switch_engine("model-b", env.factory))

            assert asked["status"] == "confirm_required"
            assert cancelled_during_wait == [False]
            assert not reply.is_set(), "the busy model's reply was cut before asking"
            assert env.cancelled == []
            assert hs._engines == {"model-a": a} and a.loaded and a.unload_calls == 0
            assert hs._active_model_name == "model-a" and a.active_requests == 1

            forced = asyncio.run(hs.switch_engine("model-b", env.factory, force=True))

            assert forced == {"status": "loaded", "model": "model-b"}
            assert reply.is_set(), "force stops the busy model's reply"
            assert reply.by_server
            assert env.cancelled == ["model-a"]
            assert a.unload_calls == 1 and _registered_anywhere("model-a") == set()
        finally:
            residency.unregister_cancel("model-a", reply)

    def test_force_evicts_a_busy_model_that_never_stops(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True, busy=1)

        res = asyncio.run(hs.switch_engine("model-b", env.factory, force=True))

        assert res == {"status": "loaded", "model": "model-b"}
        assert env.cancelled == ["model-a"]
        assert a.unload_calls == 1 and a.unloading is True
        assert _registered_anywhere("model-a") == set()
        assert hs._engines == {"model-b": b} and hs._active_model_name == "model-b"


# --------------------------------------------------------------------------- #
#  Unload race                                                                #
# --------------------------------------------------------------------------- #

class TestUnloadRace:
    def test_reloading_a_victim_during_its_native_free_is_refused(self, monkeypatch):
        a = GatedEngine("model-a", gate=True)
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a)

        async def scenario():
            tb = asyncio.create_task(
                hs.switch_engine("model-b", env.factory, preempt=False))
            try:
                await _wait_entered(a)
                try:
                    await hs.switch_engine("model-a", env.factory, preempt=False)
                except HTTPException as e:
                    refused = e
                else:
                    refused = None
            finally:
                a.release.set()
            return refused, await tb

        refused, res_b = asyncio.run(scenario())

        assert refused is not None, "a reload raced the still-running native free"
        assert refused.status_code == 503
        assert refused.detail == ("'model-a' is currently being freed by another "
                                  "request; retry shortly.")
        assert res_b == {"status": "loaded", "model": "model-b"}
        assert env.built == ["model-b", "model-a"]
        assert a.unload_calls == 1 and not a.loaded

        # Once the free lands the name is loadable again.
        again = asyncio.run(hs.switch_engine("model-a", env.factory, preempt=False))
        assert again == {"status": "loaded", "model": "model-a"}

    def test_victim_removed_by_a_concurrent_remover_mid_unload(self, monkeypatch):
        vram = {"free": 3 * GB}
        victim = _RacyVictim("victim", vram)
        incoming = GatedEngine("incoming")
        env = _install(monkeypatch, {"victim": victim, "incoming": incoming},
                       reading=lambda: {"total": 16 * GB, "free": vram["free"]})
        _seat("victim", victim, active=True)

        res = asyncio.run(hs.switch_engine("incoming", env.factory, preempt=False))

        assert res == {"status": "loaded", "model": "incoming"}
        assert _registered_anywhere("victim") == set()
        assert hs._engines == {"incoming": incoming}
        assert hs._active_model_name == "incoming"

    def test_a_failing_native_free_propagates_and_does_not_strand_the_name(
            self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True)

        def _free_fails():
            raise RuntimeError("native free failed")

        a.unload = _free_fails

        with pytest.raises(RuntimeError, match="native free failed"):
            asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        assert _registered_anywhere("model-a") == set(), "stays detached"
        assert a.unloading is True
        assert "model-b" not in hs._engines and env.built == ["model-b"]
        assert hs._active_model_name is None and hs._engine is None

        again = asyncio.run(hs.switch_engine("model-a", env.factory, preempt=False))
        assert again == {"status": "loaded", "model": "model-a"}


# --------------------------------------------------------------------------- #
#  Load error                                                                 #
# --------------------------------------------------------------------------- #

class TestLoadError:
    def test_backend_refusal_becomes_a_clean_503(self, monkeypatch):
        a = _UnfittableEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=20 * GB)
        _seat("model-b", b, active=True)

        with pytest.raises(HTTPException) as ei:
            asyncio.run(hs.switch_engine("model-a", env.factory))

        assert ei.value.status_code == 503
        assert ei.value.detail == ("Failed to load 'model-a': VRAM exhausted: "
                                   "cannot fit even at 0 GPU layers")
        assert isinstance(ei.value.__cause__, RuntimeError)
        assert "model-a" not in hs._engines and hs._engines_lru == ["model-b"]
        assert hs._active_model_name == "model-b" and hs._engine is b
        assert hs._switch_cancel is None and hs._switch_loading is None

    def test_a_failed_load_after_evicting_the_active_model_leaves_none_active(
            self, monkeypatch):
        a = GatedEngine("model-a")
        b = _UnfittableEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True)

        with pytest.raises(HTTPException) as ei:
            asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        assert ei.value.status_code == 503
        assert a.unload_calls == 1 and _registered_anywhere("model-a") == set()
        assert hs._engines == {} and hs._engines_lru == []
        assert hs._active_model_name is None and hs._engine is None
        assert hs._inference_sem is None
        assert hs._last_active_model_name == "model-a"

    def test_a_non_runtime_load_failure_propagates_unconverted(self, monkeypatch):
        a = GatedEngine("model-a")

        def _load_breaks():
            raise ValueError("corrupt header")

        a.load = _load_breaks
        env = _install(monkeypatch, {"model-a": a})

        with pytest.raises(ValueError, match="corrupt header"):
            asyncio.run(hs.switch_engine("model-a", env.factory))

        assert hs._engines == {} and hs._active_model_name is None
        assert hs._switch_cancel is None and hs._switch_loading is None


# --------------------------------------------------------------------------- #
#  Static vs adaptive multi-GPU split                                         #
# --------------------------------------------------------------------------- #

_TWO_SHORT_DEVICES = [
    {"index": 0, "needed": 3000 * MB, "free": 2048 * MB},
    {"index": 1, "needed": 3000 * MB, "free": 1024 * MB},
]


class TestSplitShortfall:
    @pytest.mark.parametrize("preempt,force", [(False, False), (True, False),
                                               (True, True)])
    def test_static_shares_short_on_a_device_is_a_hard_refusal(
            self, monkeypatch, preempt, force):
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a}, total=20 * GB,
                       shortfall=_TWO_SHORT_DEVICES, adaptive=False)

        with pytest.raises(HTTPException) as ei:
            asyncio.run(hs.switch_engine("model-a", env.factory, preempt=preempt,
                                         force=force))

        assert ei.value.status_code == 503
        assert ei.value.detail == (
            "Not enough VRAM on the configured split device(s) to load 'model-a' "
            "(GPU 0 needs ~3000 MB, 2048 MB free; GPU 1 needs ~3000 MB, 1024 MB free).")
        assert env.built == ["model-a"] and hs._engines == {}

    def test_adaptive_shares_short_defer_to_the_backend_for_an_api_load(
            self, monkeypatch):
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a}, total=20 * GB,
                       shortfall=_TWO_SHORT_DEVICES, adaptive=True)

        res = asyncio.run(hs.switch_engine("model-a", env.factory, preempt=False))

        assert res == {"status": "loaded", "model": "model-a"}
        assert hs._engines == {"model-a": a}

    def test_adaptive_shares_short_ask_first_on_an_explicit_switch(self, monkeypatch):
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a}, total=20 * GB,
                       shortfall=_TWO_SHORT_DEVICES, adaptive=True)

        res = asyncio.run(hs.switch_engine("model-a", env.factory))
        forced = asyncio.run(hs.switch_engine("model-a", env.factory, force=True))

        assert res == _estimate_confirm("model-a", 20 * GB)
        assert forced == {"status": "loaded", "model": "model-a"}

    def test_a_device_shortfall_drives_eviction_until_it_clears(self, monkeypatch):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=20 * GB,
                       shortfall=lambda: _TWO_SHORT_DEVICES[:1] if a.loaded else [],
                       adaptive=False)
        _seat("model-a", a)

        res = asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        assert res == {"status": "loaded", "model": "model-b"}
        assert a.unload_calls == 1 and _registered_anywhere("model-a") == set()
        assert hs._engines == {"model-b": b}
        assert env.shortfall_calls == 2

    def test_a_non_gguf_model_skips_the_per_device_check(self, monkeypatch):
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a}, total=20 * GB, suffix="",
                       shortfall=_TWO_SHORT_DEVICES, adaptive=False)

        res = asyncio.run(hs.switch_engine("model-a", env.factory, preempt=False))

        assert res == {"status": "loaded", "model": "model-a"}
        assert env.shortfall_calls == 0


# --------------------------------------------------------------------------- #
#  Load placement log                                                         #
# --------------------------------------------------------------------------- #

def _switch_lines(caplog):
    return [(r.levelname, r.getMessage()) for r in caplog.records
            if r.getMessage().startswith("switch_engine: loaded ")]


class TestLoadPlacementLog:
    def test_a_routed_load_logs_its_placement_and_the_eviction_that_made_room(
            self, monkeypatch, caplog):
        a = GatedEngine("model-a")
        b = PlacementEngine("model-b", gpu_placement={
            "gpu_layers_offloaded": 32, "gpu_layers_total": 32, "degraded": False})
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True)

        with caplog.at_level("INFO", logger="localm"):
            res = asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False,
                                               activate=False))

        assert res["status"] == "loaded" and a.unload_calls == 1
        [(level, line)] = _switch_lines(caplog)
        assert level == "INFO"
        free_before = (10 * GB - NEED) // MB
        assert line.startswith("switch_engine: loaded 'model-b': 32/32 layers on the GPU; ")
        assert (f"evicting 'model-a': VRAM release confirmed ({free_before} -> "
                f"{10 * GB // MB} MB free in ") in line

    def test_a_load_left_partly_on_the_cpu_is_logged_as_a_warning(
            self, monkeypatch, caplog):
        b = PlacementEngine("model-b", gpu_placement={
            "gpu_layers_offloaded": 12, "gpu_layers_total": 32, "degraded": True})
        b.gpu_sizing = {"mode": "auto", "layers": 12, "n_ctx": 4096,
                        "free_bytes": 6 * GB, "total_bytes": 16 * GB,
                        "model_bytes": 8 * GB, "kv_bytes": GB // 2,
                        "overhead_bytes": GB // 2,
                        "cause": "only 6.0 of 16.0 GB free - another app holds VRAM"}
        env = _install(monkeypatch, {"model-b": b})

        with caplog.at_level("INFO", logger="localm"):
            asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        [(level, line)] = _switch_lines(caplog)
        assert level == "WARNING"
        assert line == (
            "switch_engine: loaded 'model-b': 12/32 layers on the GPU, the rest on the "
            "CPU (slower); n_ctx 4096, sized against 6144 MB free VRAM (full offload "
            "needs ~9216 MB: weights 8192 + KV 512 + overhead 512) - only 6.0 of 16.0 "
            "GB free - another app holds VRAM")

    @pytest.mark.parametrize("placement, sizing, level", [
        ({"gpu_layers_offloaded": 0, "gpu_layers_total": 30, "degraded": True},
         {"mode": "configured", "layers": 0, "n_ctx": 4096, "n_cpu_moe": 0,
          "n_cpu_moe_auto": False}, "INFO"),
        ({"gpu_layers_offloaded": 20, "gpu_layers_total": 30, "degraded": True},
         {"mode": "configured", "layers": 20, "n_ctx": 4096, "n_cpu_moe": 0,
          "n_cpu_moe_auto": False}, "INFO"),
        ({"gpu_layers_offloaded": 30, "gpu_layers_total": 30, "degraded": True,
          "moe_cpu_layers": 6},
         {"mode": "configured", "layers": 99, "n_ctx": 4096, "n_cpu_moe": 6,
          "n_cpu_moe_auto": False}, "INFO"),
        ({"gpu_layers_offloaded": 12, "gpu_layers_total": 30, "degraded": True},
         {"mode": "configured", "layers": 20, "n_ctx": 4096, "n_cpu_moe": 0,
          "n_cpu_moe_auto": False}, "WARNING"),
        ({"gpu_layers_offloaded": 30, "gpu_layers_total": 30, "degraded": True,
          "moe_cpu_layers": 6},
         {"mode": "configured", "layers": 99, "n_ctx": 4096, "n_cpu_moe": 6,
          "n_cpu_moe_auto": True}, "INFO"),
        ({"gpu_layers_offloaded": 0, "gpu_layers_total": 30, "degraded": True},
         {"mode": "unmeasurable", "layers": 0, "n_ctx": 4096, "n_cpu_moe": 0,
          "n_cpu_moe_auto": False}, "WARNING"),
        ({"gpu_layers_offloaded": 0, "gpu_layers_total": 30, "degraded": True},
         None, "WARNING"),
    ], ids=["explicit-g0", "explicit-partial", "configured-n_cpu_moe",
            "fewer-than-configured", "auto-n_cpu_moe", "unmeasurable", "no-sizing"])
    def test_a_configured_cpu_placement_logs_info_and_a_shortfall_warns(
            self, monkeypatch, caplog, placement, sizing, level):
        b = PlacementEngine("model-b", gpu_placement=placement)
        b.gpu_sizing = sizing
        env = _install(monkeypatch, {"model-b": b})

        with caplog.at_level("INFO", logger="localm"):
            asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        [(got, line)] = _switch_lines(caplog)
        assert got == level, line
        assert line.startswith(
            f"switch_engine: loaded 'model-b': {placement['gpu_layers_offloaded']}/30 "
            "layers on the GPU, the rest on the CPU" if placement["gpu_layers_offloaded"] < 30
            else "switch_engine: loaded 'model-b': 30/30 layers on the GPU, the routed experts")

    def test_an_already_resident_model_logs_no_load_line(self, monkeypatch, caplog):
        a = PlacementEngine("model-a")
        env = _install(monkeypatch, {"model-a": a})
        _seat("model-a", a, active=True)

        with caplog.at_level("INFO", logger="localm"):
            asyncio.run(hs.switch_engine("model-a", env.factory))

        assert _switch_lines(caplog) == []


# --------------------------------------------------------------------------- #
#  Busy resident model and placement heal                                     #
# --------------------------------------------------------------------------- #

_REAL_BUSY_WAIT_S = hs._BUSY_VICTIM_IDLE_WAIT_S
_REAL_EXTRA_RELEASE_WAIT_S = hs._VICTIM_RELEASE_EXTRA_WAIT_S
_FULL = {"gpu_layers_offloaded": 32, "gpu_layers_total": 32, "degraded": False}
_PARTIAL = {"gpu_layers_offloaded": 12, "gpu_layers_total": 32, "degraded": True}


class _SizedEngine:
    """Fake engine whose load N gets ``placements[N]`` (the last one repeats)
    and an auto-sized ``gpu_sizing``, counting loads and unloads."""

    def __init__(self, name, placements=(_FULL,)):
        self.display_name = name
        self._loaded = False
        self.active_requests = 0
        self.unloading = False
        self.placement_heal = None
        self._placements = list(placements)
        self.gpu_placement = None
        self.gpu_sizing = None
        self.load_calls = 0
        self.unload_calls = 0

    @property
    def loaded(self):
        return self._loaded

    def set_load_cancel(self, event):
        pass

    def load(self):
        placement = self._placements[min(self.load_calls, len(self._placements) - 1)]
        self.load_calls += 1
        self.gpu_placement = dict(placement)
        self.gpu_sizing = {"mode": "auto", "layers": placement["gpu_layers_offloaded"],
                           "n_ctx": 4096}
        self._loaded = True

    def unload(self):
        self.unload_calls += 1
        self._loaded = False


def _degraded_beside(monkeypatch, *, a_busy=1, placements=(_PARTIAL, _FULL)):
    """model-a resident, active and serving *a_busy* requests; model-b loaded
    by a non-explicit switch that has to load beside it, partly on the CPU."""
    a = GatedEngine("model-a")
    b = _SizedEngine("model-b", placements)
    env = _install(monkeypatch, {"model-a": a, "model-b": b})
    monkeypatch.setattr(hs, "_engine_factory", env.factory)
    _seat("model-a", a, active=True, busy=a_busy)
    asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False, activate=False))
    return a, b, env


def _flip_once_the_wait_starts(monkeypatch, flip, delay=0.05, waits=1):
    """Run *flip* *delay* seconds after busy-victim wait number *waits* begins;
    each wait runs the real ``_wait_for_pin_clear`` unchanged."""
    real = hs._wait_for_pin_clear
    begun = []

    async def _wait(engine, **kwargs):
        begun.append(True)
        if len(begun) == waits:
            asyncio.get_running_loop().call_later(delay, flip)
        return await real(engine, **kwargs)

    monkeypatch.setattr(hs, "_wait_for_pin_clear", _wait)


class TestBusyResidentModel:
    def test_a_non_explicit_load_waits_for_the_busy_model_then_evicts_it(
            self, monkeypatch, caplog):
        from localm.inference.protocol import (LOADING_MODEL_STATUS,
                                               WAITING_FOR_MODEL_STATUS)
        monkeypatch.setattr(hs, "_BUSY_VICTIM_IDLE_WAIT_S", 5.0)
        a = GatedEngine("model-a")
        b = _SizedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True, busy=1)
        statuses = []

        _flip_once_the_wait_starts(monkeypatch, lambda: setattr(a, "active_requests", 0))

        async def scenario():
            return await hs.switch_engine("model-b", env.factory, preempt=False,
                                          activate=False, on_status=statuses.append)

        with caplog.at_level("INFO", logger="localm"):
            res = asyncio.run(scenario())

        assert a.unload_calls == 1 and _registered_anywhere("model-a") == set()
        assert hs._engines == {"model-b": b} and b.gpu_placement == _FULL
        assert env.cancelled == [], "the busy model's generation is never cancelled"
        assert statuses == [WAITING_FOR_MODEL_STATUS, LOADING_MODEL_STATUS]
        assert any("waiting up to 5s for 'model-a' to finish" in r.getMessage()
                   for r in caplog.records)
        assert res == {"status": "loaded", "model": "model-b", **_FULL}

    def test_a_load_that_spares_busy_models_never_waits_for_or_unloads_one(
            self, monkeypatch):
        monkeypatch.setattr(hs, "_BUSY_VICTIM_IDLE_WAIT_S", 5.0)
        a = GatedEngine("model-a")
        b = _SizedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True, busy=1)
        waited = []

        async def _wait(engine, **kwargs):
            waited.append(engine.display_name)
            return True

        monkeypatch.setattr(hs, "_wait_for_pin_clear", _wait)

        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False,
                                     activate=False, spare_busy=True))

        assert waited == [], "a busy model was waited for"
        assert a.loaded and a.unload_calls == 0 and env.cancelled == []
        assert "model-a" in hs._engines and "model-b" in hs._engines

    def test_a_model_still_busy_after_the_wait_is_kept_and_recorded_as_a_blocker(
            self, monkeypatch):
        a, b, env = _degraded_beside(monkeypatch)

        assert a.loaded and a.unload_calls == 0 and env.cancelled == []
        assert hs._engines == {"model-a": a, "model-b": b}
        assert b.placement_heal == hs.PlacementHeal(frozenset({"model-a"}), False)

    def test_an_explicit_switch_asks_instead_of_waiting_for_idle(self, monkeypatch):
        monkeypatch.setattr(hs, "_BUSY_VICTIM_IDLE_WAIT_S", 60.0)
        a = GatedEngine("model-a")
        b = _SizedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True, busy=1)
        statuses = []

        res = asyncio.run(hs.switch_engine("model-b", env.factory,
                                           on_status=statuses.append))

        assert res["status"] == "confirm_required"
        assert env.cancelled == [] and statuses == []
        assert a.active_requests == 1 and hs._engines["model-a"] is a

    def test_two_loads_waiting_for_one_busy_model_both_finish(self, monkeypatch, caplog):
        monkeypatch.setattr(hs, "_BUSY_VICTIM_IDLE_WAIT_S", 30.0)
        a = GatedEngine("model-a")
        b = _SizedEngine("model-b")
        c = _SizedEngine("model-c")
        env = _install(monkeypatch, {"model-a": a, "model-b": b, "model-c": c})
        _seat("model-a", a, active=True, busy=1)

        _flip_once_the_wait_starts(monkeypatch, lambda: setattr(a, "active_requests", 0), waits=2)

        async def scenario():
            return await asyncio.gather(
                hs.switch_engine("model-b", env.factory, preempt=False, activate=False),
                hs.switch_engine("model-c", env.factory, preempt=False, activate=False),
                return_exceptions=True)

        with caplog.at_level("INFO", logger="localm"):
            results = asyncio.run(scenario())

        assert [r for r in results if isinstance(r, BaseException)] == []
        assert [r["status"] for r in results] == ["loaded", "loaded"]
        assert a.unload_calls == 1 and _registered_anywhere("model-a") == set()
        assert sum("'model-a' was freed by another request while" in r.getMessage()
                   for r in caplog.records) == 1

    def test_a_busy_model_another_request_starts_unloading_is_not_unloaded_twice(
            self, monkeypatch, caplog):
        monkeypatch.setattr(hs, "_BUSY_VICTIM_IDLE_WAIT_S", 5.0)
        a = GatedEngine("model-a")
        b = _SizedEngine("model-b", (_PARTIAL,))
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True, busy=1)

        def _unload_begins():
            a.unloading = True
            a.active_requests = 0

        _flip_once_the_wait_starts(monkeypatch, _unload_begins)

        async def scenario():
            return await hs.switch_engine("model-b", env.factory, preempt=False,
                                          activate=False)

        with caplog.at_level("INFO", logger="localm"):
            res = asyncio.run(scenario())

        assert a.unload_calls == 0, "only the unload already under way frees it"
        assert res["status"] == "loaded" and b.loaded
        assert any("'model-a' was freed by another request while 'model-b' waited"
                   in r.getMessage() for r in caplog.records)

    def test_an_explicit_switch_skips_a_claimed_model_another_request_removed(
            self, monkeypatch):
        a = GatedEngine("model-a")
        b = _SizedEngine("model-b")

        def _removed_elsewhere():
            hs._engines.pop("model-a", None)
            hs._engines_lru.remove("model-a")
            a.active_requests = 0
            a._loaded = False

        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True, busy=1)
        _flip_once_the_wait_starts(monkeypatch, _removed_elsewhere)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == {"status": "loaded", "model": "model-b", **_FULL}
        assert a.unload_calls == 0 and env.cancelled == []

    def test_an_explicit_switch_does_not_unload_a_claimed_model_twice(self, monkeypatch):
        a = GatedEngine("model-a")
        b = _SizedEngine("model-b")

        def _unload_begins():
            a.unloading = True
            a.active_requests = 0

        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True, busy=1)
        _flip_once_the_wait_starts(monkeypatch, _unload_begins)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert a.unload_calls == 0, "only the unload already under way frees it"
        assert res["status"] == "confirm_required"
        assert env.cancelled == []

    def test_get_engine_passes_the_wait_status_to_the_load(self, monkeypatch):
        from localm.inference.protocol import (LOADING_MODEL_STATUS,
                                               WAITING_FOR_MODEL_STATUS)
        monkeypatch.setattr(hs, "_BUSY_VICTIM_IDLE_WAIT_S", 5.0)
        a = GatedEngine("model-a")
        b = _SizedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        monkeypatch.setattr(hs, "_engine_factory", env.factory)
        _seat("model-a", a, active=True, busy=1)
        statuses = []

        _flip_once_the_wait_starts(monkeypatch, lambda: setattr(a, "active_requests", 0))

        async def scenario():
            return await hs.get_engine("model-b", activate=False,
                                       on_status=statuses.append)

        got = asyncio.run(scenario())

        assert got is b and b.gpu_placement == _FULL
        assert statuses == [WAITING_FOR_MODEL_STATUS, LOADING_MODEL_STATUS]

    @staticmethod
    def _worst_wait():
        """The longest a load can wait before it starts: a heal's own unload, one
        busy model's wait, one eviction, and the one longer release wait a load
        may take."""
        import inspect
        from localm.vram import wait_for_vram_release
        first_release_wait = inspect.signature(
            wait_for_vram_release).parameters["timeout_s"].default
        return _REAL_BUSY_WAIT_S + 2 * first_release_wait + _REAL_EXTRA_RELEASE_WAIT_S

    def test_the_waits_fit_inside_the_coder_http_request_timeout(self):
        import inspect
        from localm.plugins.coder.backends.http import HTTPBackend
        coder_timeout = inspect.signature(HTTPBackend.__init__).parameters["timeout"].default
        assert self._worst_wait() <= coder_timeout / 4, (
            "the waits must leave the coder's request most of its timeout for the load")

    def test_the_waits_leave_an_image_description_a_minute_for_load_and_reply(self):
        from localm.plugins.builtin.rag import plug as rag_plug
        assert rag_plug._DESCRIBE_TIMEOUT_S - self._worst_wait() >= 60


class TestPlacementHeal:
    def test_a_degraded_model_is_reloaded_once_its_blocker_is_idle(
            self, monkeypatch, caplog):
        a, b, env = _degraded_beside(monkeypatch)
        a.active_requests = 0

        with caplog.at_level("INFO", logger="localm"):
            got = asyncio.run(hs.get_engine("model-b", activate=False))

        assert got is b
        assert b.unload_calls == 1 and b.load_calls == 2 and b.gpu_placement == _FULL
        assert a.unload_calls == 1 and _registered_anywhere("model-a") == set()
        assert hs._engines == {"model-b": b} and hs._engines_lru == ["model-b"]
        assert b.placement_heal is None and b.unloading is False
        assert "model-b" in hs._inference_sems
        lines = [r.getMessage() for r in caplog.records]
        assert ("switch_engine: reloading 'model-b' (12/32 layers on the GPU, the rest "
                "on the CPU) for a full GPU placement: a model that held the VRAM it "
                "lacked is idle or gone") in lines
        assert any(line.startswith("switch_engine: loaded 'model-b': 32/32 layers")
                   for line in lines)

    def test_a_heal_that_never_recommits_leaves_the_engine_unpinnable(
            self, monkeypatch):
        from fastapi import HTTPException
        from localm.inference import residency
        a, b, env = _degraded_beside(monkeypatch)
        a.active_requests = 0

        def _fail_reload():
            b.load_calls += 1
            raise RuntimeError("reload failed")
        monkeypatch.setattr(b, "load", _fail_reload)

        with pytest.raises(HTTPException):
            asyncio.run(hs.get_engine("model-b", activate=False))

        assert "model-b" not in hs._engines and b.unload_calls == 1
        assert b.unloading is True
        assert residency.try_pin_engine(b) is False
        assert b.active_requests == 0

    def test_a_degraded_model_is_reloaded_when_its_blocker_is_gone(self, monkeypatch):
        a, b, env = _degraded_beside(monkeypatch)
        a.active_requests = 0
        hs._engines.pop("model-a")
        hs._engines_lru.remove("model-a")

        asyncio.run(hs.get_engine("model-b", activate=False))

        assert b.load_calls == 2 and b.gpu_placement == _FULL

    def test_no_reload_while_the_blocker_is_still_busy(self, monkeypatch):
        a, b, env = _degraded_beside(monkeypatch)

        got = asyncio.run(hs.get_engine("model-b", activate=False))

        assert got is b and b.load_calls == 1 and b.unload_calls == 0
        assert b.placement_heal is not None

    def test_no_reload_while_a_request_holds_the_degraded_model(self, monkeypatch):
        a, b, env = _degraded_beside(monkeypatch)
        a.active_requests = 0
        b.active_requests = 1

        got = asyncio.run(hs.get_engine("model-b", activate=False))

        assert got is b and b.load_calls == 1 and b.unload_calls == 0

    def test_the_reload_happens_once_even_when_it_stays_degraded(self, monkeypatch):
        a1 = GatedEngine("model-a1")
        a2 = GatedEngine("model-a2")
        b = _SizedEngine("model-b", (_PARTIAL,))
        env = _install(monkeypatch, {"model-a1": a1, "model-a2": a2, "model-b": b},
                       total=10 * GB + NEED)
        monkeypatch.setattr(hs, "_engine_factory", env.factory)
        _seat("model-a1", a1, active=True, busy=1)
        _seat("model-a2", a2, busy=1)
        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False, activate=False))
        assert b.placement_heal.blockers == frozenset({"model-a1", "model-a2"})

        a1.active_requests = 0
        asyncio.run(hs.get_engine("model-b", activate=False))
        assert b.load_calls == 2 and a1.unload_calls == 1 and a2.loaded
        assert b.gpu_placement == _PARTIAL and b.placement_heal is None

        a2.active_requests = 0
        asyncio.run(hs.get_engine("model-b", activate=False))
        assert b.load_calls == 2, "a reload that stayed degraded is not repeated"

    def test_an_explicit_switch_reuses_the_degraded_model_as_it_is(self, monkeypatch):
        a, b, env = _degraded_beside(monkeypatch)
        a.active_requests = 0

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == {"status": "already_active", "model": "model-b", **_PARTIAL}
        assert b.load_calls == 1

    def test_a_load_without_a_blocker_records_a_recheck_heal(self, monkeypatch):
        b = _SizedEngine("model-b", (_PARTIAL,))
        env = _install(monkeypatch, {"model-b": b})

        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        heal = b.placement_heal
        assert b.gpu_placement == _PARTIAL
        assert heal.recheck is True and heal.blockers == frozenset()
        assert heal.release_unconfirmed is False

    def test_a_pinned_models_entry_is_never_a_blocker(self, monkeypatch):
        _knobs(monkeypatch, pinned_models=["model-a"])
        a, b, env = _degraded_beside(monkeypatch, a_busy=0)

        assert a.loaded and a.unload_calls == 0
        assert b.gpu_placement == _PARTIAL
        assert b.placement_heal.recheck is True and b.placement_heal.blockers == frozenset()

    def test_an_active_degraded_model_stays_active_after_its_reload(self, monkeypatch):
        a, b, env = _degraded_beside(monkeypatch)
        hs._active_model_name, hs._engine = "model-b", b
        a.active_requests = 0

        asyncio.run(hs.get_engine("model-b", activate=False))

        assert hs._active_model_name == "model-b" and hs._engine is b

    def test_an_unnamed_request_still_resolves_to_the_model_while_it_reloads(
            self, monkeypatch):
        a, b, env = _degraded_beside(monkeypatch)
        monkeypatch.setattr(hs, "_default_model_name", "model-a")
        hs._active_model_name, hs._engine = "model-b", b
        hs._inference_sem = hs._inference_sems["model-b"]
        a.active_requests = 0
        resolved_during_reload = []
        unload = b.unload

        def _unload():
            resolved_during_reload.append(hs._resolve_unnamed_model_name())
            unload()

        b.unload = _unload

        asyncio.run(hs.get_engine("model-b"))

        assert b.load_calls == 2 and b.gpu_placement == _FULL
        assert resolved_during_reload == ["model-b"]
        assert hs._active_model_name == "model-b" and hs._last_active_model_name is None

    def test_no_reload_when_the_load_was_admitted_beside_an_idle_model(self, monkeypatch):
        a = GatedEngine("model-a")
        b = _SizedEngine("model-b", (_PARTIAL, _FULL))
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=20 * GB)
        monkeypatch.setattr(hs, "_engine_factory", env.factory)
        _seat("model-a", a, active=True)
        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False, activate=False))
        assert a.loaded and b.gpu_placement == _PARTIAL

        got = asyncio.run(hs.get_engine("model-b", activate=False))

        assert got is b and b.load_calls == 1 and b.unload_calls == 0
        assert b.placement_heal.recheck is True and b.placement_heal.blockers == frozenset()

    def test_no_reload_while_the_vram_probe_is_inconclusive(self, monkeypatch):
        a, b, env = _degraded_beside(monkeypatch)
        a.active_requests = 0
        stalled = probe_double(lambda: {"total": 10 * GB}, status=GPU_PROBE_TIMEOUT)
        monkeypatch.setattr("localm.discover.vram_capacity", stalled)

        got = asyncio.run(hs.get_engine("model-b", activate=False))

        assert got is b and b.load_calls == 1 and b.unload_calls == 0
        assert a.loaded and a.unload_calls == 0
        assert hs._engines == {"model-a": a, "model-b": b}
        assert b.placement_heal is not None

    def test_a_model_whose_files_are_gone_is_used_as_loaded(self, monkeypatch):
        a, b, env = _degraded_beside(monkeypatch)
        a.active_requests = 0
        monkeypatch.setattr("localm.model_manager.get_model_info", lambda name: None)

        got = asyncio.run(hs.get_engine("model-b", activate=False))

        assert got is b and b.load_calls == 1 and b.unload_calls == 0
        assert a.loaded and hs._engines == {"model-a": a, "model-b": b}


class _BackendSizedEngine(_SizedEngine):
    """_SizedEngine whose backend reports *need* bytes for a full GPU offload,
    or raises *error* when asked."""

    def __init__(self, name, need, *, error=None):
        super().__init__(name)
        self._need = need
        self._error = error
        self.need_calls = 0

    def full_offload_vram_bytes(self):
        self.need_calls += 1
        if self._error is not None:
            raise self._error
        return self._need


class _MoeSizedEngine(_BackendSizedEngine):
    """_BackendSizedEngine for a Mixture-of-Experts model whose backend also
    reports *low* bytes for every layer on the GPU with its experts in system
    RAM (``Engine.gpu_offload_needs``)."""

    def __init__(self, name, need, low):
        super().__init__(name, need)
        self._low = low

    def gpu_offload_needs(self):
        self.need_calls += 1
        return self._need, self._low


class TestBackendSizedAdmission:
    """At 12 GB total with model-a resident, 7.2 GB is free: enough for the
    whole-model estimate (NEED + HEADROOM), so the backend's own full-offload
    need decides whether model-a has to go."""

    def _beside_a(self, monkeypatch, b, *, preempt=False):
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=12 * GB)
        _seat("model-a", a, active=True)
        result = asyncio.run(hs.switch_engine("model-b", env.factory, preempt=preempt,
                                              activate=False))
        return a, env, result

    def test_an_idle_model_is_evicted_when_the_backend_needs_more_than_is_free(
            self, monkeypatch):
        b = _BackendSizedEngine("model-b", 8 * GB)

        a, env, result = self._beside_a(monkeypatch, b)

        assert not a.loaded and a.unload_calls == 1
        assert hs._engines == {"model-b": b} and b.load_calls == 1
        assert env.release_waits == [(12 * GB - NEED, 12 * GB)]
        assert env.built == ["model-b"] and b.need_calls == 1
        assert result["status"] == "loaded"

    def test_an_idle_model_stays_when_the_backend_need_fits_beside_it(self, monkeypatch):
        b = _BackendSizedEngine("model-b", 12 * GB - NEED)

        a, env, result = self._beside_a(monkeypatch, b)

        assert a.loaded and a.unload_calls == 0
        assert hs._engines == {"model-a": a, "model-b": b}
        assert env.built == ["model-b"] and env.release_waits == []
        assert result["status"] == "loaded"

    def test_a_backend_that_cannot_size_falls_back_to_the_estimate(
            self, monkeypatch, caplog):
        b = _BackendSizedEngine("model-b", None, error=OSError("header unreadable"))

        with caplog.at_level("WARNING", logger="localm"):
            a, env, result = self._beside_a(monkeypatch, b)

        assert a.loaded and hs._engines == {"model-a": a, "model-b": b}
        assert any("could not size a full GPU offload of 'model-b'" in r.getMessage()
                   and "OSError: header unreadable" in r.getMessage()
                   for r in caplog.records)
        assert result["status"] == "loaded"

    @pytest.mark.parametrize("claimed", [True, False])
    def test_a_plugin_backend_model_is_sized_by_its_backend(self, monkeypatch, claimed):
        from localm.inference import backend_registry
        from localm.plugins.contract import InferenceBackendDescriptor
        monkeypatch.setattr(backend_registry, "_DESCRIPTORS", [])
        monkeypatch.setattr(backend_registry, "_load_plugin_backends", lambda: False)
        if claimed:
            backend_registry.register(InferenceBackendDescriptor(
                name="exl", claims=lambda p: p.endswith("model-b"),
                create=lambda p, **o: None, plugin_name="exl"))
        a = GatedEngine("model-a")
        b = _BackendSizedEngine("model-b", 8 * GB)
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=12 * GB, suffix="")
        _seat("model-a", a, active=True)
        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False, activate=False))

        assert b.need_calls == (1 if claimed else 0)
        assert a.loaded is (not claimed)
        assert env.shortfall_calls == 0

    def test_the_split_check_keeps_the_estimate(self, monkeypatch):
        a = GatedEngine("model-a")
        b = _BackendSizedEngine("model-b", 8 * GB)
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=12 * GB)
        _seat("model-a", a, active=True)
        asked = []

        def _split(vram_required, *args, **kwargs):
            asked.append(vram_required)
            return [], False

        monkeypatch.setattr("localm.discover.gpu_split_shortfall", _split)
        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False,
                                     activate=False))

        assert not a.loaded and hs._engines == {"model-b": b}
        assert asked and set(asked) == {NEED + HEADROOM}

    def test_an_explicit_switch_asks_when_even_an_empty_card_is_short(self, monkeypatch):
        b = _BackendSizedEngine("model-b", 13 * GB)

        a, env, result = self._beside_a(monkeypatch, b, preempt=True)

        assert not a.loaded and "model-b" not in hs._engines and b.load_calls == 0
        assert result == _estimate_confirm("model-b", 12 * GB, needed=13 * GB)
        assert result["detail"] == (
            "'model-b' does not fit: every layer on the GPU needs about 13312 MB of "
            "free VRAM, and about 12288 MB is free. "
            "Loading it anyway runs some of its layers on the CPU, which is slower.")

    def test_a_moe_model_whose_expert_plan_fits_loads_without_asking(self, monkeypatch):
        b = _MoeSizedEngine("model-b", 25 * GB, 4 * GB)

        a, env, result = self._beside_a(monkeypatch, b, preempt=True)

        assert result["status"] == "loaded"
        assert b.load_calls == 1 and hs._engines == {"model-b": b}
        assert not a.loaded, "the idle model still makes room for more experts"

    def test_a_moe_model_whose_expert_plan_fits_beside_a_busy_model_does_not_stop_it(
            self, monkeypatch):
        b = _MoeSizedEngine("model-b", 25 * GB, 4 * GB)
        a = GatedEngine("model-a")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=12 * GB)
        _seat("model-a", a, active=True, busy=1)

        result = asyncio.run(hs.switch_engine("model-b", env.factory, preempt=True,
                                              activate=False))

        assert result["status"] == "loaded"
        assert a.loaded and env.cancelled == []
        assert hs._engines == {"model-a": a, "model-b": b}

    def test_a_moe_model_whose_expert_plan_does_not_fit_asks_with_both_figures(
            self, monkeypatch):
        b = _MoeSizedEngine("model-b", 25 * GB, 13 * GB)
        a = _SizedResident("model-a")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=12 * GB)
        _seat("model-a", a, active=True)

        result = asyncio.run(hs.switch_engine("model-b", env.factory, activate=False))

        assert a.loaded and b.load_calls == 0
        assert result["status"] == "confirm_required" and result["moe"] is True
        assert (result["plan_mb"], result["full_mb"], result["free_mb"]) == (
            13 * 1024, 25 * 1024, 12 * 1024)
        assert result["unloaded"] == ["model-a"]
        assert "even with its experts in system RAM" in result["detail"]

    def test_a_registered_engine_evicted_while_it_is_sized_is_not_committed(
            self, monkeypatch):
        stale = _BackendSizedEngine("model-a", GB)
        fresh = _BackendSizedEngine("model-a", GB)
        env = _install(monkeypatch, {"model-a": fresh}, total=12 * GB)
        hs._engines["model-a"] = stale
        hs._engines_lru.append("model-a")

        def _evicted_meanwhile():
            stale.need_calls += 1
            hs._switch_detach_victim("model-a", stale, activate=False)
            return GB

        stale.full_offload_vram_bytes = _evicted_meanwhile

        result = asyncio.run(hs.switch_engine("model-a", env.factory, preempt=False,
                                              activate=False))

        assert stale.need_calls == 1 and stale.load_calls == 0
        assert hs._engines == {"model-a": fresh} and fresh.load_calls == 1
        assert hs._engines_lru == ["model-a"] and env.built == ["model-a"]
        assert result["status"] == "loaded"

    def test_a_non_explicit_load_short_on_an_empty_card_defers_and_records_no_blocker(
            self, monkeypatch):
        b = _BackendSizedEngine("model-b", 13 * GB)
        b._placements = [_PARTIAL]

        a, env, result = self._beside_a(monkeypatch, b)

        assert not a.loaded and hs._engines == {"model-b": b}
        assert b.gpu_placement == _PARTIAL and result["status"] == "loaded"
        assert b.placement_heal == hs.PlacementHeal(frozenset(), False, True,
                                                 b.placement_heal.recheck_at)


class TestVictimReleaseWait:
    def _wait_answers(self, monkeypatch, answers, *, estimate=8 * GB, after=None):
        """Each wait_for_vram_release call returns the next of *answers* (the
        last repeats), with free VRAM *after* (default: unchanged when the
        answer is False, 4 GB more when True). The evicted model is estimated to
        hold *estimate* bytes of VRAM."""
        calls = []

        def _wait(read_free, *, before_bytes, **kwargs):
            calls.append(kwargs.get("timeout_s"))
            released = answers[min(len(calls), len(answers)) - 1]
            if after is not None:
                return released, after
            return released, (before_bytes + 4 * GB if released else before_bytes)

        monkeypatch.setattr("localm.vram.wait_for_vram_release", _wait)
        monkeypatch.setattr(hs, "_victim_vram_estimate", lambda engine: estimate)
        return calls

    def _switch(self, monkeypatch, answers, *, estimate=8 * GB, reading=None,
                placements=(_FULL,), after=None):
        a = GatedEngine("model-a")
        b = _SizedEngine("model-b", placements)
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, reading=reading)
        monkeypatch.setattr(hs, "_engine_factory", env.factory)
        monkeypatch.setattr(hs, "_VICTIM_RELEASE_EXTRA_WAIT_S", 7.0)
        calls = self._wait_answers(monkeypatch, answers, estimate=estimate, after=after)
        _seat("model-a", a)
        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))
        return a, b, env, calls

    def test_an_unconfirmed_release_gets_one_longer_wait(self, monkeypatch, caplog):
        with caplog.at_level("INFO", logger="localm"):
            a, b, env, calls = self._switch(monkeypatch, [False, True])

        assert calls == [None, 7.0]
        assert any("evicting 'model-a': VRAM release confirmed" in r.getMessage()
                   and "after an extended wait" in r.getMessage()
                   and r.levelname == "INFO" for r in caplog.records)
        assert not [r for r in caplog.records if r.levelname == "WARNING"]

    def test_a_release_still_unconfirmed_is_a_warning_and_a_heal_reason(
            self, monkeypatch, caplog):
        with caplog.at_level("INFO", logger="localm"):
            a, b, env, calls = self._switch(monkeypatch, [False],
                                            placements=(_PARTIAL, _FULL))

        assert calls == [None, 7.0]
        assert any(r.levelname == "WARNING" and "VRAM release NOT confirmed"
                   in r.getMessage() for r in caplog.records)
        assert b.placement_heal == hs.PlacementHeal(frozenset(), True)
        asyncio.run(hs.get_engine("model-b"))
        assert b.load_calls == 2 and b.gpu_placement == _FULL

    def test_no_longer_wait_when_free_vram_already_covers_the_load(self, monkeypatch):
        a, b, env, calls = self._switch(monkeypatch, [False], after=10 * GB)

        assert a.unload_calls == 1
        assert calls == [None]

    def test_no_longer_wait_on_a_process_scoped_reading(self, monkeypatch):
        a, b, env, calls = self._switch(
            monkeypatch, [False],
            reading=lambda: {"total": 10 * GB, "free": 1 * GB, "free_scope": "process"})

        assert calls == [None]

    def test_a_process_scoped_reading_reports_the_release_as_not_verifiable(
            self, monkeypatch, caplog):
        with caplog.at_level("INFO", logger="localm"):
            a, b, env, calls = self._switch(
                monkeypatch, [False], placements=(_PARTIAL, _FULL),
                reading=lambda: {"total": 10 * GB, "free": 1 * GB,
                                 "free_scope": "process"})

        assert a.unload_calls == 1
        assert any(r.levelname == "INFO" and r.getMessage().startswith(
            "switch_engine: evicting 'model-a': VRAM release could not be verified")
            for r in caplog.records)
        assert not [r for r in caplog.records if r.levelname == "WARNING"
                    and r.getMessage().startswith("switch_engine: evicting")]
        assert b.placement_heal == hs.PlacementHeal(frozenset(), False, True,
                                                 b.placement_heal.recheck_at)

    def test_only_one_longer_wait_per_load(self, monkeypatch):
        a1 = GatedEngine("model-a1")
        a2 = GatedEngine("model-a2")
        b = _SizedEngine("model-b")
        env = _install(monkeypatch, {"model-a1": a1, "model-a2": a2, "model-b": b})
        monkeypatch.setattr(hs, "_VICTIM_RELEASE_EXTRA_WAIT_S", 7.0)
        calls = self._wait_answers(monkeypatch, [False])
        _seat("model-a1", a1)
        _seat("model-a2", a2)

        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        assert a1.unload_calls == 1 and a2.unload_calls == 1
        assert calls == [None, 7.0, None]

    def test_a_victim_too_small_to_show_a_release_is_neither_waited_for_nor_warned(
            self, monkeypatch, caplog):
        with caplog.at_level("DEBUG", logger="localm"):
            a, b, env, calls = self._switch(monkeypatch, [False], estimate=0,
                                            placements=(_PARTIAL,))

        assert calls == [None]
        assert not [r for r in caplog.records if r.levelname == "WARNING"
                    and r.getMessage().startswith("switch_engine: evicting")]
        assert any("evicting 'model-a': no VRAM release seen, none expected"
                   in r.getMessage() for r in caplog.records)
        assert b.placement_heal == hs.PlacementHeal(frozenset(), False, True,
                                                 b.placement_heal.recheck_at)


class TestVictimVramEstimate:
    def test_a_missing_model_path_is_zero(self):
        assert hs._victim_vram_estimate(GatedEngine("model-a")) == 0

    def test_a_real_file_is_its_required_vram_scaled_by_gpu_layers(self, tmp_path):
        f = tmp_path / "m.gguf"
        f.write_bytes(b"\0" * 1000)
        e = _SizedEngine("m", ({"gpu_layers_offloaded": 8, "gpu_layers_total": 32,
                                "degraded": True},))
        e.model_path = str(f)
        assert hs._victim_vram_estimate(e) == residency.required_vram_bytes(1000)
        e.load()
        assert hs._victim_vram_estimate(e) == residency.required_vram_bytes(250)

    def test_no_layers_on_the_gpu_is_zero(self, tmp_path):
        f = tmp_path / "m.gguf"
        f.write_bytes(b"\0" * 1000)
        e = _SizedEngine("m", ({"gpu_layers_offloaded": 0, "gpu_layers_total": 32,
                                "degraded": True},))
        e.model_path = str(f)
        e.load()
        assert hs._victim_vram_estimate(e) == 0


class TestPlacementRecheck:
    """A load left partly on the CPU with nothing localm could evict is
    reloaded once free VRAM covers a full placement."""

    def _partial(self, monkeypatch, *, total=20 * GB, reading=None,
                 placements=(_PARTIAL, _FULL)):
        b = _SizedEngine("model-b", placements)
        env = _install(monkeypatch, {"model-b": b}, total=total, reading=reading)
        monkeypatch.setattr(hs, "_engine_factory", env.factory)
        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))
        assert b.gpu_placement == _PARTIAL and b.placement_heal.recheck
        return b, env

    def test_reloaded_once_free_vram_and_its_own_share_cover_a_full_placement(
            self, monkeypatch, caplog):
        b, _env = self._partial(monkeypatch)
        monkeypatch.setattr(hs, "_resident_vram_hold", lambda engine: NEED)
        b.placement_heal = b.placement_heal._replace(recheck_at=0.0)

        with caplog.at_level("INFO", logger="localm"):
            got = asyncio.run(hs.get_engine("model-b", activate=False))

        assert got is b and b.load_calls == 2 and b.unload_calls == 1
        assert b.gpu_placement == _FULL and b.placement_heal is None
        assert any("enough VRAM is free now" in r.getMessage() for r in caplog.records)

    def test_a_load_with_experts_in_ram_counts_what_it_holds_not_its_file(
            self, monkeypatch):
        b, _env = self._partial(monkeypatch, reading=lambda: {"total": 20 * GB, "free": GB})
        monkeypatch.setattr(hs, "_victim_vram_estimate", lambda engine: 28 * GB)
        monkeypatch.setattr(hs, "_resident_vram_hold", lambda engine: GB)
        assert GB + GB < NEED <= GB + 28 * GB
        b.placement_heal = b.placement_heal._replace(recheck_at=0.0)

        got = asyncio.run(hs.get_engine("model-b", activate=False))

        assert got is b and b.load_calls == 1 and b.unload_calls == 0
        assert b.placement_heal.recheck

    def test_not_before_the_first_recheck_is_due(self, monkeypatch):
        b, env = self._partial(monkeypatch)
        monkeypatch.setattr(hs, "_resident_vram_hold", lambda engine: NEED)
        probes = env.probes

        asyncio.run(hs.get_engine("model-b", activate=False))

        assert b.load_calls == 1 and env.probes == probes

    def test_kept_and_rechecked_later_while_vram_is_short(self, monkeypatch):
        b, env = self._partial(monkeypatch, reading=lambda: {"total": 20 * GB, "free": GB})
        monkeypatch.setattr(hs, "_resident_vram_hold", lambda engine: GB)
        b.placement_heal = b.placement_heal._replace(recheck_at=0.0)

        got = asyncio.run(hs.get_engine("model-b", activate=False))

        assert got is b and b.load_calls == 1 and b.unload_calls == 0
        heal = b.placement_heal
        assert heal.recheck and heal.recheck_at > 0.0
        probes = env.probes
        asyncio.run(hs.get_engine("model-b", activate=False))
        assert env.probes == probes, "a short reading is not re-taken before recheck_at"

    def test_a_process_scoped_reading_never_triggers_a_reload(self, monkeypatch):
        b, _env = self._partial(monkeypatch)
        monkeypatch.setattr(hs, "_resident_vram_hold", lambda engine: NEED)
        real = hs._switch_probe_vram

        async def _scoped(loop, budget):
            probe = await real(loop, budget)
            return dataclasses.replace(probe, process_scoped=True)

        monkeypatch.setattr(hs, "_switch_probe_vram", _scoped)
        b.placement_heal = b.placement_heal._replace(recheck_at=0.0)

        asyncio.run(hs.get_engine("model-b", activate=False))

        assert b.load_calls == 1 and b.placement_heal.recheck_at > 0.0

    def test_a_configured_partial_load_is_never_healed(self, monkeypatch):
        class _Configured(_SizedEngine):
            def load(self):
                super().load()
                self.gpu_sizing = dict(self.gpu_sizing, mode="configured")

        b = _Configured("model-b", (_PARTIAL, _FULL))
        env = _install(monkeypatch, {"model-b": b}, total=20 * GB)
        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        assert b.placement_heal is None
        asyncio.run(hs.get_engine("model-b", activate=False))
        assert b.load_calls == 1

    @staticmethod
    def _sized(total, model=12 * GB, kv=2 * GB, overhead=GB):
        class _Sized(_SizedEngine):
            def load(self):
                super().load()
                self.gpu_sizing.update(total_bytes=total, model_bytes=model,
                                       kv_bytes=kv, overhead_bytes=overhead)
        return _Sized("model-b", (_PARTIAL, _FULL))

    def test_a_model_larger_than_total_vram_never_reads_vram_again(self, monkeypatch):
        monkeypatch.setattr(hs, "_PLACEMENT_RECHECK_S", 0.0)
        monkeypatch.setattr(hs, "_resident_vram_hold", lambda engine: NEED)
        b = self._sized(total=15 * GB - 1)
        env = _install(monkeypatch, {"model-b": b}, total=20 * GB)
        monkeypatch.setattr(hs, "_engine_factory", env.factory)
        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))
        assert b.gpu_placement == _PARTIAL and b.placement_heal is None
        probes = env.probes

        got = asyncio.run(hs.get_engine("model-b", activate=False))

        assert got is b and b.load_calls == 1 and env.probes == probes

    def test_a_model_that_fits_total_vram_exactly_is_rechecked(self, monkeypatch):
        b = self._sized(total=15 * GB)
        env = _install(monkeypatch, {"model-b": b}, total=20 * GB)
        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))
        assert b.placement_heal.recheck

    @pytest.mark.parametrize("deferred, released", [(False, False), (True, True)])
    def test_a_blocker_or_unconfirmed_heal_is_kept_past_total_vram(
            self, monkeypatch, deferred, released):
        monkeypatch.setattr(hs, "_engines_lru", ["other", "m"])
        engine = SimpleNamespace(
            gpu_placement=dict(_PARTIAL), placement_heal="unset",
            gpu_sizing={"mode": "auto", "n_cpu_moe_auto": False, "total_bytes": 16 * GB,
                        "model_bytes": 30 * GB, "kv_bytes": GB, "overhead_bytes": GB})
        release = SimpleNamespace(released=released, expected=True)
        hs._record_placement_heal("m", engine, (), [release], allowed=True,
                                  deferred=deferred)
        heal = engine.placement_heal
        assert isinstance(heal, hs.PlacementHeal) and not heal.recheck
        assert heal.blockers == (frozenset({"other"}) if deferred else frozenset())
        assert heal.release_unconfirmed is not released

    @pytest.mark.parametrize("sizing", [
        {"total_bytes": None, "model_bytes": 30 * GB, "kv_bytes": GB, "overhead_bytes": GB},
        {"total_bytes": 16 * GB, "model_bytes": 0, "kv_bytes": 0, "overhead_bytes": 0},
        {"total_bytes": 16 * GB, "model_bytes": 30 * GB},
        {"total_bytes": True, "model_bytes": 30 * GB, "kv_bytes": GB, "overhead_bytes": GB},
    ])
    def test_an_incomplete_sizing_record_keeps_the_recheck(self, sizing):
        assert hs._full_placement_exceeds_total(sizing) is False

    def test_a_pin_taken_while_the_recheck_reads_vram_stops_the_reload(self, monkeypatch):
        b, _env = self._partial(monkeypatch)

        def _estimate_while_pinned(engine):
            engine.active_requests = 1
            return NEED

        monkeypatch.setattr(hs, "_resident_vram_hold", _estimate_while_pinned)
        b.placement_heal = b.placement_heal._replace(recheck_at=0.0)

        asyncio.run(hs.switch_engine("model-b", None, preempt=False))

        assert b.load_calls == 1 and b.unload_calls == 0 and b.loaded

    def test_an_inconclusive_probe_postpones_the_recheck(self, monkeypatch):
        b, env = self._partial(monkeypatch)
        stalled = probe_double(lambda: {"total": 20 * GB}, status=GPU_PROBE_TIMEOUT)
        monkeypatch.setattr("localm.discover.vram_capacity", stalled)
        b.placement_heal = b.placement_heal._replace(recheck_at=0.0)

        asyncio.run(hs.get_engine("model-b", activate=False))

        assert b.load_calls == 1 and b.placement_heal.recheck_at > 0.0


# --------------------------------------------------------------------------- #
#  Target too big even after eviction                                         #
# --------------------------------------------------------------------------- #

# A box where model-b's admission bar (NEED + HEADROOM) is above the whole
# device, so it cannot fit even with model-a evicted.
_TOO_SMALL = NEED + HEADROOM - 300 * MB


class _SizedResident(GatedEngine):
    """A resident whose backend sized its load itself with every layer on the
    GPU, holding *hold* bytes (``gpu_sizing`` model + KV + overhead)."""

    def __init__(self, display_name, *, hold=NEED, gate=False):
        super().__init__(display_name, gate=gate)
        self.gpu_sizing = {"mode": "auto", "model_bytes": hold - 2 * GB,
                           "kv_bytes": GB, "overhead_bytes": GB}
        self.gpu_placement = {"gpu_layers_offloaded": 32, "gpu_layers_total": 32,
                              "degraded": False}


class TestTooBigEvenAfterEviction:
    def test_an_explicit_switch_asks_before_evicting_anything(self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL)
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == _estimate_confirm("model-b", _TOO_SMALL, ["model-a"])
        assert a.unload_calls == 0 and a.loaded and a.unloading is False
        assert env.release_waits == [], "no eviction ran before asking"
        assert env.cancelled == [] and not b.loaded

    def test_cancel_keeps_the_current_model_loaded_and_active(self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL)
        monkeypatch.setattr(hs, "_default_model_name", "model-startup")
        _seat("model-a", a, active=True)

        asked = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert asked["status"] == "confirm_required"
        assert hs._engines == {"model-a": a} and hs._engines_lru == ["model-a"]
        assert hs._active_model_name == "model-a" and hs._engine is a
        assert hs._resolve_unnamed_model_name() == "model-a"

    def test_confirm_evicts_and_loads_the_target(self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL)
        _seat("model-a", a, active=True)

        asked = asyncio.run(hs.switch_engine("model-b", env.factory))
        assert asked["status"] == "confirm_required" and a.unload_calls == 0

        forced = asyncio.run(hs.switch_engine("model-b", env.factory, force=True))

        assert forced == {"status": "loaded", "model": "model-b"}
        assert a.unload_calls == 1 and _registered_anywhere("model-a") == set()
        assert hs._engines == {"model-b": b} and b.loaded
        assert hs._active_model_name == "model-b"

    def test_a_busy_model_is_waited_for_then_asked_about_without_evicting(
            self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL)
        _seat("model-a", a, active=True, busy=1)
        waited = []

        def _reply_finishes():
            waited.append(a.active_requests)
            a.active_requests = 0

        _flip_once_the_wait_starts(monkeypatch, _reply_finishes)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert waited == [1], "the switch waited for the reply"
        assert res == _estimate_confirm("model-b", _TOO_SMALL, ["model-a"])
        assert env.cancelled == [], "the reply was not cut"
        assert a.unload_calls == 0 and a.loaded
        assert hs._engines == {"model-a": a} and hs._active_model_name == "model-a"

    def test_a_target_that_fits_after_eviction_is_loaded_without_asking(
            self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b},
                       total=NEED + HEADROOM)
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == {"status": "loaded", "model": "model-b"}
        assert a.unload_calls == 1 and hs._active_model_name == "model-b"

    def test_an_api_routed_load_evicts_and_defers_to_the_backend(self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL)
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        assert res == {"status": "loaded", "model": "model-b"}
        assert a.unload_calls == 1 and hs._engines == {"model-b": b}

    def test_a_decline_after_an_eviction_remembers_the_evicted_active_model(
            self, monkeypatch):
        a = _SizedResident("model-a", hold=NEED + 2 * GB)
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL)
        monkeypatch.setattr(hs, "_default_model_name", "model-startup")
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["status"] == "confirm_required"
        assert a.unload_calls == 1, "the hold estimate said it would fit, so it evicted"
        assert hs._active_model_name is None
        assert hs._last_active_model_name == "model-a"
        assert hs._resolve_unnamed_model_name() == "model-a"

    def test_a_measured_hold_is_used_for_a_load_the_backend_did_not_size(
            self, monkeypatch):
        a = GatedEngine("model-a")
        a.gpu_sizing = {"mode": "configured", "layers": 99, "n_ctx": 4096}
        a.vram_load_bytes = NEED
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL)
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == _estimate_confirm("model-b", _TOO_SMALL, ["model-a"])
        assert a.unload_calls == 0 and hs._active_model_name == "model-a"

    def test_a_measured_hold_wins_over_the_sized_one(self, monkeypatch):
        a = _SizedResident("model-a", hold=NEED - 2 * GB)
        a.vram_load_bytes = NEED + 2 * GB
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL)
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["status"] == "confirm_required"
        assert a.unload_calls == 1, "the measured hold said it would fit, so it evicted"

    @pytest.mark.parametrize("unknown", [
        {"gpu_sizing": {"mode": "configured", "layers": 99, "n_ctx": 4096}},
        {"gpu_sizing": {"mode": "auto", "layers": 32, "n_ctx": 4096}},
        {"gpu_placement": {"gpu_layers_offloaded": 32, "gpu_layers_total": 32,
                           "degraded": True, "moe_cpu_layers": 24}},
    ], ids=["configured-layers", "auto-without-bytes", "experts-in-ram"])
    def test_an_unknown_hold_evicts_first_as_before(self, monkeypatch, unknown):
        a = _SizedResident("model-a")
        for key, value in unknown.items():
            setattr(a, key, value)
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL)
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["status"] == "confirm_required"
        assert a.unload_calls == 1

    @pytest.mark.parametrize("shared, peers", [
        (hs.SharedVramHolds(unknown=("embedding model",)), []),
        (hs.SharedVramHolds(), None),
        (hs.SharedVramHolds(), [0]),
        (hs.SharedVramHolds(), [2 * GB]),
    ], ids=["shared-model-hold-unknown", "peer-lookup-failed", "peer-without-estimate",
            "peer-holds-the-shortfall"])
    def test_vram_another_holder_may_free_evicts_first_as_before(
            self, monkeypatch, shared, peers):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL)
        monkeypatch.setattr(hs, "_shared_vram_holds", lambda *a: shared)
        monkeypatch.setattr(hs, "_peer_vram_holds", lambda: peers)
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["status"] == "confirm_required"
        assert a.unload_calls == 1

    def test_an_idle_media_runtime_evicts_first_as_before(self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL)
        monkeypatch.setattr("localm.vram.native_media_runtime_states",
                            lambda **k: {"native image/video worker": "idle"})
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["status"] == "confirm_required"
        assert a.unload_calls == 1

    def test_peer_holds_are_the_live_peers_with_a_model_on_this_load_s_gpus(
            self, monkeypatch):
        monkeypatch.setattr(hs, "_gpu_coord", {"instance_id": "me"})
        monkeypatch.setattr(hs, "_load_gpu_indices", lambda: {0})
        seen = []

        def _peers(*, exclude_self_id=None, **kwargs):
            seen.append(exclude_self_id)
            return [{"model": "x", "gpu_index": 0, "vram_estimate_bytes": 3 * GB},
                    {"model": "y", "gpu_index": None},
                    {"model": "z", "gpu_index": 1, "vram_estimate_bytes": GB},
                    {"model": None, "gpu_index": 0, "vram_estimate_bytes": GB}]

        monkeypatch.setattr("localm.gpu_registry.list_gpu_peers", _peers)

        assert hs._peer_vram_holds() == [3 * GB, 0]
        assert seen == ["me"]

    def test_peer_holds_without_coordination_or_on_a_failed_lookup(self, monkeypatch):
        assert hs._peer_vram_holds() == []

        def _broken(**kwargs):
            raise OSError("no route")

        monkeypatch.setattr(hs, "_gpu_coord", {"instance_id": "me"})
        monkeypatch.setattr("localm.gpu_registry.list_gpu_peers", _broken)
        assert hs._peer_vram_holds() is None

    def test_a_peer_too_small_to_matter_still_asks_first(self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL)
        monkeypatch.setattr(hs, "_peer_vram_holds", lambda: [100 * MB])
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == _estimate_confirm("model-b", _TOO_SMALL + 100 * MB, ["model-a"], peers=True)
        assert a.unload_calls == 0


# --------------------------------------------------------------------------- #
#  Shared embedding, reranker and speech models and media runtimes            #
# --------------------------------------------------------------------------- #

_SHARED_HOLD = 600 * MB


class _SharedBox:
    """The shared embedder, reranker and speech model and the native media
    runtimes of a simulated box, each holding VRAM the device reading counts.

    ``holds`` maps a kind to the bytes it holds while loaded; ``reported``
    overrides what its module's ``resident_vram_hold`` reports (None for an
    unknown hold). ``media`` maps a runtime's display name to its state, each
    holding ``_SHARED_HOLD``. ``events`` records every free and peer ask."""

    _MODULES = {"embedder": "localm.inference.embedder",
                "reranker": "localm.inference.reranker",
                "speech": "localm.inference.speech"}

    def __init__(self, monkeypatch, *, holds, reported=None, media=None):
        self.holds = dict(holds)
        self.loaded = set(self.holds)
        self.reported = dict(reported or {})
        self.media = dict(media or {})
        self.events = []
        for kind, mod in self._MODULES.items():
            monkeypatch.setattr(f"{mod}.resident_vram_hold",
                                lambda k=kind: self._hold(k))
        monkeypatch.setattr("localm.inference.embedder.loaded_dim",
                            lambda: 384 if "embedder" in self.loaded else None)
        monkeypatch.setattr("localm.inference.reranker.is_loaded",
                            lambda: "reranker" in self.loaded)
        monkeypatch.setattr("localm.inference.speech.is_loaded",
                            lambda: "speech" in self.loaded)
        monkeypatch.setattr("localm.inference.embedder.reset_embedder",
                            lambda force=True: self._reset("embedder"))
        monkeypatch.setattr("localm.inference.reranker.reset_reranker",
                            lambda force=True: self._reset("reranker"))
        monkeypatch.setattr("localm.inference.speech.reset_speech",
                            lambda force=True: self._reset("speech"))
        monkeypatch.setattr("localm.vram.native_media_runtime_states",
                            lambda **k: dict(self.media))
        monkeypatch.setattr("localm.vram.loaded_native_media_runtimes",
                            lambda **k: list(self.media))
        monkeypatch.setattr("localm.vram.stop_idle_native_media", self._stop_idle_media)

        def _ask_peer(**kwargs):
            self.events.append("ask-peer")
            return False

        monkeypatch.setattr(hs, "_attempt_cooperative_unload", _ask_peer)

    def _hold(self, kind):
        if kind not in self.loaded:
            return False, None
        return True, self.reported.get(kind, self.holds[kind])

    def _reset(self, kind):
        self.events.append(f"free-{kind}")
        was = kind in self.loaded
        self.loaded.discard(kind)
        return was

    def _stop_idle_media(self, **kwargs):
        from localm.vram import MEDIA_BUSY, MEDIA_STOPPED
        out = {}
        for name, state in list(self.media.items()):
            if state == "busy":
                out[name] = MEDIA_BUSY
            else:
                self.events.append(f"stop-{name}")
                del self.media[name]
                out[name] = MEDIA_STOPPED
        return out

    def taken(self):
        return (sum(self.holds[k] for k in self.loaded)
                + _SHARED_HOLD * len(self.media))


def _install_shared(monkeypatch, engines, *, total, **shared):
    """``_install`` on a box whose free reading also counts *shared*'s holds."""
    box = None

    def _reading():
        loaded = sum(1 for e in engines.values() if e.loaded)
        return {"total": total, "free": total - loaded * NEED - box.taken()}

    env = _install(monkeypatch, engines, total=total, reading=_reading)
    box = _SharedBox(monkeypatch, **shared)
    return env, box


class TestSharedModelsCountedBeforeEviction:
    @pytest.mark.parametrize("kind", ["embedder", "reranker", "speech"])
    def test_a_loaded_shared_model_is_counted_and_nothing_is_evicted(
            self, monkeypatch, kind):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env, box = _install_shared(monkeypatch, {"model-a": a, "model-b": b},
                                   total=_TOO_SMALL, holds={kind: _SHARED_HOLD})
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == _estimate_confirm("model-b", _TOO_SMALL, ["model-a"], shared=True)
        assert a.unload_calls == 0 and a.loaded and env.release_waits == []
        assert box.events == [], "nothing was freed before asking"
        assert box.loaded == {kind}
        assert hs._engines == {"model-a": a} and hs._active_model_name == "model-a"

    def test_cancel_keeps_the_chat_model_and_every_shared_model(self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env, box = _install_shared(
            monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL,
            holds={"embedder": _SHARED_HOLD, "reranker": 200 * MB, "speech": 0})
        monkeypatch.setattr(hs, "_default_model_name", "model-startup")
        _seat("model-a", a, active=True)

        asked = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert asked["status"] == "confirm_required"
        assert box.events == [] and box.loaded == {"embedder", "reranker", "speech"}
        assert hs._engines == {"model-a": a}
        assert hs._resolve_unnamed_model_name() == "model-a"

    def test_a_target_that_fits_once_the_embedder_is_freed_loads_without_asking(
            self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env, box = _install_shared(monkeypatch, {"model-a": a, "model-b": b},
                                   total=NEED + HEADROOM + 100 * MB,
                                   holds={"embedder": _SHARED_HOLD})
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == {"status": "loaded", "model": "model-b"}
        assert a.unload_calls == 1 and box.events == ["free-embedder"]

    def test_a_busy_media_runtime_asks_about_the_job_before_evicting(self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env, box = _install_shared(
            monkeypatch, {"model-a": a, "model-b": b}, total=_TOO_SMALL + _SHARED_HOLD,
            holds={"embedder": _SHARED_HOLD},
            media={"native image/video worker": "busy"})
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == hs.switch_admission.busy_media_confirm(
            "model-b", ["native image/video worker"])
        assert a.unload_calls == 0 and box.events == []
        assert box.loaded == {"embedder"}
        assert box.media == {"native image/video worker": "busy"}

    def test_confirm_evicts_frees_and_loads(self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env, box = _install_shared(monkeypatch, {"model-a": a, "model-b": b},
                                   total=_TOO_SMALL, holds={"embedder": _SHARED_HOLD})
        _seat("model-a", a, active=True)

        asked = asyncio.run(hs.switch_engine("model-b", env.factory))
        assert asked["status"] == "confirm_required" and box.events == []

        forced = asyncio.run(hs.switch_engine("model-b", env.factory, force=True))

        assert forced == {"status": "loaded", "model": "model-b"}
        assert a.unload_calls == 1 and "free-embedder" in box.events
        assert hs._engines == {"model-b": b} and hs._active_model_name == "model-b"

    @pytest.mark.parametrize("kind, label", [
        ("embedder", "embedding model"), ("reranker", "reranker model"),
        ("speech", "speech model")])
    def test_an_unknown_shared_hold_falls_back_and_says_so(
            self, monkeypatch, caplog, kind, label):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env, box = _install_shared(monkeypatch, {"model-a": a, "model-b": b},
                                   total=_TOO_SMALL, holds={kind: _SHARED_HOLD},
                                   reported={kind: None})
        _seat("model-a", a, active=True)

        with caplog.at_level("INFO", logger="localm"):
            res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["status"] == "confirm_required"
        assert a.unload_calls == 1, "it evicted and measured, as before"
        assert any(r.getMessage().startswith(
            "switch_engine: cannot estimate the VRAM free after eviction for "
            f"'model-b' (no VRAM figure for the {label})") for r in caplog.records)

    def test_an_idle_media_runtime_falls_back_and_says_so(self, monkeypatch, caplog):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env, box = _install_shared(monkeypatch, {"model-a": a, "model-b": b},
                                   total=_TOO_SMALL, holds={})
        _seat("model-a", a, active=True)
        monkeypatch.setattr("localm.vram.native_media_runtime_states",
                            lambda **k: {"native music runtime": "idle"})

        with caplog.at_level("INFO", logger="localm"):
            res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["status"] == "confirm_required" and a.unload_calls == 1
        assert any("(no VRAM figure for the native music runtime)" in r.getMessage()
                   for r in caplog.records)

    def test_an_unknown_chat_hold_falls_back_and_says_so(self, monkeypatch, caplog):
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env, box = _install_shared(monkeypatch, {"model-a": a, "model-b": b},
                                   total=_TOO_SMALL, holds={"embedder": _SHARED_HOLD})
        _seat("model-a", a, active=True)

        with caplog.at_level("INFO", logger="localm"):
            res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["status"] == "confirm_required" and a.unload_calls == 1
        assert any("(no VRAM figure for ['model-a'])" in r.getMessage()
                   for r in caplog.records)


class TestBusyReplyNothingFreedBeforeAsking:
    def test_the_reply_finishes_then_it_asks_with_nothing_freed(self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env, box = _install_shared(monkeypatch, {"model-a": a, "model-b": b},
                                   total=_TOO_SMALL, holds={"embedder": _SHARED_HOLD})
        monkeypatch.setattr(hs, "_peer_vram_holds", lambda: [])
        _seat("model-a", a, active=True, busy=1)

        def _reply_finishes():
            box.events.append("reply-finished")
            a.active_requests = 0

        _flip_once_the_wait_starts(monkeypatch, _reply_finishes)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == _estimate_confirm("model-b", _TOO_SMALL, ["model-a"], shared=True)
        assert box.events == ["reply-finished"], "no free or peer ask before asking"
        assert env.cancelled == [] and a.unload_calls == 0 and a.loaded
        assert box.loaded == {"embedder"}
        assert hs._engines == {"model-a": a} and hs._active_model_name == "model-a"

    def test_with_no_chat_model_loaded_the_embedder_is_not_freed_before_asking(
            self, monkeypatch):
        b = GatedEngine("model-b")
        env, box = _install_shared(monkeypatch, {"model-b": b}, total=_TOO_SMALL,
                                   holds={"embedder": _SHARED_HOLD})

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == _estimate_confirm("model-b", _TOO_SMALL, shared=True)
        assert box.events == [] and box.loaded == {"embedder"} and not b.loaded

    def test_an_idle_model_beside_a_busy_one_waits_for_the_reply_before_asking(
            self, monkeypatch):
        a = _SizedResident("model-a", hold=3 * GB)
        c = _SizedResident("model-c", hold=3 * GB)
        b = GatedEngine("model-b")
        engines = {"model-a": a, "model-c": c, "model-b": b}

        def _reading():
            loaded = sum(1 for e in (a, c) if e.loaded)
            return {"total": _TOO_SMALL, "free": _TOO_SMALL - loaded * 3 * GB}

        env = _install(monkeypatch, engines, total=_TOO_SMALL, reading=_reading)
        _knobs(monkeypatch, max_resident_models=3)
        _seat("model-a", a)
        _seat("model-c", c, active=True, busy=1)
        events = []

        def _reply_finishes():
            events.append("reply-finished")
            c.active_requests = 0

        _flip_once_the_wait_starts(monkeypatch, _reply_finishes)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res == _estimate_confirm("model-b", _TOO_SMALL, ["model-a", "model-c"])
        assert events == ["reply-finished"], "the reply was waited for first"
        assert a.unload_calls == 0 and c.unload_calls == 0 and env.cancelled == []

    def test_a_reply_still_running_after_the_wait_is_asked_about_and_kept(
            self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env, box = _install_shared(monkeypatch, {"model-a": a, "model-b": b},
                                   total=_TOO_SMALL, holds={"embedder": _SHARED_HOLD})
        _seat("model-a", a, active=True, busy=1)

        async def _still_busy(engine, **kwargs):
            return False

        monkeypatch.setattr(hs, "_wait_for_pin_clear", _still_busy)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["status"] == "confirm_required"
        assert "cuts off the reply" in res["detail"] and "'model-a'" in res["detail"]
        assert box.events == [] and env.cancelled == [] and a.unload_calls == 0
        assert a.active_requests == 1

    def test_a_busy_shared_model_is_not_counted_as_freed(self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env, box = _install_shared(monkeypatch, {"model-a": a, "model-b": b},
                                   total=NEED + HEADROOM + 100 * MB,
                                   holds={"embedder": _SHARED_HOLD},
                                   reported={"embedder": 0})
        _seat("model-a", a, active=True)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["status"] == "confirm_required"
        assert a.unload_calls == 0 and box.events == []

    def test_a_non_explicit_load_still_frees_the_embedder_first(self, monkeypatch):
        a = _SizedResident("model-a")
        b = GatedEngine("model-b")
        env, box = _install_shared(monkeypatch, {"model-a": a, "model-b": b},
                                   total=_TOO_SMALL, holds={"embedder": _SHARED_HOLD})
        _seat("model-a", a, active=True, busy=1)

        def _reply_finishes():
            a.active_requests = 0

        _flip_once_the_wait_starts(monkeypatch, _reply_finishes)

        res = asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

        assert res == {"status": "loaded", "model": "model-b"}
        assert box.events[0] == "free-embedder"


# --------------------------------------------------------------------------- #
#  The unload_for_room setting                                                #
# --------------------------------------------------------------------------- #

class TestUnloadPolicy:
    """At the default 10 GB with model-a resident, model-b does not fit beside
    it, so the setting decides whether model-a is unloaded."""

    def _setup(self, monkeypatch, policy):
        import localm.config as cfg
        real = cfg.load_config
        monkeypatch.setattr("localm.config.load_config",
                            lambda *a, **k: {**real(*a, **k), "unload_for_room": policy})
        a = GatedEngine("model-a")
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True)
        return a, b, env

    def _switch(self, env, **kw):
        return asyncio.run(hs.switch_engine("model-b", env.factory, **kw))

    def test_always_unloads_the_idle_model_without_asking(self, monkeypatch):
        a, b, env = self._setup(monkeypatch, "always")

        res = self._switch(env)

        assert res["status"] == "loaded"
        assert not a.loaded and a.unload_calls == 1 and b.loaded

    def test_ask_asks_an_explicit_switch_and_unloads_nothing(self, monkeypatch):
        a, b, env = self._setup(monkeypatch, "ask")

        res = self._switch(env)

        assert res["status"] == "confirm_required" and res["reason"] == "unload_ask"
        assert res["unloaded"] == ["model-a"]
        assert res["detail"] == "Loading 'model-b' unloads 'model-a'."
        assert a.loaded and a.unload_calls == 0 and not b.loaded

    def test_ask_confirmed_unloads_and_loads(self, monkeypatch):
        a, b, env = self._setup(monkeypatch, "ask")

        res = self._switch(env, force=True)

        assert res["status"] == "loaded"
        assert not a.loaded and b.loaded

    def test_ask_never_unloads_for_a_load_nobody_can_be_asked_about(self, monkeypatch):
        a, b, env = self._setup(monkeypatch, "ask")

        res = self._switch(env, preempt=False, activate=False)

        assert res["status"] == "loaded"
        assert a.loaded and a.unload_calls == 0 and b.loaded

    def test_never_offers_the_choice_on_an_explicit_switch(self, monkeypatch):
        a, b, env = self._setup(monkeypatch, "never")

        res = self._switch(env)

        assert res["status"] == "confirm_required" and res["reason"] == "unload_choice"
        assert res["unloaded"] == ["model-a"]
        assert res["free_mb"] == (10 * GB - NEED) // MB
        assert a.loaded and not b.loaded

    @pytest.mark.parametrize("policy, cap, asks", [("never", None, False), ("ask", None, False), ("ask", 1, True)])
    def test_a_model_on_other_cards_is_named_only_for_the_number_of_models(self, monkeypatch, policy, cap, asks):
        a, b, env = self._setup(monkeypatch, policy)
        monkeypatch.setattr(hs.residency, "on_other_cards", lambda engines: frozenset({"model-a"}))
        monkeypatch.setattr(hs.residency, "resident_cap", lambda cfg=None: cap)

        res = self._switch(env)

        assert (res.get("unloaded") == ["model-a"]) is asks and a.loaded and a.unload_calls == 0

    def test_both_reasons_are_named_in_one_question(self, monkeypatch):
        import localm.config as cfg
        real = cfg.load_config
        monkeypatch.setattr("localm.config.load_config",
                            lambda *a, **k: {**real(*a, **k), "unload_for_room": "ask"})
        here, elsewhere, new = (GatedEngine(n) for n in ("here", "elsewhere", "model-b"))
        env = _install(monkeypatch, {"here": here, "elsewhere": elsewhere, "model-b": new},
                       reading=lambda: {"total": 10 * GB, "free": 1 * GB if here.loaded else 10 * GB})
        _seat("elsewhere", elsewhere)
        _seat("here", here, active=True)
        monkeypatch.setattr(hs.residency, "on_other_cards", lambda engines: frozenset({"elsewhere"}))
        monkeypatch.setattr(hs.residency, "resident_cap", lambda cfg=None: 2)
        monkeypatch.setattr(hs, "_resident_vram_hold", lambda engine: 9 * GB)

        res = self._switch(env)

        assert res["reason"] == "unload_ask" and res["unloaded"] == ["here", "elsewhere"]

    def test_never_with_keep_others_loads_beside(self, monkeypatch):
        a, b, env = self._setup(monkeypatch, "never")

        res = self._switch(env, keep_others=True)

        assert res["status"] == "loaded"
        assert a.loaded and a.unload_calls == 0 and b.loaded
        assert hs._active_model_name == "model-b"

    def test_never_with_force_unloads_for_this_load_only(self, monkeypatch):
        a, b, env = self._setup(monkeypatch, "never")

        res = self._switch(env, force=True)

        assert res["status"] == "loaded"
        assert not a.loaded and b.loaded

    def test_keep_others_loads_beside_whatever_the_setting(self, monkeypatch):
        a, b, env = self._setup(monkeypatch, "always")

        res = self._switch(env, keep_others=True)

        assert res["status"] == "loaded"
        assert a.loaded and b.loaded

    def test_never_loads_beside_for_a_load_that_is_not_a_switch(self, monkeypatch):
        a, b, env = self._setup(monkeypatch, "never")

        res = self._switch(env, preempt=False, activate=False)

        assert res["status"] == "loaded"
        assert a.loaded and b.loaded


class TestPeerModelsAreNeverUnloadedSilently:
    def _setup(self, monkeypatch):
        b = GatedEngine("model-b")
        env = _install(monkeypatch, {"model-b": b}, total=4 * GB)
        asked = []

        def _ask(**kw):
            asked.append(kw)
            return len(asked) == 1

        monkeypatch.setattr(hs, "_peer_model_names", lambda: ["'big' (port 9000)"])
        monkeypatch.setattr(hs, "_peer_vram_holds", lambda: [3 * GB])
        monkeypatch.setattr(hs, "_attempt_cooperative_unload", _ask)
        return b, env, asked

    def test_an_explicit_switch_asks_naming_the_instance(self, monkeypatch):
        b, env, asked = self._setup(monkeypatch)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["status"] == "confirm_required" and res["reason"] == "unload_ask"
        assert res["peers"] == ["'big' (port 9000)"]
        assert "'big' (port 9000) of another localm instance" in res["detail"]
        assert asked == [] and not b.loaded

    def test_a_confirmed_switch_asks_the_instance(self, monkeypatch):
        b, env, asked = self._setup(monkeypatch)

        asyncio.run(hs.switch_engine("model-b", env.factory, force=True))

        assert len(asked) >= 1

    def test_a_load_that_is_not_a_switch_never_asks_the_instance(self, monkeypatch):
        b, env, asked = self._setup(monkeypatch)

        res = asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False,
                                           activate=False))

        assert res["status"] == "loaded" and asked == []


class TestUnloadPolicyWithExpertsInRam:
    """model-b is a Mixture-of-Experts model that fits beside model-a with its
    experts in system RAM but would keep every expert on the GPU alone."""

    def _setup(self, monkeypatch, policy):
        import localm.config as cfg
        real = cfg.load_config
        monkeypatch.setattr("localm.config.load_config",
                            lambda *a, **k: {**real(*a, **k), "unload_for_room": policy})
        a = GatedEngine("model-a")
        b = _MoeSizedEngine("model-b", 9 * GB, 2 * GB)
        env = _install(monkeypatch, {"model-a": a, "model-b": b})
        _seat("model-a", a, active=True)
        return a, b, env

    def test_ask_offers_the_choice_naming_the_full_figure(self, monkeypatch):
        a, b, env = self._setup(monkeypatch, "ask")

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["reason"] == "unload_choice" and res["fits_with_experts_in_ram"] is True
        assert res["unloaded"] == ["model-a"]
        assert res["full_mb"] == 9 * 1024
        assert "to keep every expert on the GPU" in res["detail"]
        assert a.loaded and b.load_calls == 0

    def test_never_loads_beside_without_asking(self, monkeypatch):
        a, b, env = self._setup(monkeypatch, "never")

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["status"] == "loaded"
        assert a.loaded and b.load_calls == 1

    def test_ask_for_a_load_nobody_can_be_asked_about_loads_beside(self, monkeypatch):
        a, b, env = self._setup(monkeypatch, "ask")

        res = asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False,
                                           activate=False))

        assert res["status"] == "loaded"
        assert a.loaded and b.load_calls == 1


def test_a_switch_does_not_commit_an_engine_whose_backend_plugin_left(monkeypatch):
    from localm.inference import backend_registry
    monkeypatch.setattr(backend_registry, "_DESCRIPTORS", [])

    class _Orphan(GatedEngine):
        backend_plugin = "gone"

    b = _Orphan("model-b")
    env = _install(monkeypatch, {"model-b": b}, total=12 * GB)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False,
                                     activate=False))
    assert exc.value.status_code == 503
    assert "was disabled while it loaded" in exc.value.detail
    assert "model-b" not in hs._engines and not b.loaded
