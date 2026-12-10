# SPDX-License-Identifier: AGPL-3.0-or-later
"""An explicit model switch asks before it loads a model whose weights the CPU
reads while generating do not fit the free system RAM, and names a sibling
localm instance that already holds the same model.

The placement an engine reports is the real ``GgufBackend.predict_placement``
of a GGUF file built byte by byte (the code a load sizes itself with); only the
VRAM and RAM readings are patched. ``switch_engine`` itself runs unpatched on
the simulated box of the transition matrix."""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import patch

import pytest

from localm.inference import http_server as hs
from localm.inference import switch_admission as sa
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp._sizing import HOST_RAM_HEADROOM_BYTES
from tests.test_eviction_victim_race import GatedEngine
from tests.test_moe_auto_placement import _backend, _free_fitting, _moe_model
from tests.test_switch_engine_transition_matrix import (  # noqa: F401
    GB,
    NEED,
    _fresh_switch_state,
    _install,
    _seat,
)
from tests.test_vram_eviction_safety import _knobs

PLENTY_RAM = 10 ** 12


class PlacingEngine(GatedEngine):
    """A fake engine whose ``predict_placement`` is a real GGUF backend's, under
    the VRAM, RAM and commit readings the test sets (*commit_available* None:
    no commit room reading, as off Windows); it records the free VRAM the
    server asked it to predict with (``seen_free``)."""

    def __init__(self, display_name, backend, *, free, ram_available, commit_available=None):
        super().__init__(display_name)
        self.backend = backend
        self.free = free
        self.ram_available = ram_available
        self.commit_available = commit_available
        self.predicted = 0
        self.seen_free = []
        self.load_calls = 0

    def load(self):
        self.load_calls += 1
        super().load()

    def predict_placement(self, *args):
        self.predicted += 1
        self.seen_free.append(args[0] if args else None)
        with patch.object(GgufBackend, "_split_free_total_bytes",
                          return_value=(None, None, 0)), \
                patch.object(GgufBackend, "_free_vram_bytes", return_value=self.free), \
                patch.object(GgufBackend, "_total_vram_bytes", return_value=10 ** 12), \
                patch.object(GgufBackend, "_VRAM_OVERHEAD_BYTES", 10_000), \
                patch.object(GgufBackend, "_layers_reach_a_gpu", return_value=True), \
                patch.object(GgufBackend, "_commit_reading", return_value=self.commit_available):
            return self.backend.predict_placement(
                self.free, 10 ** 12, self.ram_available, PLENTY_RAM)


def _engine(tmp_path, *, ram_available, commit_available=None):
    """An engine whose placement keeps the experts of 4 layers in system RAM
    (every layer on the GPU), with *ram_available* RAM free and
    *commit_available* bytes the machine can still commit."""
    backend = _backend(_moe_model(tmp_path))
    return PlacingEngine("model-b", backend, free=_free_fitting(backend, 4),
                         ram_available=ram_available, commit_available=commit_available)


def _read_bytes(tmp_path) -> int:
    placement = _engine(tmp_path, ram_available=PLENTY_RAM).predict_placement()
    assert placement["reads_from_disk"] is False and placement["n_cpu_moe"] == 4
    return placement["cpu_read_bytes"]


def _switch(monkeypatch, engine, **kw):
    env = _install(monkeypatch, {"model-b": engine}, total=100 * 1024 ** 3)
    return env, asyncio.run(hs.switch_engine("model-b", env.factory, **kw))


class TestExplicitSwitch:
    def test_asks_when_the_weights_the_cpu_reads_do_not_fit_free_ram(
            self, monkeypatch, tmp_path):
        read = _read_bytes(tmp_path)
        free_ram = read + HOST_RAM_HEADROOM_BYTES - 1
        engine = _engine(tmp_path, ram_available=free_ram)

        env, res = _switch(monkeypatch, engine)

        host = engine.predict_placement()["host_bytes"]
        short = sa.RamShortfall(read_bytes=read, host_bytes=host, available=free_ram,
                                headroom=HOST_RAM_HEADROOM_BYTES)
        assert res == sa.ram_short_confirm("model-b", short)
        assert res["status"] == "confirm_required" and res["reason"] == "ram_short"
        assert res["ram_floor_mb"] == HOST_RAM_HEADROOM_BYTES // 1024 ** 2
        assert engine.load_calls == 0 and not engine.loaded
        assert "model-b" not in hs._engines

    def test_weights_the_machine_can_still_commit_are_read_without_asking(
            self, monkeypatch, tmp_path):
        read = _read_bytes(tmp_path)
        engine = _engine(tmp_path, ram_available=read + HOST_RAM_HEADROOM_BYTES - 1,
                         commit_available=PLENTY_RAM)

        env, res = _switch(monkeypatch, engine)

        assert engine.predict_placement()["mmap"] == "fits_commit"
        assert res["status"] == "loaded" and engine.load_calls == 1

    def test_loads_when_the_weights_fit_free_ram_with_the_floor_to_spare(
            self, monkeypatch, tmp_path):
        read = _read_bytes(tmp_path)
        engine = _engine(tmp_path, ram_available=read + HOST_RAM_HEADROOM_BYTES)

        env, res = _switch(monkeypatch, engine)

        assert res["status"] == "loaded"
        assert engine.load_calls == 1 and engine.predicted == 1

    @pytest.mark.parametrize("other", [{}, {"force": True}, {"keep_others": True}])
    def test_the_answered_question_goes_ahead_and_says_why_in_the_log(
            self, monkeypatch, tmp_path, caplog, other):
        read = _read_bytes(tmp_path)
        engine = _engine(tmp_path, ram_available=read)

        with caplog.at_level(logging.WARNING, logger="localm"):
            env, res = _switch(monkeypatch, engine, ram_ok=True, **other)

        assert res["status"] == "loaded" and engine.load_calls == 1
        assert any("on the user's confirmation" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("other", [{"force": True}, {"keep_others": True}])
    def test_an_answer_to_another_question_does_not_answer_this_one(
            self, monkeypatch, tmp_path, other):
        read = _read_bytes(tmp_path)
        engine = _engine(tmp_path, ram_available=read)

        env, res = _switch(monkeypatch, engine, **other)

        assert res["reason"] == "ram_short" and engine.load_calls == 0

    def test_a_load_that_is_not_an_explicit_switch_is_left_to_the_backend(
            self, monkeypatch, tmp_path):
        read = _read_bytes(tmp_path)
        engine = _engine(tmp_path, ram_available=read)

        env, res = _switch(monkeypatch, engine, preempt=False)

        assert res["status"] == "loaded" and engine.load_calls == 1
        assert engine.predicted == 0

    def test_ram_that_cannot_be_read_admits_the_load(self, monkeypatch, tmp_path):
        engine = _engine(tmp_path, ram_available=None)

        with patch("localm.sysstats.system_ram", return_value=(None, None)):
            env, res = _switch(monkeypatch, engine)

        assert res["status"] == "loaded" and engine.load_calls == 1

    def test_a_placement_that_cannot_be_predicted_admits_the_load(
            self, monkeypatch, tmp_path, caplog):
        engine = _engine(tmp_path, ram_available=0)

        def _boom(*args):
            raise OSError("model file vanished")

        engine.predict_placement = _boom

        with caplog.at_level(logging.WARNING, logger="localm"):
            env, res = _switch(monkeypatch, engine)

        assert res["status"] == "loaded" and engine.load_calls == 1
        assert any("free RAM is not checked" in r.getMessage() for r in caplog.records)

    def test_an_engine_that_cannot_predict_is_admitted_as_before(self, monkeypatch):
        engine = GatedEngine("model-b")

        env, res = _switch(monkeypatch, engine)

        assert res["status"] == "loaded"

    def test_a_sibling_instance_holding_the_same_model_is_named(
            self, monkeypatch, tmp_path):
        read = _read_bytes(tmp_path)
        engine = _engine(tmp_path, ram_available=read)
        monkeypatch.setattr(hs, "_gpu_coord", {"instance_id": "me"})
        asked = {}

        def _find_offer(canonical, aliases, **kwargs):
            asked.update(canonical=canonical, **kwargs)
            return {"instance_id": "other", "port": 8642, "model": "model-b",
                    "matched_model": "model-b"}

        monkeypatch.setattr("localm.peer_routing.find_offer", _find_offer)

        env, res = _switch(monkeypatch, engine)

        assert res["reason"] == "ram_short"
        assert res["peers"] == ["'model-b' (port 8642)"]
        assert "use that copy instead of loading a second one" in res["detail"]
        assert asked["canonical"] == "model-b" and asked["exclude_self_id"] == "me"
        assert engine.load_calls == 0

    def test_without_a_sibling_the_question_names_none(self, monkeypatch, tmp_path):
        read = _read_bytes(tmp_path)
        engine = _engine(tmp_path, ram_available=read)
        monkeypatch.setattr(hs, "_gpu_coord", {"instance_id": "me"})
        monkeypatch.setattr("localm.peer_routing.find_offer", lambda *a, **k: None)

        env, res = _switch(monkeypatch, engine)

        assert res["peers"] == [] and "another localm instance" not in res["detail"]

    def test_a_failed_peer_lookup_still_asks_the_question(self, monkeypatch, tmp_path):
        read = _read_bytes(tmp_path)
        engine = _engine(tmp_path, ram_available=read)
        monkeypatch.setattr(hs, "_gpu_coord", {"instance_id": "me"})

        def _down(*args, **kwargs):
            raise OSError("registry unreadable")

        monkeypatch.setattr("localm.peer_routing.find_offer", _down)

        env, res = _switch(monkeypatch, engine)

        assert res["reason"] == "ram_short" and res["peers"] == []


class TestNothingIsUnloadedBeforeTheAnswer:
    """The box holds one idle resident model; the new model fits only after it
    is evicted (10 GB total, one model fits), and its weights then do not fit
    free RAM."""

    @staticmethod
    def _boxed(monkeypatch, tmp_path, **knobs):
        victim = GatedEngine("model-a")
        victim.vram_load_bytes = 6 * GB
        read = _read_bytes(tmp_path)
        engine = _engine(tmp_path, ram_available=read)
        env = _install(monkeypatch, {"model-a": victim, "model-b": engine})
        if knobs:
            _knobs(monkeypatch, **knobs)
        _seat("model-a", victim, active=True)
        return victim, engine, env

    def test_declining_leaves_the_resident_model_loaded(self, monkeypatch, tmp_path):
        victim, engine, env = self._boxed(monkeypatch, tmp_path)

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["reason"] == "ram_short"
        assert victim.loaded and victim.unload_calls == 0
        assert hs._engines == {"model-a": victim}
        assert hs._active_model_name == "model-a"
        assert engine.load_calls == 0

    def test_the_placement_is_predicted_with_the_vram_the_eviction_would_free(
            self, monkeypatch, tmp_path):
        victim, engine, env = self._boxed(monkeypatch, tmp_path)

        asyncio.run(hs.switch_engine("model-b", env.factory))

        assert engine.seen_free == [10 * GB - NEED + 6 * GB]

    def test_answering_then_evicts_and_loads(self, monkeypatch, tmp_path):
        victim, engine, env = self._boxed(monkeypatch, tmp_path)

        res = asyncio.run(hs.switch_engine("model-b", env.factory, ram_ok=True))

        assert res["status"] == "loaded" and engine.load_calls == 1
        assert victim.unload_calls == 1 and "model-a" not in hs._engines

    def test_the_answer_does_not_make_the_switch_unload_under_the_never_policy(
            self, monkeypatch, tmp_path):
        victim, engine, env = self._boxed(monkeypatch, tmp_path, unload_for_room="never")

        res = asyncio.run(hs.switch_engine("model-b", env.factory, ram_ok=True))

        assert res["reason"] == "unload_choice"
        assert victim.loaded and victim.unload_calls == 0
        assert engine.load_calls == 0

    def test_the_never_policy_plans_no_eviction(self, monkeypatch, tmp_path):
        victim, engine, env = self._boxed(monkeypatch, tmp_path, unload_for_room="never")

        res = asyncio.run(hs.switch_engine("model-b", env.factory))

        assert res["reason"] == "ram_short"
        assert engine.seen_free == [None]
        assert victim.loaded and victim.unload_calls == 0


class TestPureDecisions:
    def test_a_placement_that_reads_from_disk_is_a_shortfall(self):
        placement = {"reads_from_disk": True, "cpu_read_bytes": 17 * 1024 ** 3,
                     "host_bytes": 18 * 1024 ** 3, "ram_available": 700 * 1024 ** 2}
        short = sa.ram_shortfall(placement, HOST_RAM_HEADROOM_BYTES)
        assert short == sa.RamShortfall(17 * 1024 ** 3, 18 * 1024 ** 3,
                                        700 * 1024 ** 2, HOST_RAM_HEADROOM_BYTES)
        assert short.need_bytes == 19 * 1024 ** 3

    @pytest.mark.parametrize("placement", [
        None, "x", {}, {"reads_from_disk": False, "cpu_read_bytes": 5, "ram_available": 1},
        {"reads_from_disk": True, "cpu_read_bytes": 5, "ram_available": None},
        {"reads_from_disk": True, "cpu_read_bytes": None, "ram_available": 1},
        {"reads_from_disk": True, "cpu_read_bytes": 0, "ram_available": 1},
        {"reads_from_disk": True, "cpu_read_bytes": True, "ram_available": 1},
    ])
    def test_anything_else_is_admitted(self, placement):
        assert sa.ram_shortfall(placement, HOST_RAM_HEADROOM_BYTES) is None

    def test_the_question_carries_the_figures_in_megabytes(self):
        short = sa.RamShortfall(17 * 1024 ** 3, 18 * 1024 ** 3, 700 * 1024 ** 2,
                                2 * 1024 ** 3)
        res = sa.ram_short_confirm("m", short, ["'m' (port 1)"])
        assert (res["ram_free_mb"], res["ram_need_mb"], res["ram_read_mb"],
                res["ram_floor_mb"]) == (700, 19 * 1024, 17 * 1024, 2048)
        assert "needs about 19456 MB free and about 700 MB is free" in res["detail"]
