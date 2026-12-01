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
    _fresh_switch_state,
    _install,
)

PLENTY_RAM = 10 ** 12


class PlacingEngine(GatedEngine):
    """A fake engine whose ``predict_placement`` is a real GGUF backend's, under
    the VRAM and RAM readings the test sets."""

    def __init__(self, display_name, backend, *, free, ram_available):
        super().__init__(display_name)
        self.backend = backend
        self.free = free
        self.ram_available = ram_available
        self.predicted = 0
        self.load_calls = 0

    def load(self):
        self.load_calls += 1
        super().load()

    def predict_placement(self, *args):
        self.predicted += 1
        with patch.object(GgufBackend, "_split_free_total_bytes",
                          return_value=(None, None, 0)), \
                patch.object(GgufBackend, "_free_vram_bytes", return_value=self.free), \
                patch.object(GgufBackend, "_total_vram_bytes", return_value=10 ** 12), \
                patch.object(GgufBackend, "_VRAM_OVERHEAD_BYTES", 10_000), \
                patch.object(GgufBackend, "_layers_reach_a_gpu", return_value=True):
            return self.backend.predict_placement(
                self.free, 10 ** 12, self.ram_available, PLENTY_RAM)


def _engine(tmp_path, *, ram_available):
    """An engine whose placement keeps the experts of 4 layers in system RAM
    (every layer on the GPU), with *ram_available* RAM free."""
    backend = _backend(_moe_model(tmp_path))
    return PlacingEngine("model-b", backend, free=_free_fitting(backend, 4),
                         ram_available=ram_available)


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

    def test_loads_when_the_weights_fit_free_ram_with_the_floor_to_spare(
            self, monkeypatch, tmp_path):
        read = _read_bytes(tmp_path)
        engine = _engine(tmp_path, ram_available=read + HOST_RAM_HEADROOM_BYTES)

        env, res = _switch(monkeypatch, engine)

        assert res["status"] == "loaded"
        assert engine.load_calls == 1 and engine.predicted == 1

    @pytest.mark.parametrize("answer", [{"force": True}, {"keep_others": True}])
    def test_a_confirmed_load_goes_ahead_and_says_why_in_the_log(
            self, monkeypatch, tmp_path, caplog, answer):
        read = _read_bytes(tmp_path)
        engine = _engine(tmp_path, ram_available=read)

        with caplog.at_level(logging.WARNING, logger="localm"):
            env, res = _switch(monkeypatch, engine, **answer)

        assert res["status"] == "loaded" and engine.load_calls == 1
        assert any("on the user's confirmation" in r.getMessage() for r in caplog.records)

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
