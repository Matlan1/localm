# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ACE-Step v1 worker is a third native media runtime: listed, stopped by the
other engine's job when the card is short, and stopping the other engine for its own."""

from __future__ import annotations

import ast
import inspect

import pytest

from localm import vram
from localm.discover import FREE_SCOPE_DEVICE
from localm.media.acestep_v1 import shared as v1_shared
from localm.media.koboldcpp import server as kobold_server

GB = 1024 ** 3
V1_NAME = "native ACE-Step v1 music worker"


class _Job:
    def __init__(self):
        self.lines = []
        self.cancel_requested = False

    def push(self, ev):
        self.lines.append(ev["text"])

    def mark_outcome(self, status):
        pass


class _Both:
    """Fake the KoboldCpp server and the v1 worker at their module functions."""

    def __init__(self, monkeypatch, *, kobold=False, v1=False):
        self.kobold, self.v1, self.calls = kobold, v1, []

        def kobold_stop(cancel_check=None):
            self.calls.append("koboldcpp")
            self.kobold = False

        def v1_free(cancel_check=None):
            self.calls.append("acestep_v1")
            self.v1 = False
            return True

        monkeypatch.setattr(kobold_server, "running_pid", lambda: 11 if self.kobold else None)
        monkeypatch.setattr(kobold_server, "stop", kobold_stop)
        monkeypatch.setattr(v1_shared, "worker_pid", lambda: 22 if self.v1 else None)
        monkeypatch.setattr(v1_shared, "free", v1_free)
        monkeypatch.setattr(v1_shared, "is_busy", lambda: False)
        monkeypatch.setattr(kobold_server, "is_busy", lambda: False)


def _release(job, label, settings):
    return vram.release_other_native_media(
        job, dict({"backend": "native", "vram_estimate_bytes": 12 * GB}, **settings), label,
        read_reading=lambda: (4 * GB, True, FREE_SCOPE_DEVICE), read_free=lambda: 64 * GB)


def test_v1_job_stops_a_resident_koboldcpp_server(monkeypatch):
    rt = _Both(monkeypatch, kobold=True, v1=True)
    out = _release(_Job(), "music", {"native_engine": "acestep_v1"})
    assert rt.calls == ["koboldcpp"]
    assert out == ["koboldcpp"]


def test_kobold_job_stops_a_resident_v1_worker(monkeypatch):
    rt = _Both(monkeypatch, kobold=True, v1=True)
    out = _release(_Job(), "music", {"native_engine": "koboldcpp"})
    assert rt.calls == ["acestep_v1"]
    assert out == ["acestep_v1"]


def test_a_music_job_without_an_engine_keeps_the_koboldcpp_default(monkeypatch):
    rt = _Both(monkeypatch, kobold=True, v1=True)
    _release(_Job(), "music", {})
    assert rt.calls == ["acestep_v1"]


def test_runtime_states_list_the_third_runtime(monkeypatch):
    _Both(monkeypatch, v1=True)
    assert vram.native_media_runtime_states() == {V1_NAME: "idle"}
    assert V1_NAME in vram.loaded_native_media_runtimes()


def test_media_runtimes_route_has_idle_seconds_for_every_runtime():
    from localm.plugins.gui.routes import media_runtimes
    idle = media_runtimes._idle_seconds()
    assert set(idle) == set(vram._NATIVE_RUNTIME_NAME.values())
    assert idle[V1_NAME] == v1_shared.IDLE_UNLOAD_SECONDS


def test_stop_idle_native_media_stops_the_v1_worker(monkeypatch):
    rt = _Both(monkeypatch, v1=True)
    monkeypatch.setattr(v1_shared, "free_if_idle", lambda: rt.calls.append("v1") or True)
    assert vram.stop_idle_native_media() == {V1_NAME: vram.MEDIA_STOPPED}
    assert rt.calls == ["v1"]


def test_koboldcpp_is_an_explicit_branch_not_the_default():
    tree = ast.parse(inspect.getsource(vram._runtime_ops))
    keys = {n.comparators[0].value for n in ast.walk(tree)
            if isinstance(n, ast.Compare) and isinstance(n.comparators[0], ast.Constant)
            and isinstance(n.comparators[0].value, str)}
    assert {"sdcpp", "acestep_v1", "koboldcpp"} <= keys
    with pytest.raises(KeyError):
        vram._runtime_ops("nonsense")
