# SPDX-License-Identifier: AGPL-3.0-or-later
"""A test that starts the VRAM probe cannot leave its thread running.

The probe reads the config, which creates the data folder from the module-level
paths. A thread still running when the next test patches those paths created
``<tmp>/.localm/models`` there. ``sysstats._reset_vram_probe_cache`` (run by the
autouse fixture in ``tests/conftest.py`` around every test) waits for the probe
threads, so the next test starts with none alive.
"""

from __future__ import annotations

import threading

import pytest

from localm import config as cfg
from localm import sysstats


@pytest.fixture
def held_probe(monkeypatch):
    """A probe that blocks until released, then reads the config like the real one."""
    release = threading.Event()
    reads: list = []

    def refresh():
        release.wait(30)
        reads.append(cfg.load_config())
        return None, None

    monkeypatch.setattr(sysstats, "_refresh_vram", refresh)
    monkeypatch.setattr(sysstats, "_quick_vram", lambda: {})
    yield release, reads
    release.set()


def probe_threads():
    return [t for t in threading.enumerate() if t.name == "localm-vram-probe"]


def test_reset_waits_for_a_running_probe(held_probe, monkeypatch, tmp_path):
    release, reads = held_probe
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path / "first" / ".localm")
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path / "first" / ".localm" / "models")
    sysstats._vram()
    assert probe_threads()
    threading.Timer(0.3, release.set).start()
    sysstats._reset_vram_probe_cache()
    assert probe_threads() == []
    assert reads, "the probe never reached the config read"


def test_reset_names_a_probe_that_will_not_end(held_probe, monkeypatch):
    release, _ = held_probe
    sysstats._vram()
    with monkeypatch.context() as m, pytest.raises(RuntimeError, match="localm-vram-probe"):
        m.setattr(sysstats, "_VRAM_PROBE_JOIN_S", 0.2)
        sysstats._reset_vram_probe_cache()
    release.set()
    sysstats._reset_vram_probe_cache()
    assert probe_threads() == []


def test_a_finished_probe_leaves_no_bookkeeping(monkeypatch):
    monkeypatch.setattr(sysstats, "_refresh_vram", lambda: (None, None))
    monkeypatch.setattr(sysstats, "_quick_vram", lambda: {})
    sysstats._vram()
    sysstats._reset_vram_probe_cache()
    assert sysstats._vram_probe_threads == set()
