# SPDX-License-Identifier: AGPL-3.0-or-later
"""An update of localm waits for another ComfyUI update or removal instead of giving up."""
from __future__ import annotations

import os
import sys

import pytest

from localm import config as cfg
from localm import storekit
from localm.media import managed_comfy as mc
from localm.update_mechanism import window

LINE = "Waiting for another ComfyUI update or removal to finish..."


@pytest.fixture
def other(tmp_path, monkeypatch):
    """The managed-checkout lock, held as another process holds it."""
    home = tmp_path / ".localm"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(mc, "_LOCK_RETRY_S", 0.01)
    held = storekit.take_process_lock(mc._update_lock_path(), mc._lock_holder_pid)
    assert held is not None
    yield held
    held.release()
    mc._release_update_lock()


def test_without_waiting_a_held_lock_is_refused(other):
    acquired, why = mc._acquire_update_lock("update")
    assert not acquired and "already running" in why


def test_a_waiting_caller_says_so_once_and_takes_the_lock_when_it_is_free(other, monkeypatch):
    said, tries = [], []
    real = storekit.take_process_lock

    def take(*args):
        tries.append(1)
        if len(tries) == 3:
            other.release()
        return real(*args)

    monkeypatch.setattr(storekit, "take_process_lock", take)
    assert mc._acquire_update_lock("update", lambda: said.append(LINE)) == (True, "")
    assert said == [LINE, LINE] and len(tries) == 3


def test_preparing_an_update_waits_and_then_goes_on(other, tmp_path, monkeypatch):
    from localm import updater_components as uc
    from localm.cli import update_prepare
    from localm.media import managed_comfy_update as upd
    from localm.update_mechanism import job, steps
    monkeypatch.setattr(upd, "prepare", lambda *a, **k: upd.Prepared("t", "p"))
    monkeypatch.setattr(upd, "package_indexes", lambda: [])
    monkeypatch.setattr(uc, "plan_comfy", lambda tree: {"update": True})
    monkeypatch.setattr(mc, "why_managed_comfy_is_unsettled", lambda s: None)
    monkeypatch.setattr(steps, "sweep", lambda f: None)
    monkeypatch.setattr(job, "own_part", lambda *a: None)
    monkeypatch.setattr(update_prepare, "_located", lambda r, f: "c")
    said: list = []

    pauses = []

    def say(text):
        said.append(text)
        pauses.append(1)
        if len(pauses) == 3:
            other.release()

    done = update_prepare._prepare_comfyui(tmp_path, "u", {"label": "ComfyUI"}, say)
    assert said == [LINE, "", ""], "said once, then only lines that are shown nowhere"
    assert done["kind"] == "comfyui"


def test_after_the_wait_a_comfyui_that_was_removed_is_left_alone(other, tmp_path, monkeypatch):
    from localm.cli import update_prepare
    from localm.media import managed_comfy_update as upd

    def never(*_a, **_kw):
        raise AssertionError("ComfyUI was prepared although it is gone")

    monkeypatch.setattr(upd, "prepare", never)

    done = update_prepare._prepare_comfyui(
        tmp_path, "u", {"label": "ComfyUI"}, lambda _t: other.release())

    assert done is None
    assert mc._held_lock is None


def test_the_update_window_shows_the_waiting_line():
    shown = window.Window.__new__(window.Window)
    sent: list = []
    shown._loading, shown._last, shown._send = "", "", sent.append
    shown.say(LINE)
    assert sent == [{"say": LINE}]


def _step(tmp_path, code: str, silence_s: float) -> tuple:
    """``(exit status, last line, lines given to say)`` of a step that runs *code*."""
    from localm.update_mechanism import steps_update
    said: list = []
    status, last = steps_update.run_child([sys.executable, "-c", code], cwd=tmp_path,
                                          env=os.environ, say=said.append, silence_s=silence_s)
    return status, last, said


def test_a_step_that_hangs_is_still_ended_as_silent(tmp_path):
    from localm.update_mechanism import steps_update
    assert steps_update.SILENCE_S == 1800.0
    status, last, said = _step(
        tmp_path, "import time; print('Updating', flush=True); time.sleep(600)", 3.0)
    assert status is None and "printed nothing for 3 s" in last
    assert said == ["Updating"]


def test_empty_lines_keep_a_step_alive_and_reach_nobody(tmp_path):
    """What is not given to *say* reaches no window, terminal or log."""
    beats = ("import time\n"
             "for _ in range(60):\n"
             "    print('', flush=True)\n"
             "    time.sleep(0.1)\n"
             "print('done', flush=True)")
    assert _step(tmp_path, beats, 3.0) == (0, "done", ["done"])


def test_a_preparing_that_does_not_wait_prints_no_empty_line(other, tmp_path, monkeypatch):
    from localm import updater_components as uc
    from localm.cli import update_prepare
    from localm.media import managed_comfy_update as upd
    from localm.update_mechanism import job, steps
    other.release()
    monkeypatch.setattr(upd, "prepare", lambda *a, **k: upd.Prepared("t", "p"))
    monkeypatch.setattr(upd, "package_indexes", lambda: [])
    monkeypatch.setattr(uc, "plan_comfy", lambda tree: {"update": True})
    monkeypatch.setattr(mc, "why_managed_comfy_is_unsettled", lambda s: None)
    monkeypatch.setattr(steps, "sweep", lambda f: None)
    monkeypatch.setattr(job, "own_part", lambda *a: None)
    monkeypatch.setattr(update_prepare, "_located", lambda r, f: "c")
    said: list = []

    update_prepare._prepare_comfyui(tmp_path, "u", {"label": "ComfyUI"}, said.append)

    assert "" not in said and LINE not in said
