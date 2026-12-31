# SPDX-License-Identifier: AGPL-3.0-or-later
"""The program of the new version prepares the update in ``apply``, not in ``check``: the
steps are made once, a preparing that fails or that the person stops leaves the old
version, and stopping ends what preparing started."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm import bugreport, config, procs
from localm.update_mechanism import applier, restoring, steps_update
from tests.test_update_applier import _STEPS, Update, _end
from tests.test_update_gate import HIDDEN, ID

#: Appended to the copy of ``steps_update.py`` the update runs: ``prepare`` behaves as __HOW__
#: says and counts its calls in ``home/prepare.log``.
_PREPARE = """

def prepare(update, *, uv, home, env, say, older=False):
    import sys
    log = update.root / "home" / "prepare.log"
    log.parent.mkdir(exist_ok=True)
    with open(log, "a") as f:
        f.write("called\\n")
    say("Fetching the stand-in parts...")
    if __HOW__ == "refuse":
        raise mover.Refused("the disk is full")
    if __HOW__ == "break":
        raise RuntimeError("broken on purpose")
    if __HOW__ == "uv":
        import os
        mine = os.path.expanduser("~")
        out = ("Resolved 3 packages\\nfetching https://me:pw-secret@mirror.example/simple\\n"
               f"reading {mine}{os.sep}uv-cache\\nerror: could not write\\nto x: No such file\\nlast line")
        raise steps_packages.packages.refused("uv could not install the packages", out)
    if __HOW__ == "hang":
        child = "import os,time; print('Updating the CHILD', os.getpid(), flush=True); time.sleep(600)"
        code, _last = run_child([sys.executable, "-c", child], cwd=update.root, env=env, say=say)
        raise mover.Refused(f"the child ended with {code}")
    if __HOW__ == "comfy":
        code, _last = run_child([__PYTHON__, __CHILD__], cwd=update.root, env=env, say=say,
                                silence_s=__SILENCE__)
        raise mover.Refused(f"the child ended with {code}")
    disk.write_json(update.path / STEPS_FILE, __STEPS__)
    return __STEPS__
"""

_REPO = str(Path(__file__).resolve().parents[1])
#: The interpreter with this build's packages, taken before a test changes ``sys.executable``.
_PYTHON = sys.executable

#: The preparing of ComfyUI as this build does it, in the data folder of the update. It
#: leaves its process id in ``child.pid``.
_WAITS = f"""
import os, sys
sys.path.insert(0, {_REPO!r})
from pathlib import Path
from localm.cli import update_prepare
(Path(os.environ["LOCALM_HOME"]) / "child.pid").write_text(str(os.getpid()))
update_prepare._prepare_comfyui(Path("."), "u", {{"label": "ComfyUI"}},
                                lambda text: print(text, flush=True))
"""

#: Holds the managed-checkout lock until its input ends.
_HOLDS = f"""
import sys
sys.path.insert(0, {_REPO!r})
from localm.media import managed_comfy
assert managed_comfy._acquire_update_lock("update")[0]
print("HELD", flush=True)
sys.stdin.read()
"""

#: A window program that shows nothing: it logs what it is sent to LOG and closes itself
#: to stop the update once it is sent the line of a running child.
_CLOSED_BY_HAND = """\
import json, sys
log = open(LOG, "a", encoding="utf-8")
print("shown", flush=True)
for line in sys.stdin:
    log.write(line)
    log.flush()
    message = json.loads(line)
    if message.get("say", "").startswith("Updating the CHILD "):
        print("stop", flush=True)
    if message.get("stoppable") is False:
        print("kept", flush=True)
"""


def _with_uv(update: Update) -> Update:
    """*update* with a uv its record names and no prepared steps."""
    uv = update.root / ".uv" / ("uv.cmd" if os.name == "nt" else "uv.sh")
    uv.parent.mkdir(parents=True)
    uv.write_text("@exit /b 0\r\n" if os.name == "nt" else "#!/bin/sh\nexit 0\n",
                  encoding="utf-8")
    uv.chmod(0o755)
    (update.root / ".cache").mkdir()
    (update.root / ".localm-install.json").write_text(
        json.dumps({"uv_exe": str(uv), "uv_cache_dir": str(update.root / ".cache")}),
        encoding="utf-8")
    (update.root / ".localm-update" / ID / steps_update.STEPS_FILE).unlink()
    update.old = update.tree()
    return update


def _unprepared(tmp_path, how: str, *, silence_s: float = 1800.0) -> Update:
    update = _with_uv(Update(tmp_path / "inst"))
    program = update.root / ".localm-update" / ID / "applier" / "update_mechanism"
    with open(program / "steps_update.py", "a", encoding="utf-8") as f:
        child = tmp_path / "waits_for_comfyui.py"
        child.write_text(_WAITS, encoding="utf-8")
        f.write(_PREPARE.replace("__HOW__", repr(how)).replace("__STEPS__", repr(_STEPS))
                .replace("__CHILD__", repr(str(child)))
                .replace("__PYTHON__", repr(_PYTHON)).replace("__SILENCE__", repr(silence_s)))
    return update


def _calls(update: Update) -> int:
    log = update.root / "home" / "prepare.log"
    return len(log.read_text().splitlines()) if log.exists() else 0


def _started(update: Update, limit_s: float = 30.0) -> list:
    log = update.root / "home" / "started.jsonl"
    deadline = time.monotonic() + limit_s
    # The started program opens the file before it writes its line.
    while (not log.exists() or not log.read_bytes().endswith(b"\n")) and time.monotonic() < deadline:
        time.sleep(0.1)
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_apply_prepares_the_steps_once_and_updates(tmp_path):
    update = _unprepared(tmp_path, "ok")
    proc = update.apply()
    waiting = update.waiter()
    (_, err), _ = _end(proc, waiting)
    assert proc.returncode == 0, err
    assert update.version() == "2" and _calls(update) == 1
    assert "Fetching the stand-in parts..." in err


def test_steps_already_prepared_are_not_prepared_again(tmp_path):
    update = _unprepared(tmp_path, "ok")
    (update.root / ".localm-update" / ID / steps_update.STEPS_FILE).write_text(
        json.dumps(_STEPS), encoding="utf-8")
    proc = update.apply()
    waiting = update.waiter()
    (_, err), _ = _end(proc, waiting)
    assert proc.returncode == 0, err
    assert update.version() == "2" and _calls(update) == 0


@pytest.mark.parametrize("how, why", [("refuse", "the disk is full"),
                                      ("break", "RuntimeError: broken on purpose")])
def test_a_preparing_that_cannot_be_made_starts_the_old_version_again(tmp_path, how, why):
    """A server that handed the update over: nothing is changed, the result says why and
    localm 1 is started again."""
    update = _unprepared(tmp_path, how)
    proc = update.apply(mode=applier.SERVER, relaunch=[sys.executable, "-m", "localm", "stay"])
    (_, err), = _end(proc)
    assert proc.returncode == 1, err
    assert update.is_old(), err
    result = update.result()
    assert result["note"] == f"The update to 2 was not started: {why}", result
    assert [s["VERSION"] for s in _started(update)] == ["1"]


def test_what_uv_printed_in_the_preparing_program_comes_back_with_the_refusal(tmp_path,
                                                                           monkeypatch):
    from localm.cli import update_prepare
    from localm.update_mechanism import mover, packages
    work = mover.work_folder(tmp_path, ID)
    work.mkdir(parents=True)

    def fail(*_a):
        raise packages.refused("uv cannot prepare the new Python packages",
                               "torch first line\na\nb\nc\nlast line")

    monkeypatch.setattr(update_prepare, "_prepare", fail)

    assert update_prepare.prepare(tmp_path, ID, "uv", say=lambda _t: None) == 1
    written = json.loads((work / steps_update.PREPARED).read_text(encoding="utf-8"))
    error = steps_update.child_refusal(written, "")

    assert str(error).startswith("uv cannot prepare the new Python packages: ")
    assert "torch first line" not in str(error)
    assert packages.printed(error).startswith("torch first line")


def _section(report: str) -> str:
    title = "## Output of uv from the last update that failed"
    return report.partition(title)[2].partition("\n## ")[0]


def test_what_uv_printed_reaches_the_owners_bug_report(tmp_path, monkeypatch):
    update = _unprepared(tmp_path, "uv")
    proc = update.apply(mode=applier.SERVER, relaunch=[sys.executable, "-m", "localm", "stay"])
    (_, err), = _end(proc)
    assert proc.returncode == 1, err
    result = update.result()
    assert result["note"].startswith("The update to 2 was not started: uv could not install"), result
    assert "Resolved 3 packages" not in result["note"]
    home = update.root / "home"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setattr(config, "HOME_DIR", home)
    monkeypatch.setattr(config, "CONFIG_FILE", home / "config.json")

    owners = bugreport.save_user_report("update failed", include_log=True).read_text("utf-8")
    without_log = bugreport.save_user_report("update failed").read_text("utf-8")
    others = bugreport.save_user_report("update failed", include_log=True,
                                        left_out_settings=()).read_text("utf-8")

    shown = _section(owners)
    assert "Resolved 3 packages" in shown and "last line" in shown, owners
    assert "update from 1 to 2: old" in shown and "was not started" not in shown, shown
    assert "pw-secret" not in shown and os.path.expanduser("~") not in shown, shown
    assert "Resolved 3 packages" not in without_log + others


def test_closing_the_window_while_it_prepares_stops_the_update(tmp_path, monkeypatch):
    """The window is closed while a child of preparing runs: the child is ended, nothing
    of the install changes and localm 1 is started again. The applier runs as the base
    Python, so that on Windows its console host is its own child."""
    monkeypatch.setattr(sys, "executable", getattr(sys, "_base_executable", sys.executable))
    update = _unprepared(tmp_path, "hang")
    log = tmp_path / "window.log"
    program = update.root / ".localm-update" / ID / "applier" / "update_mechanism"
    (program / "window_tk.py").write_text(_CLOSED_BY_HAND.replace("LOG", repr(str(log))),
                                          encoding="utf-8")
    proc = update.apply(mode=applier.SERVER, relaunch=[sys.executable, "-m", "localm", "stay"])
    (_, err), = _end(proc)
    assert proc.returncode == 1, err
    assert update.is_old(), err
    assert update.result()["note"] == f"The update to 2 was not started: {applier.STOPPED}"
    sent = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [m["stoppable"] for m in sent if "stoppable" in m] == [True], sent
    child = next(int(m["say"].split()[-1]) for m in sent if m.get("say", "").startswith("Updating the CHILD "))
    assert procs.started_at(child) is None, "the child of preparing still runs"
    assert [s["VERSION"] for s in _started(update)] == ["1"]


@pytest.mark.parametrize("terminal, ask, runs, waited, stopped", [
    (True, True, False, 0.0, True),
    (True, False, False, 0.0, True),
    (True, False, False, applier.GIVES_UP_S + 1, False),
    (True, True, False, applier.GIVES_UP_S + 1, True),
    (True, True, True, 0.0, False),
    (False, False, False, 0.0, False)])
def test_at_a_terminal_ending_the_waiting_update_stops_the_preparing(
        monkeypatch, terminal, ask, runs, waited, stopped):
    """Ctrl+C ends the ``localm update`` that waits. Without a terminal it gives up by
    itself after an hour, which stops nothing."""
    other = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                             stdin=subprocess.PIPE, **HIDDEN)
    try:
        key = f"{other.pid}-{procs.key_of(other.pid)[1]}"
        if not runs:
            other.communicate(timeout=60)
        update = applier.Applier.__new__(applier.Applier)
        update.window, update.primary = None, key
        update.h = {"mode": applier.COMMAND, "ask": ask}
        monkeypatch.setattr(applier, "_at_terminal", lambda: terminal)
        monkeypatch.setattr(applier, "_procs", lambda: procs)
        assert update._stop_asked(time.monotonic() - waited) is stopped
    finally:
        if other.poll() is None:
            other.communicate(timeout=60)


def test_check_prepares_nothing(tmp_path, monkeypatch):
    """``check`` answers from what is on the disk: the old version waits for it with its
    server running."""
    update = _with_uv(Update(tmp_path / "inst"))
    monkeypatch.setenv("LOCALM_HOME", str(update.root / "home"))

    def never(*_a, **_kw):
        raise AssertionError("check prepared the update")
    monkeypatch.setattr(steps_update, "prepare", never)
    said: list = []
    assert applier.check(update.root, ID, said.append) == restoring.OK, said
    work = update.root / ".localm-update" / ID
    assert json.loads((work / applier.CHECK).read_text(encoding="utf-8")) == {
        "refused": None, "edited": [], "notes": []}
    assert not (work / steps_update.STEPS_FILE).exists()


def test_a_preparing_that_fails_ends_no_other_process(tmp_path):
    """A process the person agreed to end goes on running when the update is not made."""
    update = _unprepared(tmp_path, "refuse")
    other = subprocess.Popen([sys.executable, "-m", "localm", "stay"], cwd=str(update.root),
                             env=update.env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, **HIDDEN)
    try:
        assert other.stdout is not None
        assert other.stdout.readline().startswith("STARTED ")
        key = procs.key_of(other.pid)
        assert key is not None
        proc = update.apply(mode=applier.SERVER, confirmed=[f"{key[0]}-{key[1]}"],
                            relaunch=[sys.executable, "-m", "localm", "stay"])
        (_, err), = _end(proc)
        assert update.result()["note"].endswith("the disk is full"), err
        assert other.poll() is None, "a process was ended for an update that was not made"
    finally:
        _end(other)


@pytest.mark.parametrize("stderr, terminal", [(subprocess.PIPE, False),
                                              (subprocess.DEVNULL, False),
                                              (subprocess.PIPE, True)])
def test_preparing_nobody_can_see_or_stop_ends_by_itself(tmp_path, stderr, terminal):
    """No window and no terminal: preparing that does not end is stopped after its limit,
    its child is ended and localm 1 is started again. A server gives its applier no
    terminal, though on Windows the null device calls itself one."""
    update = _unprepared(tmp_path, "hang")
    program = update.root / ".localm-update" / ID / "applier" / "update_mechanism"
    with open(program / "applier.py", "a", encoding="utf-8") as f:
        f.write("\nUNSEEN_S = 5.0\n")
        if terminal:
            f.write("def _at_terminal():\n    return True\n")
    proc = update.apply(mode=applier.SERVER, stderr=stderr,
                        relaunch=[sys.executable, "-m", "localm", "stay"])
    (_, err), = _end(proc)
    assert proc.returncode == 1, err
    assert update.is_old(), err
    assert "preparing it did not end within" in update.result()["note"]
    assert [s["VERSION"] for s in _started(update)] == ["1"]


def test_stopping_ends_what_preparing_started_but_no_window_and_no_console_host(monkeypatch):
    """Of the processes below the applier, its window with what that started and the
    console hosts go on."""
    me = os.getpid()
    table = {me: (1, 10, "python.exe"), 11: (me, 11, "conhost.exe"), 12: (me, 12, "python.exe"),
             13: (12, 13, "uv.exe"), 14: (me, 14, "pythonw.exe"), 15: (14, 15, "python.exe")}
    ended: list = []
    monkeypatch.setattr(procs, "_table", lambda: table)
    monkeypatch.setattr(procs, "_proven", lambda *_a: True)
    monkeypatch.setattr(procs, "_end", lambda entry, _force: ended.append(entry.pid))
    monkeypatch.setattr(applier, "_procs", lambda: procs)
    update = applier.Applier.__new__(applier.Applier)
    update.started = None
    update.window = SimpleNamespace(proc=SimpleNamespace(pid=14))  # type: ignore[assignment]
    update._end_preparing()
    assert sorted(ended) == [12, 13]


def test_a_failed_preparing_never_heads_the_window_as_updating(tmp_path):
    """The window keeps its preparing heading until the outcome when preparing fails."""
    update = _unprepared(tmp_path, "refuse")
    log = tmp_path / "window.log"
    program = update.root / ".localm-update" / ID / "applier" / "update_mechanism"
    (program / "window_tk.py").write_text(_CLOSED_BY_HAND.replace("LOG", repr(str(log))),
                                          encoding="utf-8")
    proc = update.apply(mode=applier.SERVER, relaunch=[sys.executable, "-m", "localm", "stay"])
    (_, err), = _end(proc)
    assert update.result()["note"].endswith("the disk is full"), err
    sent = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [m["stoppable"] for m in sent if "stoppable" in m] == [True], sent
    _started(update)


def test_the_notes_about_the_outcome_reach_the_window(tmp_path):
    """A note says whatever it says: the window shows it although no progress line reads so."""
    update = _unprepared(tmp_path, "ok")
    (update.root / ".localm-update" / ID / steps_update.STEPS_FILE).write_text(
        json.dumps({**_STEPS, "notes": ["a note of its own"]}), encoding="utf-8")
    log = tmp_path / "window.log"
    program = update.root / ".localm-update" / ID / "applier" / "update_mechanism"
    (program / "window_tk.py").write_text(_CLOSED_BY_HAND.replace("LOG", repr(str(log))),
                                          encoding="utf-8")
    proc = update.apply(mode=applier.SERVER, relaunch=[sys.executable, "-m", "localm", "stay"])
    (_, err), = _end(proc)
    assert proc.returncode == 0, err
    sent = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert {"say": "a note of its own"} in sent, sent
    _started(update)


@contextlib.contextmanager
def _holding(update: Update):
    """A live process that holds the ComfyUI lock of the data folder of *update*."""
    home = update.root / "home"
    home.mkdir(exist_ok=True)
    proc = subprocess.Popen([_PYTHON, "-c", _HOLDS], env={**os.environ, "LOCALM_HOME": str(home)},
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, **HIDDEN)
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "HELD"
        yield proc
    finally:
        proc.communicate(timeout=60)


def _waiting_child(update: Update, limit_s: float = 60.0) -> int:
    pid = update.root / "home" / "child.pid"
    deadline = time.monotonic() + limit_s
    while not (pid.exists() and pid.read_text()) and time.monotonic() < deadline:
        time.sleep(0.1)
    return int(pid.read_text())


def test_the_wait_for_comfyui_ends_by_itself_where_nobody_can_stop_it(tmp_path):
    """The waiting process says its sentence once and is not ended as silent, though the
    limit for that is far below the time it waits."""
    update = _unprepared(tmp_path, "comfy", silence_s=6.0)
    program = update.root / ".localm-update" / ID / "applier" / "update_mechanism"
    with open(program / "applier.py", "a", encoding="utf-8") as f:
        f.write("\nUNSEEN_S = 15.0\n")
    with _holding(update) as holder:
        proc = update.apply(mode=applier.SERVER, relaunch=[sys.executable, "-m", "localm", "stay"])
        (_, err), = _end(proc)
        assert proc.returncode == 1, err
        assert update.is_old(), err
        assert "preparing it did not end within" in update.result()["note"]
        assert err.count("Waiting for another ComfyUI update or removal to finish...") == 1, err
        assert procs.started_at(_waiting_child(update)) is None, "the waiting process still runs"
        assert holder.poll() is None, "the holder of the lock was ended"


def test_closing_the_window_ends_the_wait_for_comfyui(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "executable", getattr(sys, "_base_executable", sys.executable))
    update = _unprepared(tmp_path, "comfy")
    log = tmp_path / "window.log"
    program = update.root / ".localm-update" / ID / "applier" / "update_mechanism"
    (program / "window_tk.py").write_text(
        _CLOSED_BY_HAND.replace("LOG", repr(str(log)))
        .replace('"Updating the CHILD "', '"Waiting for another ComfyUI "'), encoding="utf-8")
    with _holding(update) as holder:
        proc = update.apply(mode=applier.SERVER, relaunch=[sys.executable, "-m", "localm", "stay"])
        (_, err), = _end(proc)
        assert proc.returncode == 1, err
        assert update.result()["note"] == f"The update to 2 was not started: {applier.STOPPED}"
        assert procs.started_at(_waiting_child(update)) is None, "the waiting process still runs"
        assert holder.poll() is None, "the holder of the lock was ended"


def test_a_window_that_died_leaves_the_wait_for_comfyui_to_its_limit(tmp_path, monkeypatch):
    """The window program ends by itself during the wait, in which nothing is sent to it."""
    monkeypatch.setattr(sys, "executable", getattr(sys, "_base_executable", sys.executable))
    update = _unprepared(tmp_path, "comfy")
    log = tmp_path / "window.log"
    program = update.root / ".localm-update" / ID / "applier" / "update_mechanism"
    (program / "window_tk.py").write_text(
        _CLOSED_BY_HAND.replace("LOG", repr(str(log)))
        .replace('"Updating the CHILD "', '"Waiting for another ComfyUI "')
        .replace('print("stop", flush=True)', "sys.exit(3)"), encoding="utf-8")
    with open(program / "applier.py", "a", encoding="utf-8") as f:
        f.write("\nUNSEEN_S = 15.0\n")
    with _holding(update) as holder:
        proc = update.apply(mode=applier.SERVER, relaunch=[sys.executable, "-m", "localm", "stay"])
        (_, err), = _end(proc)
        assert proc.returncode == 1, err
        assert "preparing it did not end within" in update.result()["note"], err
        assert "Waiting for another ComfyUI" in log.read_text(encoding="utf-8"), "no window ran"
        assert procs.started_at(_waiting_child(update)) is None, "the waiting process still runs"
        assert holder.poll() is None, "the holder of the lock was ended"


@pytest.mark.parametrize("given_up", [False, True])
def test_the_wait_for_comfyui_ends_with_the_update_command(tmp_path, given_up):
    """Ctrl+C ends the ``localm update`` that waits, and the wait with it. A command that
    gave up by itself stops nothing: the wait then ends where nobody can see it."""
    update = _unprepared(tmp_path, "comfy")
    program = update.root / ".localm-update" / ID / "applier" / "update_mechanism"
    with open(program / "applier.py", "a", encoding="utf-8") as f:
        f.write("\ndef _at_terminal():\n    return True\n")
        if given_up:
            f.write("GIVES_UP_S = 0.0\nUNSEEN_S = 15.0\n")
    with _holding(update) as holder:
        proc = update.apply()
        waiting = update.waiter()
        try:
            child = _waiting_child(update)
            time.sleep(2.0)
            assert proc.poll() is None, "the update ended while the command still waited"
            waiting.kill()
            (_, err), _ = _end(proc, waiting)
        finally:
            if waiting.poll() is None:
                waiting.kill()
        assert proc.returncode == 1, err
        note = update.result()["note"]
        if given_up:
            assert "preparing it did not end within" in note
        else:
            assert note == f"The update to 2 was not started: {applier.STOPPED}"
        assert procs.started_at(child) is None, "the waiting process still runs"
        assert holder.poll() is None, "the holder of the lock was ended"
