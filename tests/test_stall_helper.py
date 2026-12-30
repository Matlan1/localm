# SPDX-License-Identifier: AGPL-3.0-or-later
"""The freeze helper reads this process from outside, for real: a helper process
is started, checked and used, and what it reads is compared with what Python
itself says. No test replaces the helper; the ones about its watching rules feed
its ``Watcher`` a stand-in for the server."""

from __future__ import annotations

import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from localm.inference import _stall_helper as sh
from localm.inference import _stall_link as sl
from localm.inference import _stall_watch as sw

ROOT = Path(__file__).resolve().parents[1]
_THRESHOLD = 0.5
_POLL = 0.1

pytestmark = pytest.mark.skipif(
    sys.platform not in ("win32", "linux"), reason="no helper on this system")


def _wait_for(pred, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def _hold_gil(ms: int) -> None:
    if sys.platform == "win32":
        ctypes.PyDLL("kernel32").Sleep(ms)
    else:
        ctypes.PyDLL(None).usleep(ms * 1000)


def _hold_gil_on_an_idle_looking_line(ms: int) -> None:
    _hold_gil(ms)  # the next frame down is the holder


def _pid_runs(pid: int) -> bool:
    from localm.instances import pid_alive
    return pid_alive(pid)


@pytest.fixture
def link():
    made = []

    def make(**kw):
        kw.setdefault("threshold", _THRESHOLD)
        kw.setdefault("poll", _POLL)
        kw.setdefault("loop_thread", None)
        one = sl.HelperLink(**kw)
        made.append(one)
        one.start(sw.native_names())
        return one
    yield make
    for one in made:
        one.close()


def _ready(one) -> bool:
    def answered():
        one.receive()
        return one.ready or not one.running
    _wait_for(answered, 20)
    return one.ready


@pytest.fixture
def watch():
    made = []

    def make(**kw):
        kw.setdefault("heartbeat_gap", lambda: None)
        kw.setdefault("loop_thread", None)
        kw.setdefault("threshold", _THRESHOLD)
        kw.setdefault("poll", _POLL)
        one = sw.StallWatch(**kw).start()
        made.append(one)
        assert _wait_for(lambda: one.helper_ready, 20), one.helper_note
        return one
    yield make
    for one in made:
        one.stop()


def test_every_stack_is_read_as_python_itself_reports_it(link):
    """Compares all parked threads, among them a generator, a class body frame,
    a non-ASCII name and a function longer than one line-table entry."""
    release = threading.Event()
    parked = []

    def größe():
        def values():
            release.wait()
            yield 1
        for _ in values():
            pass

    def deep(n):
        if n:
            return deep(n - 1)
        x = 0
        x += 1

        x += 2
        return release.wait()

    for target, args in ((größe, ()), (deep, (30,)), (deep, (200,))):
        t = threading.Thread(target=target, args=args, daemon=True)
        t.start()
        parked.append(t)
    try:
        idents = {t.ident for t in parked}
        assert _wait_for(lambda: all(
            sw.live_frames().get(i, [("", 0, "")])[0][2] == "wait" for i in idents))
        one = link()
        assert _ready(one), one.reason
        one.beat(sw.native_names())
        shots = []
        assert _wait_for(lambda: shots.extend(one.receive()) or shots)
        shot = shots[0]
        truth = sw.live_frames()
    finally:
        release.set()
    read = {row["ident"]: row for row in shot["threads"]}
    assert set(read) == set(truth)
    for ident in idents:
        assert read[ident]["error"] is None
        assert [tuple(f) for f in read[ident]["frames"]] == truth[ident]
    assert any("größe" in f[2] for i in idents for f in read[i]["frames"])
    natives = {t.ident: t.native_id for t in threading.enumerate()}
    assert all(read[i]["native"] == natives[i] for i in idents)


def test_the_helper_is_a_recorded_process_of_this_install(link, monkeypatch):
    """An update started elsewhere finds it as a helper of its server. On Linux it
    is no child of the server, so an in-place restart leaves no zombie."""
    from localm import procs
    from localm.updater_handoff import SERVER_OWNED
    if procs.current() is None:
        pytest.skip(f"this checkout keeps no process records: {procs.problem()}")
    one = link()
    assert _ready(one), one.reason
    # The recorded processes alone, without the programs below them.
    recorded = procs._recorded(procs.root(), procs._table(), procs._PATIENCE_S)
    entry = recorded.get(one.pid)
    assert entry is not None and entry.purpose == "freeze helper" and entry.recorded
    assert entry.parent == procs.current().key and entry.purpose in SERVER_OWNED
    if sys.platform == "linux":
        assert os.getsid(one.pid) == one.pid
        with pytest.raises(ChildProcessError):
            os.waitpid(one.pid, os.WNOHANG)


def test_without_a_way_to_read_from_outside_nothing_is_started(link, monkeypatch, caplog):
    """macOS: one line in the log says so."""
    caplog.set_level("INFO", logger="localm")
    monkeypatch.setattr(sl.sys, "platform", "darwin")
    one = link()
    assert one.pid is None and not one.ready
    assert "cannot be read from outside on this system" in one.reason
    assert "cannot be read from outside" in caplog.text


def test_a_reason_is_logged_once_however_often_the_helper_is_tried(
        link, monkeypatch, caplog):
    caplog.set_level("WARNING", logger="localm")
    real = sl.HelperLink._send

    def send(self, message):
        if message["t"] == "hello":
            message["version"] = [3, 13]
        real(self, message)

    monkeypatch.setattr(sl.HelperLink, "_send", send)
    one = link()
    for _ in range(2):
        assert not _ready(one)
        one.start(sw.native_names())
    assert not _ready(one)
    said = [r for r in caplog.records if "recorded only after it ends" in r.getMessage()]
    assert len(said) == 1, [r.getMessage() for r in said]


def test_every_loss_of_a_working_helper_is_logged(link, caplog):
    caplog.set_level("WARNING", logger="localm")
    one = link()
    for _ in range(2):
        assert _ready(one)
        os.kill(one.pid, signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL)
        assert _wait_for(lambda: one.receive() == [] and not one.running, 10)
        one.start(sw.native_names())
    said = [r for r in caplog.records if "ended unexpectedly" in r.getMessage()]
    assert len(said) == 2


def test_a_start_that_fails_names_no_path(link):
    def refused():
        raise PermissionError(13, "denied", "C:/Users/someone/logs")

    one = link(file=refused)
    assert not one.running and "PermissionError" in one.reason and "someone" not in one.reason


def test_the_helper_starts_reads_and_ends_with_its_server_side(link):
    one = link()
    assert _ready(one), one.reason
    pid = one.pid
    assert _pid_runs(pid)
    one.close()
    assert not _pid_runs(pid)
    assert one.pid is None and not one.ready


def test_the_thread_that_holds_the_gil_is_named_while_the_freeze_lasts(watch, tmp_path):
    """The holder stands on a call that looks like a wait and uses no CPU, so
    neither the list of waits nor the CPU readings could name it."""
    file = tmp_path / "hang_x-snapshot_1.log"
    w = watch(snapshot_file=lambda: file)
    time.sleep(3 * _POLL)
    t = threading.Thread(target=_hold_gil_on_an_idle_looking_line, args=(1800,),
                         name="the-holder")
    t.start()
    t.join()
    assert _wait_for(lambda: w.records())
    rec = w.records(with_threads=True)[0]
    assert rec["source"] == "helper", rec["source_note"]
    assert (rec["kind"], rec["cause"]) == ("gil", "blocked-native")
    assert "in _hold_gil" in rec["frames"][0]
    assert "_hold_gil_on_an_idle_looking_line" in rec["frames"][1]
    assert "held Python without using the CPU" in rec["where"]
    assert "PyDLL" in rec["brief"] or "test_stall_helper.py:" in rec["brief"], rec["brief"]
    text = file.read_text(encoding="utf-8")
    assert f"freeze {rec['id']})" in text and "held the GIL, in _hold_gil" in text
    assert text.count("[held the GIL]") == 1


def test_a_name_is_never_taken_from_a_thread_that_ended_before(watch):
    """Linux gives a new thread the ident of an ended one."""
    w = watch()
    for name in ("first-name", "second-name"):
        before = len(w.records())
        t = threading.Thread(target=_hold_gil, args=(1200,), name=name)
        t.start()
        t.join()
        assert _wait_for(lambda n=before: len(w.records()) > n)
        rec = w.records()[-1]
        assert rec["source"] == "helper", rec["source_note"]
        other = {"first-name": "second-name", "second-name": "first-name"}[name]
        assert other not in rec["where"] and "localm-freeze-check" not in rec["where"], rec
        assert name in rec["where"] or "(runs _hold_gil)" in rec["where"], rec["where"]


def test_a_large_snapshot_nobody_reads_during_the_freeze_arrives_whole(link, tmp_path):
    """Over 100 KB of stacks while this side does not read: the file is written
    during the freeze, and the message arrives complete afterwards."""
    release = threading.Event()

    def deep(n):
        return deep(n - 1) if n else release.wait()

    threads = [threading.Thread(target=deep, args=(70,), daemon=True) for _ in range(40)]
    for t in threads:
        t.start()
    file = tmp_path / "snap.log"
    try:
        one = link(file=lambda: file)
        assert _ready(one), one.reason
        one.beat(sw.native_names())
        assert _wait_for(lambda: file.exists() and "Thread 0x" in file.read_text("utf-8"), 10)
        time.sleep(0.5)
        answer = one.ask(5.0)
        shot = next((m for m in answer if m["t"] == "snapshot"), None)
        end = next((m for m in answer if m["t"] == "end"), None)
    finally:
        release.set()
    assert shot is not None and end is not None and shot["id"] == end["id"]
    assert len(json.dumps(shot)) > 100_000
    idents = {t.ident for t in threads}
    rows = [r for r in shot["threads"] if r["ident"] in idents]
    assert len(rows) == 40 and all(len(r["frames"]) == sh.THREAD_FRAMES for r in rows)


def test_a_pipe_that_takes_only_part_of_a_message_never_mixes_two():
    r, w = os.pipe()
    os.set_blocking(w, False)

    class _Proc:
        stdin = os.fdopen(w, "wb", buffering=0)

    one = sl.HelperLink(threshold=1, poll=1, loop_thread=None)
    one._proc = _Proc
    one._to = w
    sent = [{"t": "names", "names": [[i, "n" * 900, True]]} for i in range(400)]
    got = b""
    for message in sent:
        one._send(message)
    assert one._out, "the pipe took everything: nothing was tested"
    while len(got.splitlines()) < len(sent) or not got.endswith(b"\n"):
        got += os.read(r, 1 << 16)
        one._send({"t": "beat"})
    lines = [json.loads(line) for line in got.splitlines() if b"names" in line]
    assert lines == sent
    _Proc.stdin.close()
    os.close(r)


@pytest.mark.parametrize("change, words", [
    (lambda m: m.update(version=[3, 13]), "only Python 3.12"),
    (lambda m: m.update(interval_us=m["interval_us"] + 1), "memory layout is not known"),
    (lambda m: m["canary"]["frames"][0].__setitem__(1, 1), "memory layout is not known"),
    (lambda m: m["canary"].update(ident=1), "memory layout is not known"),
])
def test_a_python_that_is_not_read_as_it_is_is_refused(link, monkeypatch, change, words):
    real = sl.HelperLink._send

    def send(self, message):
        if message["t"] == "hello":
            change(message)
        real(self, message)

    monkeypatch.setattr(sl.HelperLink, "_send", send)
    one = link()
    assert not _ready(one)
    assert words in one.reason


def test_an_offset_that_is_wrong_is_noticed(link, monkeypatch, tmp_path):
    """The helper with one structure member too many, as another Python version
    could have it."""
    source = Path(sh.__file__).read_text(encoding="utf-8")
    mark = '("tracing", C.c_int), ("what_event", C.c_int), ("cframe", _PTR),'
    assert source.count(mark) == 1
    bad = tmp_path / "_stall_helper.py"
    bad.write_text(source.replace(mark, mark.replace(
        '("cframe"', '("new_member", _PTR), ("cframe"')), encoding="utf-8")
    monkeypatch.setattr(sl, "__file__", str(tmp_path / "_stall_link.py"))
    one = link()
    assert not _ready(one)
    assert "memory layout is not known" in one.reason


_REFUSED = '''
import ctypes, sys, time
from localm.inference import _stall_link as sl, _stall_watch as sw
if sys.platform == "win32":
    from ctypes import wintypes as W
    adv, k = ctypes.WinDLL("advapi32"), ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = W.HANDLE
    # an administrator's debug privilege passes every access list: give it up here,
    # and with it for the helper this process starts
    token, one = W.HANDLE(), (W.DWORD * 4)(1)   # TOKEN_PRIVILEGES: count, LUID, attributes
    adv.OpenProcessToken.argtypes = [W.HANDLE, W.DWORD, ctypes.c_void_p]
    adv.AdjustTokenPrivileges.argtypes = [W.HANDLE, W.BOOL, ctypes.c_void_p, W.DWORD,
                                          ctypes.c_void_p, ctypes.c_void_p]
    assert adv.LookupPrivilegeValueW(None, "SeDebugPrivilege", ctypes.byref(one, 4))
    assert adv.OpenProcessToken(k.GetCurrentProcess(), 0x28, ctypes.byref(token))
    assert adv.AdjustTokenPrivileges(token, False, one, 0, None, None)
    sd = ctypes.c_void_p()
    # nobody may read this process's memory; the system may still end it
    assert adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        "D:P(A;;0x1F0FEF;;;WD)", 1, ctypes.byref(sd), None)
    adv.SetKernelObjectSecurity.argtypes = [W.HANDLE, W.DWORD, ctypes.c_void_p]
    assert adv.SetKernelObjectSecurity(k.GetCurrentProcess(), 4, sd)
else:
    sl._let_read = lambda pid: None
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)   # PR_SET_DUMPABLE: not readable by others
w = sw.StallWatch(threshold=0.5, poll=0.1, heartbeat_gap=lambda: None, loop_thread=None).start()
end = time.time() + 15
while "still starting" in w.helper_note or "not started" in w.helper_note:
    assert time.time() < end
    time.sleep(0.05)
hold = (ctypes.PyDLL("kernel32").Sleep if sys.platform == "win32"
        else lambda ms: ctypes.PyDLL(None).usleep(ms * 1000))
def holder():
    hold(1500)
import threading
t = threading.Thread(target=holder); t.start(); t.join(); time.sleep(0.5)
rec = w.records()[0]
print(w.helper_ready, "|", w.helper_note, "|", rec["source"], "|", rec["source_note"])
w.stop()
'''


def test_a_refused_reading_leaves_the_server_alone_and_says_why():
    """The system itself refuses the reading (an access list on Windows, a process
    that is not dumpable on Linux)."""
    if sys.platform == "linux" and os.geteuid() == 0:
        pytest.skip("root may read every process")
    out = subprocess.run([sys.executable, "-c", _REFUSED], cwd=ROOT, capture_output=True,
                         text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-2000:]
    ready, note, source, source_note = (p.strip() for p in out.stdout.strip().split("|"))
    assert ready == "False" and "refused" in note, out.stdout
    assert source == "after" and source_note == note


def test_no_freeze_is_missed_whenever_it_begins(watch):
    """Freezes that begin at every moment of the keeper's round, its own readings
    made slow enough to be hit."""
    real = sw._ev.system_sample
    try:
        sw._ev.system_sample = lambda: (time.sleep(0.08), real())[1]
        w = watch()
        for n in range(12):
            time.sleep(0.4 + n * 0.017)
            t = threading.Thread(target=_hold_gil, args=(1100,))
            t.start()
            t.join()
            assert _wait_for(lambda n=n: len(w.records()) >= min(n + 1, 8), 5), n
            assert "in _hold_gil" in w.records()[-1]["frames"][0], n
            assert w.records()[-1]["source"] == "helper", w.records()[-1]["source_note"]
        assert len({r["id"] for r in w.records()}) == 8
    finally:
        sw._ev.system_sample = real


def test_without_a_helper_no_freeze_is_missed_or_recorded_twice(monkeypatch):
    def no_helper(self, names):
        self.reason = "refused here"

    monkeypatch.setattr(sl.HelperLink, "start", no_helper)
    real = sw._ev.system_sample
    monkeypatch.setattr(sw._ev, "system_sample", lambda: (time.sleep(0.08), real())[1])
    w = sw.StallWatch(threshold=_THRESHOLD, poll=_POLL, heartbeat_gap=lambda: None,
                      loop_thread=None).start()
    try:
        time.sleep(0.5)
        for n in range(7):
            time.sleep(0.4 + n * 0.029)
            t = threading.Thread(target=_hold_gil, args=(900,))
            t.start()
            t.join()
            assert _wait_for(lambda n=n: len(w.records()) >= n + 1, 5), n
        time.sleep(1)
        assert [r["source"] for r in w.records()] == ["after"] * 7
    finally:
        w.stop()


def _watch_without_helper(monkeypatch):
    def no_helper(self, names):
        self.reason = "refused here"

    monkeypatch.setattr(sl.HelperLink, "start", no_helper)
    return sw.StallWatch(threshold=_THRESHOLD, poll=_POLL, heartbeat_gap=lambda: None,
                         loop_thread=None)


def _hold_in_a_thread(ms: int) -> None:
    t = threading.Thread(target=_hold_gil, args=(ms,))
    t.start()
    t.join()


def test_without_a_helper_a_freeze_during_the_recording_of_another_is_kept(monkeypatch):
    w = _watch_without_helper(monkeypatch)
    real, collecting = sw._ev.collect, threading.Event()

    def collect(*args, **kwargs):
        if not collecting.is_set():
            collecting.set()
            time.sleep(0.3)
        return real(*args, **kwargs)

    monkeypatch.setattr(sw._ev, "collect", collect)
    w.start()
    try:
        time.sleep(0.5)
        _hold_in_a_thread(900)
        assert collecting.wait(5)
        _hold_in_a_thread(900)
        assert _wait_for(lambda: len(w.records()) == 2, 5), w.records()
        time.sleep(1)
        assert len(w.records()) == 2
    finally:
        w.stop()


def test_without_a_helper_every_freeze_between_two_polls_is_recorded(monkeypatch):
    w = _watch_without_helper(monkeypatch)
    w.start()
    try:
        time.sleep(0.5)
        now = time.monotonic()
        w._ticker._gaps.extend([(now - 3.0, now - 2.2), (now - 2.0, now - 1.1),
                                (now - 1.0, now - 0.3)])
        assert _wait_for(lambda: len(w.records()) == 3, 5), w.records()
        time.sleep(0.5)
        assert [r["seconds"] for r in w.records()] == [0.8, 0.9, 0.7]
        assert not any("of CPU" in r["where"] or "although the process did" in r["where"]
                       for r in w.records()), "one reading was used for several freezes"
    finally:
        w.stop()


def test_every_snapshot_that_waits_is_recorded(monkeypatch):
    """Two freezes end before the keeper takes the helper's messages."""
    now = time.monotonic()
    waiting = [m for n, began in enumerate((now - 5, now - 2)) for m in (
        {"t": "snapshot", "id": f"1-{n}", "at": time.time() - 5, "mono": began, "after_s": 0.5,
         "took_ms": 1.0, "late_s": 0.0, "stopped": False, "consistent": True, "locked": True,
         "holder": 1, "moving": False, "threads": [
             {"ident": 1, "native": 7, "error": None, "frames": [["a.py", 3, f"held_{n}"]]}]},
        {"t": "end", "id": f"1-{n}", "gap_s": 1.0 + n, "late_s": 0.0, "held_from": 0.2,
         "held_to": 0.9, "held_by": 7, "held_cpu": 0.0})]
    w = _watch_without_helper(monkeypatch)
    monkeypatch.setattr(w._link, "receive",
                        lambda: [waiting.pop(0) for _ in range(len(waiting))])
    w._ticker._gaps.extend([(now - 5, now - 4), (now - 2, now)])
    w.start()
    try:
        assert _wait_for(lambda: len(w.records()) == 2, 5)
        assert [(r["id"], r["seconds"]) for r in w.records()] == [("1-0", 1.0), ("1-1", 2.0)]
        assert ["held_0" in w.records()[0]["where"], "held_1" in w.records()[1]["where"]] == [
            True, True]
    finally:
        w.stop()


@pytest.mark.parametrize("helped", [True, False])
def test_the_recorded_time_is_the_time_python_stood_still(watch, monkeypatch, helped):
    """With one poll per second, whenever in a second the freeze begins."""
    if helped:
        w = watch(threshold=1.2, poll=1.0)
    else:
        monkeypatch.setattr(sl.HelperLink, "start", lambda self, names: None)
        w = sw.StallWatch(threshold=1.2, poll=1.0, heartbeat_gap=lambda: None,
                          loop_thread=None).start()
    try:
        for n in range(3):
            time.sleep(1.3 + n * 0.3)
            began = time.time()
            _hold_in_a_thread(1900)
            took = time.time() - began
            assert _wait_for(lambda n=n: len(w.records()) == n + 1, 5), n
            rec = w.records()[-1]
            assert took - 0.1 <= rec["seconds"] <= took + 0.5, (n, took, rec["seconds"])
            assert abs(rec["at"] - began) < 0.4, n
    finally:
        w.stop()


def _reading(began: float, seconds: float, func: str) -> list:
    """The snapshot and end messages of a freeze, in which *func* held the GIL."""
    return [{"t": "snapshot", "id": f"1-{func}", "at": time.time(), "mono": began,
             "after_s": 0.8 * seconds, "took_ms": 1.0, "late_s": 0.0, "stopped": False,
             "consistent": True, "locked": True, "holder": 1, "moving": False, "threads": [
                 {"ident": 1, "native": 7, "error": None, "frames": [["a.py", 3, func]]}]},
            {"t": "end", "id": f"1-{func}", "n": None, "gap_s": seconds, "late_s": 0.0,
             "held_from": 0.0, "held_to": seconds, "held_by": 7, "held_cpu": 0.0}]


def test_a_freeze_whose_reading_comes_too_late_is_recorded_at_once_and_only_once(monkeypatch):
    w = _watch_without_helper(monkeypatch)
    late: list = []
    monkeypatch.setattr(w._link, "receive", lambda: [late.pop(0) for _ in range(len(late))])
    w.start()
    try:
        time.sleep(0.5)
        now = time.monotonic()
        w._ticker._gaps.append((now - 2, now))
        assert _wait_for(lambda: len(w.records()) == 1, 3)
        assert w.records()[0]["seconds"] == 2.0 and w.records()[0]["source"] == "after"
        late += _reading(now - 2, 2.0, "old")
        time.sleep(0.5)
        assert not late and len(w.records()) == 1
        # the next freeze gets its own reading, also when the late one comes with it
        now = time.monotonic()
        late += _reading(now - 9, 2.0, "old") + _reading(now - 0.6, 0.6, "new")
        w._ticker._gaps.append((now - 0.6, now))
        assert _wait_for(lambda: len(w.records()) == 2, 3)
        rec = w.records()[1]
        assert rec["source"] == "helper" and "in new" in rec["where"] and rec["seconds"] == 0.6
    finally:
        w.stop()


def test_a_freeze_that_goes_on_while_the_keeper_reads_the_helper_is_recorded(monkeypatch):
    """Python ran for one moment, in which the keeper began to read; the helper read
    the freeze in the second part."""
    w = _watch_without_helper(monkeypatch)
    answers, calls = [], []

    def receive():
        calls.append(1)
        if len(calls) == 3:
            time.sleep(0.6)
            now = time.monotonic()
            w._ticker._gaps.extend([(now - 0.6, now - 0.3), (now - 0.3, now)])
            answers.extend(_reading(now - 0.6, 0.6, "new"))
        return []

    monkeypatch.setattr(w._link, "receive", receive)
    monkeypatch.setattr(w._link, "ask",
                        lambda timeout: [answers.pop(0) for _ in range(len(answers))])
    w.start()
    try:
        assert _wait_for(lambda: len(calls) > 6, 5)
        rec, = w.records()
        assert rec["source"] == "helper" and "in new" in rec["where"]
        assert rec["seconds"] == 0.3
    finally:
        w.stop()


@pytest.mark.parametrize("during_the_round", [True, False])
def test_cpu_time_read_after_a_freeze_is_not_taken_for_that_before_it(
        monkeypatch, during_the_round):
    w = _watch_without_helper(monkeypatch)
    before, rounds = [], []
    monkeypatch.setattr(w, "_gil_stall", lambda away, began, cpu, *rest: before.append(cpu))

    def freeze():
        now = time.monotonic()
        w._ticker._gaps.append((now - 0.6, now))

    def check_loop():
        rounds.append(1)
        if len(rounds) == 3 and during_the_round:
            freeze()

    monkeypatch.setattr(w, "_check_loop", check_loop)
    w.start()
    try:
        if not during_the_round:
            assert _wait_for(lambda: len(rounds) > 2, 5)
            real, waits = w._link.receive, []

            def receive():
                if not waits:
                    waits.append(1)
                    freeze()
                return real()

            monkeypatch.setattr(w._link, "receive", receive)
        assert _wait_for(lambda: before, 5)
        assert [cpu is None for cpu in before] == [during_the_round]
    finally:
        w.stop()


def test_an_answer_is_told_from_an_older_one(monkeypatch):
    """An ``end`` the helper still had to send comes alone, before the answer."""
    one = sl.HelperLink(threshold=1, poll=1, loop_thread=None)
    one.ready, one._proc = True, object()
    sent: list = []
    old, answer = {"t": "end", "id": "x", "n": None}, {"t": "end", "id": None, "n": 1}
    batches = [[old], [], [answer]]
    monkeypatch.setattr(one, "_send", sent.append)
    monkeypatch.setattr(one, "receive", lambda: batches.pop(0))
    assert one.ask(5.0) == [old, answer]
    assert sent == [{"t": "resumed", "n": 1}] and not batches


@pytest.mark.parametrize("line", [b"no json", b"[" * 100_000], ids=["no-json", "deep"])
def test_a_line_that_cannot_be_read_ends_the_helper_and_not_the_watching(link, line):
    one = link()
    assert _ready(one), one.reason
    one._in = line + b"\n"
    assert one.ask(5.0) == []
    assert not one.running and not one.ready
    assert one.reason == "the freeze helper sent something that cannot be read"


def test_the_helper_leaves_out_a_line_it_cannot_read():
    w = sh.Watcher(lambda message: None)
    w.feed(["no json", "[" * 100_000, '{"t": "beat"}'])
    assert [w._inbox.get_nowait() for _ in range(w._inbox.qsize())] == [{"t": "beat"}, None]


def test_the_helper_answers_a_question_with_its_number(link):
    one = link()
    assert _ready(one), one.reason
    assert [[m["n"] for m in one.ask(5.0)] for _ in range(2)] == [[1], [2]]


def test_a_freeze_that_begins_while_the_keeper_asks_about_another_keeps_its_reading(monkeypatch):
    w = _watch_without_helper(monkeypatch)
    pending: list = []
    monkeypatch.setattr(w._link, "receive",
                        lambda: [pending.pop(0) for _ in range(len(pending))])
    w.start()
    try:
        time.sleep(0.3)
        now = time.monotonic()
        later = [(now - 0.6, now)]

        def settle():
            for began, ended in later:
                w._ticker._gaps.append((began, ended))
                pending.extend(_reading(began, ended - began, "second"))
            later.clear()

        monkeypatch.setattr(w._ticker, "settle", settle)
        w._ticker._gaps.append((now - 1.3, now - 0.7))
        pending.extend(_reading(now - 1.3, 0.6, "first"))
        assert _wait_for(lambda: len(w.records()) == 2, 5)
        assert [(r["source"], r["seconds"]) for r in w.records()] == [("helper", 0.6)] * 2
        assert ["in first" in r["where"] for r in w.records()] == [True, False]
        assert "in second" in w.records()[1]["where"]
    finally:
        w.stop()


def test_a_freeze_that_begins_as_the_sign_of_life_is_given_counts_from_there(monkeypatch):
    w = _watch_without_helper(monkeypatch)
    beats: list = []

    def beat(names):
        beats.append(1)
        if len(beats) == 3:
            time.sleep(0.45)
            now = time.monotonic()
            w._ticker._gaps.append((now - 0.4, now))

    monkeypatch.setattr(w._link, "beat", beat)
    w.start()
    try:
        assert _wait_for(lambda: len(beats) > 5, 5)
        assert [r["seconds"] for r in w.records()] == [0.4]
    finally:
        w.stop()


@pytest.mark.parametrize("gaps, recorded", [
    # the keeper gave no sign of life for the whole time
    ([(0.8, 0.4), (0.4, 0.0)], [0.4]),
    # late wake-ups one after the other: slow, not frozen
    ([(1.0 - n * 0.1, 0.9 - n * 0.1) for n in range(10)], []),
])
def test_a_silent_keeper_without_a_helper(monkeypatch, gaps, recorded):
    w = _watch_without_helper(monkeypatch)
    real, calls = w._stop, []

    class _LateStop:
        def wait(self, timeout=None):
            calls.append(1)
            if len(calls) == 3:
                time.sleep(1.0)
                now = time.monotonic()
                w._ticker._gaps.extend((now - a, now - b) for a, b in gaps)
            return real.wait(timeout)

        def __getattr__(self, name):
            return getattr(real, name)

    w._stop = _LateStop()
    w.start()
    try:
        time.sleep(2.0)
        assert len(calls) > 5
        assert [r["seconds"] for r in w.records()] == recorded
    finally:
        w.stop()


@pytest.mark.parametrize("hold", [1300, 1900])
def test_a_short_freeze_that_begins_during_the_readings_is_recorded(watch, monkeypatch, hold):
    """Shorter than two polls, so the helper does not read it."""
    reading = threading.Event()
    real = sw._ev.system_sample

    def slow_sample():
        reading.set()
        time.sleep(0.4)
        reading.clear()
        return real()

    monkeypatch.setattr(sw._ev, "system_sample", slow_sample)
    w = watch(threshold=1.1, poll=1.0)
    for n in range(2):
        time.sleep(1.2)
        reading.clear()
        assert reading.wait(5)
        _hold_in_a_thread(hold)
        assert _wait_for(lambda n=n: len(w.records()) == n + 1, 4), n
        assert abs(w.records()[-1]["seconds"] - hold / 1000) < 0.5


def test_slow_work_of_the_keeper_is_no_freeze(watch, monkeypatch, tmp_path, caplog):
    """The keeper needs longer than the threshold for its own readings, as while
    the PC loads a large file: no freeze, no snapshot, and the slow reading is
    named."""
    file = tmp_path / "snap.log"
    w = watch(snapshot_file=lambda: file)
    real = sw._ev.system_sample
    caplog.set_level("DEBUG", logger="localm")
    monkeypatch.setattr(sw._ev, "system_sample", lambda: (time.sleep(1.2), real())[1])
    time.sleep(4)
    assert w.records() == [] and not file.exists()
    assert w.helper_ready
    assert "its own readings were slow" in caplog.text and "system state 1.2 s" in caplog.text


def test_a_helper_that_is_killed_is_noticed_and_started_again(watch, monkeypatch):
    w = watch()
    pid = w._link.pid
    os.kill(pid, signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL)
    assert _wait_for(lambda: not w.helper_ready)
    assert "ended unexpectedly" in w.helper_note
    t = threading.Thread(target=_hold_gil, args=(1200,))
    t.start()
    t.join()
    assert _wait_for(lambda: w.records())
    rec = w.records()[0]
    assert rec["source"] == "after" and "ended unexpectedly" in rec["source_note"]
    monkeypatch.setattr(sl, "_RESTART_AFTER_S", 0.0)
    assert _wait_for(lambda: w.helper_ready, 20), w.helper_note
    assert w._link.pid != pid


def test_a_helper_that_fails_says_why(link, monkeypatch, tmp_path):
    source = Path(sh.__file__).read_text(encoding="utf-8")
    mark = "        away = now - self._last\n"
    assert source.count(mark) == 1
    (tmp_path / "_stall_helper.py").write_text(
        source.replace(mark, '        raise RuntimeError("broken here")\n'), encoding="utf-8")
    monkeypatch.setattr(sl, "__file__", str(tmp_path / "_stall_link.py"))
    one = link()
    assert _wait_for(lambda: one.receive() == [] and not one.running, 20)
    assert "broken here" in one.reason


def _suspend(pid: int) -> None:
    if sys.platform != "win32":
        os.kill(pid, signal.SIGSTOP)
        return
    from ctypes import wintypes as W
    k, nt = ctypes.WinDLL("kernel32"), ctypes.WinDLL("ntdll")
    k.OpenProcess.restype = W.HANDLE
    nt.NtSuspendProcess.argtypes = [W.HANDLE]
    handle = k.OpenProcess(0x0800, False, pid)
    assert handle and nt.NtSuspendProcess(handle) == 0


def test_a_helper_that_stands_still_is_noticed_and_ended(watch):
    w = watch()
    pid = w._link.pid
    _suspend(pid)
    assert _wait_for(lambda: not w.helper_ready, 15)
    assert "does not respond" in w.helper_note
    assert _wait_for(lambda: not _pid_runs(pid))


# -- the watching rules ----------------------------------------------------- #

class _Server:
    """What a ``Watcher`` sees of a server that holds still."""

    def __init__(self):
        self.reads, self.wanted = 0, True

    def gil(self):
        return True, 4096, 7

    def gil_wanted(self):
        return self.wanted

    def native_id(self, _at):
        return 5

    def snapshot(self):
        self.reads += 1
        return {"consistent": True, "locked": True, "holder": 1, "moving": False,
                "threads": [{"ident": 1, "native": 5, "frames": [["a.py", 3, "f"]],
                             "error": None}]}

    def stopped(self):
        return False

    def thread_cpu(self, _native):
        return 0.0

    def ended(self, _wait):
        return True


@pytest.fixture
def watcher(tmp_path):
    sent = []
    w = sh.Watcher(sent.append)
    server = _Server()
    w._reader = w._source = server
    w._greeted = True
    w._threshold, w._poll, w._step = 0.4, 0.05, 0.02
    w._file = str(tmp_path / "snap.log")
    thread = threading.Thread(target=w.run, daemon=True)
    thread.start()
    threading.Thread(target=w.write_texts, daemon=True).start()
    w._inbox.put({"t": "beat"})
    yield w, server, sent, Path(w._file)
    w._inbox.put({"t": "stop"})
    w._inbox.put(None)
    thread.join(5)


def test_a_freeze_that_begins_while_the_keeper_works_is_found(watcher):
    """The keeper has said ``busy`` and cannot go on: a thread keeps the GIL."""
    w, server, sent, _file = watcher
    w._inbox.put({"t": "busy"})
    assert _wait_for(lambda: server.reads == 1, 3)
    w._inbox.put({"t": "beat"})
    assert _wait_for(lambda: any(m["t"] == "end" for m in sent), 3)
    assert next(m for m in sent if m["t"] == "end")["held_by"] == 5


def test_a_busy_keeper_is_not_a_freeze(watcher):
    """One thread runs Python code all the time and nobody waits for the GIL."""
    w, server, _sent, _file = watcher
    server.wanted = False
    w._inbox.put({"t": "busy"})
    time.sleep(1.0)
    assert server.reads == 0
    w._inbox.put({"t": "beat"})
    assert _wait_for(lambda: server.reads == 1, 3)


def test_one_freeze_is_read_once_and_the_next_one_again(watcher):
    w, server, sent, _file = watcher
    assert _wait_for(lambda: server.reads == 1, 3)
    time.sleep(0.6)
    assert server.reads == 1
    w._inbox.put({"t": "resumed"})
    assert _wait_for(lambda: any(m["t"] == "end" for m in sent))
    end = next(m for m in sent if m["t"] == "end")
    assert end["held_by"] == 5 and end["held_to"] - end["held_from"] >= 0.5
    w._inbox.put({"t": "beat"})
    assert _wait_for(lambda: server.reads == 2, 3)


def test_a_disk_that_does_not_answer_holds_up_only_the_file(watcher, monkeypatch):
    w, server, sent, _file = watcher
    gate = threading.Event()
    monkeypatch.setattr(sh, "open", lambda *a, **k: gate.wait(30) and open(*a, **k),
                        raising=False)
    try:
        assert _wait_for(lambda: server.reads == 1, 3)
        assert _wait_for(lambda: any(m["t"] == "snapshot" for m in sent), 1)
        w._inbox.put({"t": "resumed"})
        assert _wait_for(lambda: any(m["t"] == "end" for m in sent), 1)
    finally:
        gate.set()


def test_a_disk_that_does_not_answer_does_not_hold_up_the_record(watch, monkeypatch):
    from localm import thread_places
    gate = threading.Event()
    monkeypatch.setattr(thread_places.linecache, "getline",
                        lambda *a: gate.wait(30) and "" or "")
    monkeypatch.setattr(thread_places.linecache, "cache", {})
    w = watch(trace_sink=lambda text: gate.wait(30))
    try:
        t = threading.Thread(target=_hold_gil, args=(1200,))
        t.start()
        t.join()
        assert _wait_for(lambda: w.records(), 6)
        assert "in _hold_gil" in w.records()[0]["frames"][0]
    finally:
        gate.set()


def test_a_helper_that_was_late_itself_first_takes_what_waits(watcher, monkeypatch):
    """As after sleep: the clock jumps for the helper and the server's sign of
    life is already in the pipe."""
    w, server, _sent, _file = watcher
    w._inbox.put({"t": "beat"})
    jump = [0.0]
    real = time.monotonic
    monkeypatch.setattr(sh.time, "monotonic", lambda: real() + jump[0])
    time.sleep(0.05)
    jump[0] = 60.0
    time.sleep(0.03)
    w._inbox.put({"t": "beat"})
    time.sleep(0.2)
    assert server.reads == 0


def test_the_end_of_the_server_is_noted_only_after_a_freeze_that_stayed_open(watcher):
    w, server, _sent, file = watcher
    assert _wait_for(lambda: server.reads == 1 and file.exists(), 3)
    w._inbox.put(None)
    assert _wait_for(lambda: re.search(
        r"the server process ended \d+ s after this snapshot "
        r"\(pid \d+, \d{4}-\d\d-\d\d \d\d:\d\d:\d\d, freeze [\d-]+\) =====",
        file.read_text("utf-8")), 5)


@pytest.mark.parametrize("last", ["beat", "stop"])
def test_a_normal_end_after_a_past_freeze_writes_nothing(watcher, last):
    w, server, _sent, file = watcher
    assert _wait_for(lambda: server.reads == 1 and file.exists(), 3)
    w._inbox.put({"t": "resumed"})
    w._inbox.put({"t": last})
    w._inbox.put(None)
    time.sleep(0.5)
    assert "the server process ended" not in file.read_text("utf-8")


def test_a_stack_that_moves_is_given_only_as_far_as_both_readings_agree():
    a = [["x.py", 1, "b1"], ["x.py", 9, "a1"], ["x.py", 20, "run"]]
    b = [["x.py", 5, "b2"], ["x.py", 11, "a2"], ["x.py", 20, "run"]]
    assert sh.common_outer(a, b) == [["x.py", 20, "run"]]
    assert sh.common_outer(a, a) == a
    assert sh.common_outer(a, []) == []


_ENDING = '''
import ctypes, json, random, sys, threading, time
from localm.inference import _stall_link as sl
from localm.inference import _stall_watch as sw
hold = (ctypes.PyDLL("kernel32").Sleep if sys.platform == "win32"
        else lambda ms: ctypes.PyDLL(None).usleep(ms * 1000))
if sys.platform == "win32":
    ctypes.WinDLL("kernel32").SetErrorMode(0x8003)
def deep(n):
    return n if n == 0 else deep(n - 1) + 1
def churn():
    while True:
        for _ in range(20):
            deep(random.randint(50, 700))
gate = threading.Event()
def idle(n):
    return gate.wait() if n == 0 else idle(n - 1)
for _ in range(30):
    threading.Thread(target=idle, args=(20,), daemon=True).start()
sw._ev.desktop_probe = lambda *a, **k: {"note": "off"}
sl._SILENT_BEATS = 400  # 20 s of beats
seen = []
w = sw.StallWatch(threshold=1.0, poll=0.05, heartbeat_gap=lambda: None,
                  loop_thread=threading.main_thread().ident)
add = w._add
w._add = lambda rec: (seen.append(rec["source"]), add(rec))
alive = threading.Event()
beat = w._link.beat
w._link.beat = lambda names: (beat(names), alive.set())
def whole_round():
    # False: after 120 s it was still recording.
    end = time.monotonic() + 120
    for _ in range(2):
        alive.clear()
        recorded = len(seen)
        while not alive.wait(60):
            assert recorded < len(seen), "the stall watch gives no sign of life"
            if time.monotonic() > end:
                return False
            recorded = len(seen)
    return True
w.start()
end = time.monotonic() + 60
while not w.helper_ready and time.monotonic() < end:
    time.sleep(0.05)
assert w.helper_ready, w.helper_note
for _ in range(4):
    threading.Thread(target=churn, daemon=True).start()
going = whole_round()
freezes = lost = 0
end = time.monotonic() + 150
while going and time.monotonic() < end and (freezes < 12 or seen.count("helper") < 3):
    before = len(seen)
    long = freezes % 3 == 0
    hold(1250 if long else random.randint(950, 1080))
    over = time.monotonic()
    while w._ticker._last < over:
        time.sleep(0.01)
    going = whole_round()
    if going:
        freezes += 1
        lost += long and len(seen) == before
note = w.helper_note
w.stop()
print(json.dumps({"freezes": freezes, "lost": lost, "recorded": len(seen),
                  "helper": seen.count("helper"), "note": note}))
'''


def test_freezes_that_end_during_the_reading_do_not_end_the_server():
    """Each freeze begins only after the stall watch has recorded the one before and
    given a new sign of life, so the readings do not depend on how long a record takes.
    The busy threads start once the helper is ready. Every freeze longer than the
    threshold (every third one, at least three) is recorded.

    Skipped, with what it saw, when recording the pauses the machine made by itself left
    no time for nine freezes and none was lost."""
    out = subprocess.run([sys.executable, "-c", _ENDING], cwd=ROOT, capture_output=True,
                         text=True, timeout=600)
    assert out.returncode == 0, (hex(out.returncode & 0xFFFFFFFF), out.stderr[-1500:])
    got = json.loads(out.stdout.splitlines()[-1])
    assert got["lost"] == 0, got
    if got["freezes"] < 9 and got["recorded"] > 2 * got["freezes"]:
        pytest.skip(f"this machine is too busy: {got}")
    assert got["helper"] >= 3 and got["freezes"] >= 9, got


# -- the first moments after the start --------------------------------------- #

def test_a_freeze_right_after_the_start_is_read_while_it_lasts(link):
    """The helper has what it needs when ``start`` returns, before anything it wrote
    since was read."""
    one = link()
    assert one.pid is not None and not one._out
    stop = threading.Event()
    waits = threading.Thread(target=lambda: [None for _ in iter(lambda: stop.wait(0.01), True)])
    waits.start()
    try:
        _hold_gil(3000)
    finally:
        stop.set()
        waits.join()
    shots: list = []
    assert _wait_for(lambda: shots.extend(one.receive()) or shots)
    assert one.ready and shots[0]["holder"] == threading.get_ident()
    assert any(f[2] == "_hold_gil" for row in shots[0]["threads"]
               if row["ident"] == shots[0]["holder"] for f in row["frames"])


def test_time_in_which_the_server_could_not_listen_does_not_end_the_helper(link, monkeypatch):
    monkeypatch.setattr(sl, "_START_S", 0.2)
    one = link()
    time.sleep(1.0)
    one.beat(sw.native_names())
    assert one.running, one.reason
    assert _ready(one), one.reason


def test_a_helper_that_never_answers_is_given_up_after_its_rounds(link, monkeypatch, tmp_path):
    (tmp_path / "_stall_helper.py").write_text("import time; time.sleep(60)", encoding="utf-8")
    monkeypatch.setattr(sl, "__file__", str(tmp_path / "_stall_link.py"))
    monkeypatch.setattr(sl, "_START_S", 3.0)
    monkeypatch.setattr(sl, "_ANSWER_S", 0.1)
    one = link(poll=0.1)
    for _ in range(30):
        one.beat({})
    assert one.running, one.reason
    one.beat({})
    assert not one.running
    assert one.reason == "the freeze helper did not finish its start check"


def test_a_slow_first_round_is_no_freeze(link):
    """Until the first sign of life; after it a missing one is a freeze."""
    one = link()
    assert _ready(one), one.reason
    time.sleep(3 * _THRESHOLD)
    assert one.receive() == []
    one.beat(sw.native_names())
    shots: list = []
    assert _wait_for(lambda: shots.extend(one.receive()) or shots)


def test_the_check_thread_is_recorded_on_the_line_it_waits_on(monkeypatch):
    """Also when it stood still on the way there."""
    canary, real, asked = sl._Canary(), sw.live_frames, []
    early = [("x.py", canary._inner.__code__.co_firstlineno, "_inner")]

    def frames():
        asked.append(1)
        return {canary._thread.ident: early} if len(asked) < 4 else real()

    monkeypatch.setattr(sw, "live_frames", frames)
    try:
        said = canary.start()
        assert [tuple(f) for f in said["frames"]] == real()[said["ident"]]
        assert said["frames"][0][1] > early[0][1]
    finally:
        canary.stop()


def test_a_check_thread_missing_in_an_unsteady_reading_is_looked_for_again():
    canary = {"ident": 7, "frames": [["x.py", 1, "f"]]}
    row = {"ident": 7, "frames": canary["frames"]}
    shots = [{"consistent": False, "threads": []}, {"consistent": True, "threads": [row]}]

    class _Reader:
        def snapshot(self):
            return shots.pop(0)

    sh.Watcher(lambda message: None)._check_canary(_Reader(), canary)
    assert shots == []
    shots.append({"consistent": True, "threads": []})
    with pytest.raises(sh.LayoutError, match="was not found"):
        sh.Watcher(lambda message: None)._check_canary(_Reader(), canary)


def test_a_freeze_before_the_ticker_s_first_line_is_a_gap():
    stop = threading.Event()
    ticker = sw._Ticker(0.05, stop)
    run = ticker._run
    ticker._run = lambda: (time.sleep(0.5), run())
    time.sleep(0.3)
    began = time.monotonic()
    ticker.start()
    gaps: list = []
    try:
        assert _wait_for(lambda: gaps.extend(ticker.take()) or gaps)
    finally:
        stop.set()
    assert gaps[0][0] >= began and gaps[0][1] - gaps[0][0] >= 0.5


def test_no_snapshot_is_written_once_writing_is_no_longer_allowed(watch, tmp_path):
    file = tmp_path / "hang_x-snapshot_1.log"
    allowed = [False]
    w = watch(snapshot_file=lambda: file, may_write=lambda: allowed[0])
    time.sleep(3 * _POLL)

    def hold() -> None:
        t = threading.Thread(target=_hold_gil, args=(1800,))
        t.start()
        t.join()

    hold()
    assert _wait_for(lambda: len(w.records()) == 1)
    assert w.records()[0]["source"] == "helper"
    assert not file.exists() or file.read_text(encoding="utf-8") == ""

    allowed[0] = True
    time.sleep(3 * _POLL)
    hold()
    assert _wait_for(lambda: len(w.records()) == 2)
    assert _wait_for(lambda: file.exists() and "FREEZE SNAPSHOT" in file.read_text(encoding="utf-8"))
