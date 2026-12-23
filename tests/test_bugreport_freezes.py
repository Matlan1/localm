# SPDX-License-Identifier: AGPL-3.0-or-later
"""A report shows the freeze the run ended in, not the oldest one of the run,
and a crash names the module Windows recorded."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

import pytest

import localm.config as cfg
from localm import bugreport
from localm.bugreport import assembly, crash_guard, freezes, winevent

PID = 987_654


def _at(clock: str) -> float:
    return time.mktime(time.strptime(f"2026-12-17 {clock}", "%Y-%m-%d %H:%M:%S"))


def _stack(name: str, ident: int, frame: str, tag: str = "") -> str:
    return (f'Thread 0x{ident:08x} "{name}" daemon=True{tag} (most recent call first):\n'
            f"  {frame}\n"
            '  File "/x/lib/python3.12/threading.py", line 1012 in run\n\n')


_LOOP = _stack("localm-server", 0x3d08,
               'File "/x/lib/python3.12/asyncio/windows_events.py", line 774 in _poll',
               " [event loop thread]")
_IDLE = _stack("pool_1", 0x5000, 'File "/x/lib/python3.12/threading.py", line 355 in wait')

#: The hang file of a run of localm 0.3.6 with three freezes, the last one 21 s
#: before 08:04:05: two blocks for the first, three for the second, one for the third.
OLD_RUN = (
    f"\n===== LOCALM STALL WATCH: native dump while Python was blocked (pid {PID}, "
    "2026-12-17 07:09:10) =====\nTimeout (0:00:10)!\nthe event loop thread was in FIRST-FREEZE\n"
    + _LOOP + _IDLE * 60 +
    f"\n===== LOCALM STALL WATCH: native dump while Python was blocked (pid {PID}, "
    "2026-12-17 07:09:27) =====\n[read when the stall ended: gil stall, cause blocked-native]\n"
    "FIRST-EVIDENCE\n"
    f"\n===== LOCALM HANG WATCHDOG: event loop stalled 19.4s (pid {PID}, "
    "2026-12-17 07:40:56) =====\nthe event loop thread was in SECOND-FREEZE\n" + _LOOP +
    f"\n===== LOCALM STALL WATCH: native dump while Python was blocked (pid {PID}, "
    "2026-12-17 07:40:56) =====\nTimeout (0:00:10)!\nthe event loop thread was in SECOND-FREEZE\n"
    + _LOOP +
    f"\n===== LOCALM STALL WATCH: native dump while Python was blocked (pid {PID}, "
    "2026-12-17 07:40:56) =====\n[read when the stall ended: gil stall, cause loop-running]\n"
    "SECOND-EVIDENCE\n"
    f"\n===== LOCALM HANG WATCHDOG: event loop stalled 21.1s (pid {PID}, "
    "2026-12-17 08:04:05) =====\nthe event loop thread was in THIRD-FREEZE\n" + _LOOP + _IDLE)


def _snapshot(began: float, *, ended: bool) -> str:
    fid = f"{PID}-{int(began * 1000)}"
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(began + 10))
    text = (f"\n===== LOCALM FREEZE SNAPSHOT: read while the server was frozen (pid {PID}, "
            f"{stamp}, freeze {fid}) =====\nNo sign of life for 10.0 s; read in 6 ms\n"
            "Thread localm-comgr-temp held the GIL, in sweep\n"
            + _stack("localm-comgr-temp", 0x1f8c,
                     'File "/x/localm/comgr_temp.py", line 318 in sweep', " [held the GIL]")
            + _LOOP + _IDLE)
    if ended:
        gone = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(began + 21))
        text += (f"===== LOCALM FREEZE SNAPSHOT: the server process ended 11 s after this "
                 f"snapshot (pid {PID}, {gone}, freeze {fid}) =====\n")
    return text


def _write(home, name: str, text: str, at: float | None = None):
    logs = home / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / name
    path.write_text(text, encoding="utf-8")
    if at is not None:
        os.utime(path, (at, at))
    return path


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    return tmp_path


def test_blocks_of_one_freeze_are_put_together():
    found = freezes.parse_freezes([OLD_RUN])
    assert [len(f.blocks) for f in found] == [2, 3, 1]
    assert [round(f.seconds) for f in found] == [10, 19, 21]
    assert found[-1].began == pytest.approx(_at("08:04:05") - 21.1)


def test_the_newest_freeze_comes_first_and_whole(home):
    _write(home, f"hang_2026-12-17_070524_{PID}.log", OLD_RUN)
    text = bugreport._recent_hang_traces(pid=PID, since=0)
    assert text.splitlines()[0].startswith(
        "===== LOCALM HANG WATCHDOG: event loop stalled 21.1s")
    body, earlier = text.split("Earlier freezes of this run (2):")
    assert "THIRD-FREEZE" in body and "FIRST-FREEZE" not in body
    assert "SECOND-FREEZE" not in body and "EVIDENCE" not in body
    assert "07:40:36, 19 s: the event loop thread was in SECOND-FREEZE" in earlier
    assert "07:09:00, 10 s: the event loop thread was in FIRST-FREEZE" in earlier
    assert "truncated" not in text


def test_every_hang_file_of_the_run_is_read_and_the_snapshot_wins(home):
    """The hang alarm opens a file of its own; the newest file alone would hide
    what was read during the freeze."""
    began = time.time() - 60
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(began + 14))
    _write(home, f"hang_a-snapshot_{PID}.log", _snapshot(began, ended=False), began + 10)
    _write(home, f"hang_b_{PID}.log",
           f"\n===== LOCALM HANG ALARM: loop frozen (pid {PID}, {stamp}) =====\n"
           "the event loop thread was in ALARM-PLACE\n" + _LOOP + _IDLE +
           f"\n===== LOCALM HANG WATCHDOG: event loop stalled 14.0s (pid {PID}, {stamp}) =====\n"
           "the event loop thread was in WATCHDOG-PLACE\n" + _LOOP)
    text = bugreport._recent_hang_traces(pid=PID, since=0)
    assert text.splitlines()[0].startswith("===== LOCALM FREEZE SNAPSHOT")
    assert "comgr_temp.py:318 in sweep" in text and "Earlier freezes" not in text
    assert text.count("[event loop thread]") == 1
    assert "ALARM-PLACE" in text and "WATCHDOG-PLACE" in text


_HELD = _stack("freeze-thread", 0x5d54, 'File "/x/app/driver.py", line 22 in hold_in_c',
               " [held the GIL]")
_LOOP_BLOCKED = _stack("localm-server", 0x3d08, 'File "/x/app/work.py", line 28 in block_the_loop',
                       " [event loop thread]")
_LOOP_BUSY = _stack("localm-server", 0x3d08, 'File "/x/app/work.py", line 33 in loop_in_python',
                    " [event loop thread]")
_WORKER = _stack("indexer", 0x6000, 'File "/x/app/index.py", line 7 in build')
_TASK = ("----- asyncio tasks (await stacks) -----\n\n--- task Task-7 ---\n"
         '  File "/x/app/route.py", line 9, in handler\n  awaiting: <Future pending>\n')


def _list(kind: str, at: float, lasted: float, place: str, threads: str) -> str:
    """The block the hang watchdog or the hang alarm writes at *at* (epoch seconds)."""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(at))
    said = (f"event loop stalled {lasted:.1f}s" if kind == "HANG WATCHDOG" else
            f"server event loop frozen for {lasted:.0f}s")
    return (f"\n===== LOCALM {kind}: {said} (pid {PID}, {stamp}) =====\n"
            f"the event loop thread was in {place}\n{threads}")


def _gil_freeze(began: float, seconds: float, loop: str = _LOOP) -> str:
    """The snapshot and the record of a freeze the helper read after 2 s."""
    fid = f"{PID}-{int(began * 1000)}"
    seen, start = (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
                   for t in (began + 2, began))
    return (f"\n===== LOCALM FREEZE SNAPSHOT: read while the server was frozen (pid {PID}, "
            f"{seen}, freeze {fid}) =====\nNo sign of life for 2.0 s; read in 6 ms\n"
            "Thread freeze-thread held the GIL, in hold_in_c\n" + _HELD + loop + _IDLE +
            f"\n===== LOCALM STALL WATCH: gil stall of {seconds:.1f} s at {start} (pid {PID}, "
            f"freeze {fid}) =====\ndriver.py:22 in hold_in_c: thread freeze-thread held Python\n")


def _report(*texts: str, limit: int = 8000) -> str:
    return freezes.render_freezes(freezes.parse_freezes(list(texts)), limit)


@pytest.mark.parametrize("newest", [1, 2, 3])
def test_three_freezes_a_few_seconds_apart_are_all_named(newest):
    """A C call that kept the GIL for 4 s, then a blocked and a busy event loop, one and
    a half seconds apart."""
    began = _at("20:03:48")
    texts = [_gil_freeze(began, 4.1),
             _list("HANG WATCHDOG", began + 8, 2.2, "work.py:28 in block_the_loop",
                   _LOOP_BLOCKED + _IDLE)
             + _list("HANG ALARM", began + 9, 3, "work.py:28 in block_the_loop",
                     _LOOP_BLOCKED + _IDLE),
             _list("HANG ALARM", began + 16, 3, "work.py:33 in loop_in_python",
                   _LOOP_BUSY + _IDLE)][:newest]
    found = freezes.parse_freezes(texts)
    assert [len(f.blocks) for f in found] == [2, 2, 1][:newest]
    text = freezes.render_freezes(found, 8000)
    for place in ("in hold_in_c", "in block_the_loop", "in loop_in_python")[:newest]:
        assert place in text, place
    assert ("Earlier freezes of this run" in text) == (newest > 1)


def test_a_list_that_repeats_the_one_before_is_one_line_with_its_time():
    began = _at("20:03:48")
    threads = _HELD + _LOOP + _WORKER + _IDLE
    text = _report(_gil_freeze(began, 30).replace(_LOOP, _LOOP + _WORKER),
                   _list("HANG WATCHDOG", began + 9, 9, "_poll", threads)
                   + _list("HANG ALARM", began + 13, 13, "_poll", threads))
    assert ("(read 7 s after the list above: all 4 threads in both lists still stood at the "
            "same place)") in text
    assert "(read 4 s after the list above: all 4 threads in both lists" in text
    assert text.count("driver.py:22 in hold_in_c") == 2    # the record and one list
    assert text.count("index.py:7 in build") == 1
    assert "HANG WATCHDOG" in text and "HANG ALARM" in text


def test_a_list_that_differs_shows_the_threads_that_moved_the_event_loop_first():
    """The two lists of one freeze: the loop went on and stopped at another place."""
    began = _at("20:03:48")
    moved = _WORKER.replace("line 7 in build", "line 8 in store")
    text = _report(_gil_freeze(began, 30).replace(_LOOP, _LOOP + _WORKER),
                   _list("HANG WATCHDOG", began + 9, 9, "work.py:28 in block_the_loop",
                         _HELD + moved + _LOOP_BLOCKED + _IDLE))
    later = text[text.index("HANG WATCHDOG"):]
    assert "(read 7 s after the list above: 2 threads in both lists still stood at the same " \
           "place; the others:)" in later
    others = later.partition("the others:)")[2]
    assert 0 < others.index("work.py:28 in block_the_loop\n") < others.index("index.py:8 in store")
    assert "hold_in_c" not in later and "pool_1" not in later


def test_a_stack_that_differs_only_in_its_callers_is_another_place():
    began = _at("20:03:48")
    called = _WORKER.replace("line 1012 in run", "line 99 in other_caller")
    text = _report(_gil_freeze(began, 30).replace(_LOOP, _LOOP + _WORKER),
                   _list("HANG WATCHDOG", began + 9, 9, "_poll", _HELD + _LOOP + called + _IDLE))
    assert "line 99 in other_caller" in text or "threading.py:99 in other_caller" in text


def test_threads_that_came_or_went_are_named_unless_they_only_wait():
    began = _at("20:03:48")
    more = _IDLE.replace("0x00005000", "0x00005001")
    text = _report(_gil_freeze(began, 30),
                   _list("HANG WATCHDOG", began + 9, 9, "_poll", _HELD + _LOOP + more))
    assert ("all 2 threads in both lists still stood at the same place; 1 waiting thread came, "
            "1 waiting thread went)") in text
    text = _report(_gil_freeze(began, 30),
                   _list("HANG WATCHDOG", began + 9, 9, "_poll", _LOOP + _WORKER + _IDLE))
    later = text[text.index("HANG WATCHDOG"):]
    assert "index.py:7 in build" in later
    assert ('"freeze-thread" daemon=True [held the GIL]: no longer there, it was in '
            in later and "driver.py:22 in hold_in_c" in later)


@pytest.mark.parametrize("read_before", [True, False])
def test_the_tasks_the_alarm_wrote_stay_in_the_report(read_before):
    began = _at("20:03:48")
    text = _report(*([_gil_freeze(began, 30)] if read_before else []),
                   _list("HANG ALARM", began + 13, 13, "_poll", _HELD + _LOOP + _IDLE + _TASK))
    assert "--- task Task-7 ---" in text and "in handler" in text


def test_an_earlier_freeze_names_every_place_its_lists_show():
    """Two freezes that no time tells apart are one here, and both places are named."""
    began = _at("20:03:48")
    snapshot = _gil_freeze(began, 4).partition("\n===== LOCALM STALL WATCH")[0]
    found = freezes.parse_freezes([
        snapshot,
        _list("HANG WATCHDOG", began + 6, 2, "work.py:28 in block_the_loop", _LOOP_BLOCKED + _IDLE),
        _list("HANG ALARM", began + 60, 3, "work.py:33 in loop_in_python", _LOOP_BUSY)])
    assert [len(f.blocks) for f in found] == [2, 1]
    earlier = freezes.render_freezes(found, 8000).partition("Earlier freezes")[2]
    assert "held the GIL, in hold_in_c; later: the event loop thread was in work.py:28" in earlier


def test_a_long_first_list_does_not_push_out_what_moved_later():
    began = _at("20:03:48")
    many = "".join(_stack(f"w{i}", 0x9000 + i, 'File "/x/app/a.py", line 3 in f') for i in range(90))
    text = _report(_gil_freeze(began, 30).replace(_LOOP, _LOOP + many),
                   _list("HANG ALARM", began + 9, 9, "work.py:28 in block_the_loop",
                         _HELD + _LOOP_BLOCKED + many + _IDLE + _TASK))
    assert "truncated" in text and len(text) < 8600
    assert "work.py:28 in block_the_loop\n" in text.partition("the others:)")[2]
    assert "--- task Task-7 ---" in text


def test_idle_threads_take_one_line_each_and_the_loop_keeps_its_stack():
    text = freezes.fold_idle_threads(_LOOP + _IDLE + _stack(
        "worker", 7, 'File "/x/localm/a.py", line 3 in f'))
    assert 'Thread 0x00005000 "pool_1" daemon=True: idle in threading.py:355 in wait' in text
    assert text.count("line 1012 in run") == 2
    assert "[event loop thread] (most recent call first):" in text
    assert 'File "/x/localm/a.py", line 3 in f' in text


def test_the_thread_that_held_the_gil_keeps_its_stack_wherever_it_stands():
    held = _IDLE.replace(" daemon=True", " daemon=True [held the GIL]")
    assert freezes.fold_idle_threads(held + _IDLE).count("line 1012 in run") == 1


def _long_record(began: float) -> str:
    fid = f"{PID}-{int(began * 1000)}"
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(began))
    lines = "".join(f"2026-12-17 08:00:00,000 INFO    localm: {'x' * 250} {i}\n" for i in range(40))
    return (f"\n===== LOCALM STALL WATCH: gil stall of 12.0 s at {stamp} (pid {PID}, freeze {fid}) "
            "=====\nWHERE-LINE\nCause: a thread held it\n\n-- What the server was doing --\n"
            f"SERVER-LINE\n\n-- Log lines around the stall --\n{lines}")


def test_long_log_lines_never_push_out_the_thread_that_held_the_gil(home):
    began = time.time() - 60
    _write(home, f"hang_1_{PID}.log", _long_record(began))
    _write(home, f"hang_1-snapshot_{PID}.log", _snapshot(began, ended=False)
           + "".join(_stack(f"w{i}", 100 + i, 'File "/x/localm/a.py", line 3 in f') for i in range(60)))
    text = bugreport._recent_hang_traces(pid=PID, since=0)
    assert text.index("WHERE-LINE") < text.index("held the GIL, in sweep")
    assert "comgr_temp.py:318 in sweep" in text and "SERVER-LINE" in text
    assert text.index("in sweep") < text.index("SERVER-LINE")
    assert len(text) < 20_600


def test_what_is_cut_was_redacted_before(home, monkeypatch):
    """A cut inside a home path must not leave its account name behind."""
    from pathlib import Path
    account = home / "SOMEACCOUNT"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: account))
    began = time.time() - 60
    body = _long_record(began).replace("x" * 250, f"reading {account}{os.sep}models{os.sep}m.gguf")
    _write(home, f"hang_1_{PID}.log", body)
    for limit in range(1500, 1700):
        assert "SOMEACCOUNT" not in bugreport._recent_hang_traces(pid=PID, since=0, max_chars=limit), limit


def test_a_long_newest_freeze_is_cut_and_the_earlier_ones_stay_listed(home):
    long = OLD_RUN + _stack("x", 9, 'File "/x/localm/a.py", line 3 in f') * 400
    _write(home, f"hang_1_{PID}.log", long)
    text = bugreport._recent_hang_traces(pid=PID, since=0, max_chars=3000)
    assert "THIRD-FREEZE" in text and "trace truncated" in text
    assert text.rstrip().endswith("FIRST-FREEZE") and len(text) < 3700


# -- a crash and the freeze it ended ------------------------------------------ #

def _crash(home, *, trace="Windows fatal exception: access violation\n", crashed_at=None):
    run = crash_guard._crash_dir(home)
    marker = crash_guard._crash_marker_path(run, "abc")
    marker.write_text(
        json.dumps({"pid": PID, "context": {}, "diagnostics": True}), encoding="utf-8")
    began = time.time() - 7200
    os.utime(marker, (began, began))
    if trace:
        tp = crash_guard._crash_trace_path(run, "abc")
        tp.write_text(trace, encoding="utf-8")
        if crashed_at:
            os.utime(tp, (crashed_at, crashed_at))


@pytest.fixture
def crash(home, monkeypatch):
    from localm import instances
    monkeypatch.setattr(instances, "pid_alive", lambda pid: False)
    monkeypatch.setattr(bugreport, "_diagnostics_allowed", lambda: True)
    event = {"value": (None, "")}
    monkeypatch.setattr(winevent, "faulting_module", lambda pid, since, **k: event["value"])

    def report(**kw):
        _crash(home, **kw)
        path = bugreport.check_and_report_prior_crash(home=home)
        assert path is not None
        return path.read_text(encoding="utf-8")
    report.event = event
    return report


def _event(at: float) -> dict:
    return {"pid": PID, "at": at, "module": "python312.dll", "version": "3.12.16150.1013",
            "code": "0xc0000005", "offset": "0x287c00"}


def test_the_crash_of_a_frozen_server_names_module_and_freeze(home, crash):
    """The shape of the 0.3.6 crash: an older freeze in the same file, a fault
    trace without a frame."""
    now = time.time()
    shift = now - _at("08:04:05") - 5
    text = OLD_RUN
    for clock in ("07:09:10", "07:09:27", "07:40:56", "08:04:05"):
        text = text.replace(f"2026-12-17 {clock}", time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(_at(clock) + shift)))
    _write(home, f"hang_1_{PID}.log", text)
    crash.event["value"] = (_event(now - 5), "")
    report = crash()
    title = report.splitlines()[0]
    assert title == ("# localm bug report: localm server crashed - access violation in "
                     "python312.dll+0x287c00 after a 21 s freeze")
    assert "The server had been frozen for 21 s when it ended." in report
    assert ("python312.dll 3.12.16150.1013, offset 0x287c00, exception 0xc0000005"
            in report.split("## Faulting module (recorded by Windows)")[1][:200])
    stall = report.split("## Server stall")[1]
    assert stall.index("THIRD-FREEZE") < stall.index("FIRST-FREEZE")
    assert "FIRST-EVIDENCE" not in stall


def test_a_crash_long_after_a_freeze_does_not_blame_it(home, crash):
    began = time.time() - 5000
    _write(home, f"hang_1-snapshot_{PID}.log", _snapshot(began, ended=False))
    crash.event["value"] = (None, "Windows has not recorded the faulting module")
    report = crash(crashed_at=time.time() - 10)
    assert "native fault captured: Windows fatal exception: access violation" in report
    assert "freeze" not in report.splitlines()[0] and "had been frozen" not in report
    assert "(not collected: Windows has not recorded the faulting module)" in report


def test_a_server_that_was_ended_while_frozen_says_so(home, crash):
    _write(home, f"hang_1-snapshot_{PID}.log", _snapshot(time.time() - 25, ended=True))
    report = crash(trace="")
    assert report.splitlines()[0].endswith(
        "localm server frozen for 21 s, then ended: Thread localm-comgr-temp held the GIL, "
        "in sweep")
    assert "Faulting module" not in report


def test_an_earlier_freeze_without_an_id_stays_its_own(home, crash):
    """An event loop stall leaves only a watchdog block, two hours before."""
    now = time.time()
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now - 7200))
    _write(home, f"hang_0_{PID}.log",
           f"\n===== LOCALM HANG WATCHDOG: event loop stalled 300.0s (pid {PID}, {stamp}) =====\n"
           "the event loop thread was in OLD-STALL\n" + _LOOP)
    _write(home, f"hang_1-snapshot_{PID}.log", _snapshot(now - 25, ended=True))
    report = crash(trace="")
    assert "frozen for 21 s, then ended" in report.splitlines()[0]
    stall = report.split("## Server stall")[1]
    assert "OLD-STALL" in stall.split("Earlier freezes of this run (1):")[1]


def test_an_end_without_a_time_takes_no_earlier_freeze_in(home):
    """The line that says the process ended, without a time stamp."""
    now = time.time()
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now - 7200))
    old = (f"\n===== LOCALM HANG WATCHDOG: event loop stalled 300.0s (pid {PID}, {stamp}) =====\n"
           + _LOOP)
    text, cut = re.subn(r"(after this snapshot \(pid \d+), [^,]+,", r"\1,",
                        _snapshot(now - 25, ended=True))
    assert cut == 1
    found = freezes.parse_freezes([old + text])
    assert [round(f.seconds) for f in found] == [300, 21]
    assert found[-1].began == pytest.approx(now - 25, abs=1.5)


def test_a_fault_while_stopping_names_the_module_too(home, crash):
    run = crash_guard._crash_dir(home)
    crash_guard._crash_stopping_path(run, "abc").write_text(
        json.dumps({"pid": PID, "context": {}, "diagnostics": True}), encoding="utf-8")
    crash_guard._crash_trace_path(run, "abc").write_text(
        "Windows fatal exception: access violation\n", encoding="utf-8")
    crash.event["value"] = (_event(time.time()), "")
    report = bugreport.check_and_report_prior_crash(home=home).read_text(encoding="utf-8")
    assert "crashed while stopping" in report.splitlines()[0]
    assert "python312.dll+0x287c00" in report.splitlines()[0]
    assert "## Faulting module (recorded by Windows)" in report


def test_a_kill_long_after_a_freeze_is_not_called_frozen(home, crash):
    began = time.time() - 5000
    _write(home, f"hang_1-snapshot_{PID}.log", _snapshot(began, ended=False))
    _write(home, f"localm_2026-12-17_070000_{PID}.log", "2026-12-17 09:00:00,000 INFO x\n")
    report = crash(trace="")
    assert "frozen" not in report.splitlines()[0]
    assert "## Server stall" in report


# -- what Windows recorded ---------------------------------------------------- #

def _xml(named: bool, pid: int = PID) -> str:
    values = ["LocaLM.exe", "3.12.1", "6af3b4de", r"C:\Users\someone\py\python312.dll",
              "3.12.16150.1013", "6af3b4cd", "c0000005", "0000000000287c00", hex(pid),
              "0x1dd8dec96efa7b9", r"C:\Users\someone\LocaLM.exe"]
    data = "".join(f"<Data{f' Name=\"N{i}\"' if named else ''}>{v}</Data>"
                   for i, v in enumerate(values))
    return ('<Event xmlns="http://schemas.microsoft.com/win/2004/08/events/event"><System>'
            '<Provider Name="Application Error"/><EventID>1000</EventID>'
            '<TimeCreated SystemTime="2026-12-17T07:04:05.1234567Z"/></System>'
            f"<EventData>{data}</EventData></Event>")


@pytest.mark.parametrize("named", [True, False])
def test_an_event_gives_the_module_name_without_its_folder(named):
    event = winevent.parse_event(_xml(named))
    assert event == {"pid": PID, "at": 1797491045.0, "module": "python312.dll",
                     "version": "3.12.16150.1013", "code": "0xc0000005", "offset": "0x287c00"}
    assert winevent.parse_event("<Event/>") is None
    assert winevent.parse_event("not xml") is None


def test_only_the_event_of_this_process_after_its_start_counts(monkeypatch):
    monkeypatch.setattr(winevent.sys, "platform", "win32")
    monkeypatch.setattr(winevent, "_events", lambda age: [_xml(True, 5), _xml(True)])
    at = 1797491045.0
    assert winevent.faulting_module(PID, at - 100, wait_s=0)[0]["pid"] == PID
    for pid, since in ((PID, at + 100), (6, at - 100)):
        event, why = winevent.faulting_module(pid, since, wait_s=0)
        assert event is None and "has not recorded" in why


@pytest.mark.skipif(sys.platform != "win32", reason="reads the Windows event log")
def test_the_windows_log_can_be_queried_here():
    event, why = winevent.faulting_module(4, time.time(), wait_s=0)
    assert event is None and why == "Windows has not recorded the faulting module"


# -- titles -------------------------------------------------------------------- #

@pytest.mark.parametrize("shift", range(1, 9))
def test_a_title_is_cut_between_two_words(shift):
    """The limit falls on every place of a word, one after the other."""
    text = ("Server blocked 12 s: os.utime(path) in localm/comgr_temp.py:318 (thread "
            + "x" * shift + " localm-comgr-temp) waited in native code and held Python for a while")
    title = assembly.report_title("", text, "")
    assert 100 < len(title) <= 120 and title.endswith("...")
    assert text.startswith(title[:-3]) and text[len(title) - 3] == " "
    assert assembly.report_title_from_markdown(f"# localm bug report: {text}") == title


def test_a_short_title_stays_and_one_long_word_is_cut():
    assert assembly.short_title("short one") == "short one"
    assert len(assembly.short_title("x" * 300)) == 120


# --------------------------------------------------------------------------- #
#  Which freezes belong to the run                                            #
# --------------------------------------------------------------------------- #

DAY = 24 * 3600
_FAULT = ("Windows fatal exception: access violation\n\n"
          "Thread 0x00001234 (most recent call first):\n"
          '  File "engine.py", line 10 in unload\n')


def _freeze_text(place: str) -> str:
    return (f"\n===== LOCALM HANG WATCHDOG: event loop stalled 21.0s (pid {PID}, "
            f"2026-12-17 08:04:05) =====\nthe event loop thread was in {place}\n" + _LOOP)


def _crashed_run(home, monkeypatch, began: float, suffix: str) -> list:
    """A run of PID that started at *began* and left a fault trace; returns the list
    that receives the context of the report about it."""
    run = home / "run"
    run.mkdir(parents=True, exist_ok=True)
    record = run / f"server-crash.inst-a.{suffix}"
    record.write_text(json.dumps({"pid": PID, "context": {}, "diagnostics": True}),
                      encoding="utf-8")
    os.utime(record, (began, began))
    (run / "server-crash-trace.inst-a.txt").write_text(_FAULT, encoding="utf-8")
    told: list = []
    monkeypatch.setattr(bugreport, "_diagnostics_allowed", lambda: True)
    monkeypatch.setattr("localm.instances.pid_alive", lambda pid: False)
    monkeypatch.setattr(bugreport, "report_failure",
                        lambda **k: told.append(k["context"]) or home / "r.md")
    return told


@pytest.mark.parametrize("suffix", ["marker", "stopping"])
def test_a_freeze_is_in_the_report_however_late_it_is_made(home, monkeypatch, suffix):
    """Also of a run that crashed while it stopped; the freeze of an earlier process
    with the same pid is counted and not shown."""
    now = time.time()
    told = _crashed_run(home, monkeypatch, now - 4 * DAY, suffix)
    _write(home, f"hang_1_{PID}.log", _freeze_text("EARLIER-PROCESS"), now - 5 * DAY)
    _write(home, f"hang_2_{PID}.log", _freeze_text("THIS-RUN"), now - 3 * DAY)
    bugreport.check_and_report_prior_crash(home=home)
    assert len(told) == 1
    assert "THIS-RUN" in told[0].get("hang_traces", "")
    assert "EARLIER-PROCESS" not in told[0]["hang_traces"]
    assert told[0]["hang_left_out"] == (
        "1 freeze record with the same process id left out: written before this run started")


def test_a_freeze_before_a_restart_in_place_stays_in_the_server_s_report(home, monkeypatch):
    """The process goes on, only its instance entry starts anew."""
    now = time.time()
    monkeypatch.setattr("localm.procs.started_at", lambda pid: now - 3 * DAY)
    run = home / "run"
    run.mkdir()
    (run / "a.json").write_text(json.dumps({
        "instance_id": "a", "pid": os.getpid(), "port": 1, "host": "127.0.0.1",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now))}), encoding="utf-8")
    _write(home, f"hang_1_{os.getpid()}.log", _freeze_text("BEFORE-RESTART"), now - 2 * DAY)
    assert "BEFORE-RESTART" in bugreport.live_server_hang_trace()
    text = bugreport.save_user_report("it froze", include_log=False).read_text(encoding="utf-8")
    assert "BEFORE-RESTART" in text and "left out" not in text


def test_a_report_names_the_freezes_it_leaves_out(home, monkeypatch):
    now = time.time()
    monkeypatch.setattr("localm.procs.started_at", lambda pid: now - 600)
    monkeypatch.setattr(bugreport, "_armed_instance_id", "inst-a")
    two = _freeze_text("OTHER-RUN") + _freeze_text("OTHER-RUN").replace("08:04:05", "09:30:00")
    for n, content in enumerate((two, "", "")):
        _write(home, f"hang_{n}_{os.getpid()}.log", content, now - DAY)
    text = bugreport.save_user_report("a wrong answer", include_log=False).read_text(
        encoding="utf-8")
    assert "OTHER-RUN" not in text
    assert ("## Freeze records left out\n(2 freeze records with the same process id left "
            "out: written before this run started)") in text
    assert "Server stall" not in text
    monkeypatch.setattr(bugreport, "_armed_instance_id", None)      # the command line
    assert "left out" not in bugreport.save_user_report(
        "a wrong answer", include_log=False).read_text(encoding="utf-8")


def test_a_run_whose_start_is_not_known_shows_no_freeze(home, monkeypatch):
    monkeypatch.setattr("localm.procs.started_at", lambda pid: None)
    _write(home, f"hang_1_{PID}.log", _freeze_text("UNKNOWN-RUN"))
    assert bugreport._recent_hang_traces(pid=PID) == ""
    assert bugreport.hang_files_left_out(pid=PID) == (
        "1 freeze record with the same process id left out: the start of this run could "
        "not be read")


def test_the_start_of_a_running_process_is_read():
    from localm.procs import started_at
    before = time.time()
    child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        assert before - 1.5 <= started_at(child.pid) <= time.time() + 1.5
        own = started_at(os.getpid())
        assert own is not None and own <= before + 1.5
    finally:
        child.communicate(b"\n", timeout=30)
    assert started_at(child.pid) is None


def test_a_process_the_system_says_nothing_about_has_no_start(monkeypatch):
    from localm import procs
    monkeypatch.setattr(procs, "_process", lambda pid: procs._UNKNOWN)
    assert procs.started_at(PID) is None
