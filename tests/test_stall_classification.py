# SPDX-License-Identifier: AGPL-3.0-or-later
"""A stall is told apart by what the event loop was doing and whether the
process ran: a thread that held the GIL, the event loop running Python code, a
native call that blocked while holding the GIL, a whole process that was not
scheduled, or nothing in Python running at all. Each case is built from the
dump of a real stall, and the report text carries the readings taken at that
moment."""

from __future__ import annotations

import ctypes
import sys
import time
from types import SimpleNamespace

import pytest

from localm import thread_places
from localm.inference import _stall_evidence as ev
from localm.inference import _stall_watch as sw

LOOP = 0x57D4
WORKER = 0x31BC
OTHER = 0x49F8

IDLE_LOOP = [
    ("C:/py/Lib/asyncio/windows_events.py", 774, "_poll"),
    ("C:/py/Lib/asyncio/windows_events.py", 445, "select"),
    ("C:/py/Lib/asyncio/base_events.py", 1961, "_run_once"),
    ("D:/app/localm/portmux.py", 530, "_serve"),
]
BUSY_LOOP = [
    ("D:/app/localm/inference/http_server.py", 4000, "_slow_handler"),
    ("C:/py/Lib/asyncio/events.py", 84, "_run"),
    ("D:/app/localm/portmux.py", 530, "_serve"),
]
IDLE_WORKER = [("C:/py/Lib/concurrent/futures/thread.py", 90, "_worker")]
NATIVE_CALL = [("D:/app/localm/native_call.py", 12, "call_into_driver")]
RAN = {"stopped": False, "late_s": 0.0, "text": "a native timer fired on time"}
STOPPED = {"stopped": True, "late_s": 9.8,
           "text": "a native timer due after 5.0 s fired after 14.8 s: this process was "
                   "not scheduled for about 9.8 s"}


def _watch() -> sw.StallWatch:
    return sw.StallWatch(threshold=10.0, heartbeat_gap=lambda: None, loop_thread=LOOP)


def _classify(threads: dict, *, holder=None, basis=None, busy=False, used=None, held="",
              free=False, ended=False, others=(), seconds=14.7, schedule=None, loop=LOOP,
              proc_cpu=None, switching=False) -> dict:
    w = sw.StallWatch(threshold=10.0, heartbeat_gap=lambda: None, loop_thread=loop)
    entries = sw.thread_entries(threads, loop, {t: (f"t{t:x}", False) for t in threads})
    facts = {"holder": holder, "basis": basis, "busy": busy, "used": used, "held": held,
             "free": free, "ended": ended, "others": list(others), "proc_cpu": proc_cpu,
             "switching": switching}
    return w._classify(threads, entries, facts, seconds=seconds, schedule=schedule)


def test_a_holder_that_was_read_and_used_no_cpu_is_a_native_call_that_held_python():
    rec = _classify({LOOP: IDLE_LOOP, WORKER: NATIVE_CALL}, holder=WORKER, basis="read",
                    used=0.0, held=" from 2 s to 14 s of it", schedule=RAN)
    assert (rec["kind"], rec["cause"]) == ("gil", "blocked-native")
    assert ("thread t31bc held Python without using the CPU from 2 s to 14 s of it"
            in rec["where"])
    assert "the event loop thread was idle in" in rec["where"] and "_poll" in rec["where"]
    assert rec["frames"] == NATIVE_CALL
    assert rec["brief"] == "localm/native_call.py:12 in call_into_driver (thread t31bc)"


def test_cpu_that_was_measured_is_never_called_none():
    rec = _classify({LOOP: IDLE_LOOP, WORKER: NATIVE_CALL}, holder=WORKER, basis="read",
                    used=4.0, seconds=10.0, schedule=RAN)
    assert rec["cause"] == "blocked-native"
    assert "held Python and used 4.0 s of CPU" in rec["where"]
    assert "CPU" not in sw._CAUSE_TEXT["blocked-native"]
    assert "without using the CPU" not in rec["where"]


def test_an_event_loop_blocked_in_a_wait_is_not_called_idle(tmp_path):
    file = tmp_path / "handler.py"
    file.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    loop = [(str(file), 2, "handler")]
    sw._load_source({LOOP: loop})
    rec = _classify({LOOP: loop, WORKER: IDLE_WORKER}, schedule=RAN)
    assert rec["cause"] == "unproven-thread" and "idle" not in rec["where"]
    assert "handler.py:2 in handler on the event loop thread" in rec["where"]


def test_a_holder_whose_cpu_is_not_known_is_not_said_to_have_used_none():
    rec = _classify({LOOP: IDLE_LOOP, WORKER: NATIVE_CALL}, holder=WORKER, basis="read",
                    schedule=RAN)
    assert "held Python" in rec["where"] and "CPU" not in rec["where"]


def test_a_holder_that_used_the_cpu_is_busy_python():
    rec = _classify({LOOP: IDLE_LOOP, WORKER: NATIVE_CALL}, holder=WORKER, basis="read",
                    busy=True, used=12.0, schedule=RAN)
    assert (rec["kind"], rec["cause"]) == ("gil", "thread-cpu")
    assert "used 12.0 s of CPU and held Python" in rec["where"]


def test_a_holder_in_an_idle_place_is_named_all_the_same():
    """The GIL's own record counts, not what the place looks like."""
    rec = _classify({LOOP: IDLE_LOOP, WORKER: IDLE_WORKER}, holder=WORKER, basis="read",
                    used=0.0, schedule=RAN)
    assert (rec["kind"], rec["cause"]) == ("gil", "blocked-native")
    assert "thread t31bc held Python" in rec["where"]


def test_the_event_loop_thread_as_the_holder():
    rec = _classify({LOOP: BUSY_LOOP, WORKER: IDLE_WORKER}, holder=LOOP, basis="read",
                    busy=True, used=14.0, schedule=RAN)
    assert (rec["kind"], rec["cause"]) == ("gil", "thread-cpu")
    assert "_slow_handler" in rec["where"] and "the event loop thread used" in rec["where"]
    assert rec["where"].count("event loop thread") == 1
    assert rec["frames"] == BUSY_LOOP


def test_every_other_thread_that_is_not_idle_is_named():
    threads = {LOOP: IDLE_LOOP, WORKER: NATIVE_CALL, OTHER: BUSY_LOOP, 0x77: IDLE_WORKER}
    rec = _classify(threads, holder=WORKER, basis="read", used=0.0, others=[OTHER],
                    schedule=RAN)
    assert "also not idle: t49f8" in rec["where"] and "t77" not in rec["where"]
    rec = _classify(threads, holder=WORKER, basis="guess", others=[OTHER], schedule=RAN)
    assert (rec["kind"], rec["cause"]) == ("gil", "unproven-thread")
    assert rec["where"].startswith("most likely thread t31bc in localm/native_call.py:12")
    assert "or t49f8 in localm/inference/http_server.py:4000 in _slow_handler" in rec["where"]
    assert "other thread" not in rec["where"]


def test_a_thread_picked_by_its_cpu_time_is_a_guess_too():
    """Its stack is from after the stall, and CPU time is no proof that it held Python."""
    rec = _classify({LOOP: IDLE_LOOP, WORKER: IDLE_WORKER}, holder=WORKER, basis="cpu",
                    used=12.0, busy=True, schedule=RAN)
    assert (rec["kind"], rec["cause"]) == ("gil", "unproven-thread")
    assert rec["where"].startswith("most likely thread t31bc, which used 12.0 s of CPU; afterwards")
    assert "held Python" not in rec["where"]
    _says_nothing_unmeasured(rec)
    rec = _classify({LOOP: IDLE_LOOP}, holder=LOOP, basis="cpu", used=12.0, busy=True,
                    schedule=RAN)
    assert rec["where"].count("the event loop thread") == 1


def test_a_stall_without_readings_of_its_own_shows_none(monkeypatch):
    """Two stalls in one round: what was read before and after covers both."""
    monkeypatch.setattr(sw, "live_frames", lambda: {LOOP: IDLE_LOOP, WORKER: IDLE_WORKER})
    seen = []
    real = ev.collect
    monkeypatch.setattr(ev, "collect", lambda **k: seen.append(k) or real(**k))
    w = _watch()
    w._samples.append(ev.system_sample())
    w._gil_stall(12.0, time.monotonic() - 12.0, None)
    assert seen[0]["before"] is None and seen[0]["verdict"] is None
    w._gil_stall(12.0, time.monotonic() - 12.0, {})
    assert seen[1]["before"] is not None


@pytest.mark.skipif(sys.platform != "win32", reason="the native timer is a Windows one")
def test_a_clock_that_was_set_proves_nothing_about_the_process(monkeypatch):
    probe = ev.ScheduleProbe()
    try:
        probe.arm(0.1)
        time.sleep(0.4)
        assert ev.schedule_verdict(probe.read())["stopped"] is False
        real = time.time
        monkeypatch.setattr(ev.time, "time", lambda: real() + 30)
        assert probe.read() is None
    finally:
        monkeypatch.undo()
        probe.close()


def test_the_length_of_a_loop_stall_does_not_follow_the_clock(monkeypatch):
    gaps = [5.0, 5.0, 0.0]
    steady, set_back = [1000.0], [0.0]
    monkeypatch.setattr(sw, "time", SimpleNamespace(time=lambda: time.time() - set_back[0],
                                                    monotonic=lambda: steady[0]))
    w = sw.StallWatch(threshold=0.4, heartbeat_gap=lambda: gaps.pop(0), loop_thread=None)
    monkeypatch.setattr(w, "_collect_loop", lambda at, seconds: {})
    w._check_loop()
    w._check_loop()
    set_back[0] = 60.0
    steady[0] += 2.0
    w._check_loop()
    assert w.records()[0]["seconds"] == 7.0


def test_a_loop_running_python_is_the_cause_when_nothing_names_a_holder():
    rec = _classify({LOOP: BUSY_LOOP, WORKER: IDLE_WORKER}, holder=LOOP, basis="guess",
                    schedule=RAN)
    assert (rec["kind"], rec["cause"]) == ("gil", "unproven-thread")
    assert rec["where"].startswith("most likely ") and "_slow_handler" in rec["where"]
    assert rec["frames"] == BUSY_LOOP
    rec = _classify({LOOP: BUSY_LOOP, WORKER: NATIVE_CALL}, holder=WORKER, basis="guess",
                    schedule=RAN)
    assert "_slow_handler" in rec["where"].split(";")[0]
    assert "also not idle: t31bc" in rec["where"] and rec["frames"] == BUSY_LOOP


def test_a_likely_holder_that_ended_is_named_when_the_process_used_cpu():
    rec = _classify({LOOP: IDLE_LOOP, WORKER: NATIVE_CALL}, holder=WORKER, basis="guess",
                    ended=True, schedule=RAN, proc_cpu=13.9)
    assert (rec["kind"], rec["cause"]) == ("gil", "unproven-thread")
    assert "ended after running in localm/native_call.py:12 in call_into_driver" in rec["where"]
    assert "the process used 13.9 s of CPU" in rec["where"]
    assert rec["frames"] == NATIVE_CALL


def test_a_process_that_was_not_scheduled_is_a_system_stall_whatever_python_was_in():
    for loop_frames in (IDLE_LOOP, BUSY_LOOP):
        for basis in ("read", "guess"):
            rec = _classify({LOOP: loop_frames, WORKER: NATIVE_CALL}, holder=WORKER,
                            basis=basis, used=0.0, schedule=STOPPED)
            assert (rec["kind"], rec["cause"]) == ("system", "not-scheduled")
            assert "was not scheduled for about 9.8 s" in rec["where"]


def test_no_thread_is_blamed_when_python_kept_switching():
    rec = _classify({LOOP: IDLE_LOOP, WORKER: NATIVE_CALL, OTHER: BUSY_LOOP}, switching=True,
                    others=[WORKER, OTHER], schedule=RAN)
    assert (rec["kind"], rec["cause"]) == ("gil", "switching")
    assert rec["where"].startswith("Python kept switching between threads")
    assert "t31bc in localm/native_call.py:12" in rec["where"] and "t49f8 in" in rec["where"]
    assert "held" not in rec["where"]


@pytest.mark.parametrize("held, words", [
    ((2.0, 14.0), " from 2 s to 14 s of it"),
    ((6.0, 7.0), " when it was read; Python kept switching threads"),
])
def test_how_long_python_was_held_or_that_it_kept_switching(held, words):
    end = {"held_from": held[0], "held_to": held[1], "gap_s": 14.7}
    assert sw._held_text(end) == words
    assert sw._held_text(None) == sw._held_text({"held_to": None}) == ""


def test_a_free_gil_is_a_system_stall():
    rec = _classify({LOOP: IDLE_LOOP, WORKER: NATIVE_CALL}, free=True, others=[WORKER],
                    schedule=RAN)
    assert (rec["kind"], rec["cause"]) == ("system", "python-idle")
    assert rec["where"].startswith("no thread held Python")
    assert "also not idle: t31bc" in rec["where"]


def _says_nothing_unmeasured(rec) -> None:
    text = f"{rec['where']} {rec['brief']} {sw._CAUSE_TEXT[rec['cause']]} {sw._LOG_TEXT[rec['cause']]}"
    for claim in ("no Python code was running", "nothing in Python", "no thread used the CPU",
                  "the PC", "busy"):
        assert claim not in text, text


def test_an_idle_loop_with_nothing_running_is_not_called_busy_or_idle_python():
    """The threads were read after the stall, so what held it up can be gone."""
    rec = _classify({LOOP: IDLE_LOOP, WORKER: IDLE_WORKER}, schedule=RAN)
    assert (rec["kind"], rec["cause"]) == ("gil", "unseen")
    assert rec["where"].startswith("Python did not run although the process did")
    assert "the event loop thread was idle in" in rec["where"] and "_poll" in rec["where"]
    _says_nothing_unmeasured(rec)
    rec = _classify({LOOP: IDLE_LOOP, WORKER: IDLE_WORKER})
    assert (rec["kind"], rec["cause"]) == ("gil", "unseen")
    assert rec["where"].startswith("Python did not run; whether the process itself did could not")
    _says_nothing_unmeasured(rec)


def test_an_idle_loop_without_a_schedule_reading_does_not_blame_the_loop_wait():
    """The shape of the reported stall: the event loop in its own idle wait and
    one thread outside a stdlib wait that used no CPU, with no helper."""
    threads = {LOOP: IDLE_LOOP, OTHER: [("C:/py/webview/platforms/winforms.py", 808, "create")],
               WORKER: IDLE_WORKER}
    rec = _classify(threads, holder=OTHER, basis="guess")
    assert (rec["kind"], rec["cause"]) == ("gil", "unproven-thread")
    assert rec["where"].startswith("most likely thread t49f8 in") and "winforms.py:808" in rec["where"]
    assert "the event loop thread was idle in" in rec["where"]
    assert "whether the process itself ran could not be measured" in rec["where"]
    assert "winforms.py" in rec["brief"] and "_poll" not in rec["brief"]
    _says_nothing_unmeasured(rec)


def test_a_stall_without_the_event_loop_thread_names_the_candidate():
    rec = _classify({WORKER: NATIVE_CALL}, holder=WORKER, basis="guess", loop=None)
    assert (rec["kind"], rec["cause"]) == ("gil", "unproven-thread")
    assert "call_into_driver" in rec["where"]
    rec = _classify({WORKER: IDLE_WORKER}, loop=None)
    assert (rec["kind"], rec["cause"]) == ("gil", "unseen")
    assert "no thread stood out" in rec["where"]


def _found(shots, gaps, silent=True, threshold=10.0):
    """(start, end, name of the snapshot) of the stalls; the last sign of life came at 100."""
    messages = [{"t": "snapshot", "mono": mono, "after_s": after, "id": name}
                for mono, after, name in shots]
    return [(*gap, shot and shot["id"]) for gap, shot, _end in
            sw._stalls(messages, gaps, silent, threshold)]


@pytest.mark.parametrize("shots, gaps, stalls", [
    # one freeze, read by the helper, and the same without one
    ([(100, 10, "a")], [(100.4, 120.0)], [(100.4, 120.0, "a")]),
    ([], [(100.4, 120.0)], [(100.4, 120.0, None)]),
    # two with one wake-up between them; the reading was in the first one
    ([(100, 10, "a")], [(100.4, 112.0), (112.0, 126.0)],
     [(100.4, 112.0, "a"), (112.0, 126.0, None)]),
    ([(100, 10, "a")], [(100.4, 112.0), (112.0, 123.5)],
     [(100.4, 112.0, "a"), (112.0, 123.5, None)]),
    ([(100, 10, "a"), (112, 10, "b")], [(100.4, 112.0), (112.0, 126.0)],
     [(100.4, 112.0, "a"), (112.0, 126.0, "b")]),
    # a freeze on a slow PC keeps its own length
    ([(100, 10, "a")], [(100.0, 100.8), (102.0, 113.0), (113.0, 113.8), (114.0, 125.0 - 3)],
     [(102.0, 113.0, "a")]),
    # a slow PC is none, read or not
    ([(100, 10, "a")], [(100 + n * 0.8, 100.8 + n * 0.8) for n in range(15)], []),
    ([], [(100 + n * 0.8, 100.8 + n * 0.8) for n in range(15)], []),
    # no sign of life for the threshold, Python stood still for most of it
    ([], [(100.0, 107.0), (107.0, 113.0)], [(100.0, 107.0, None)]),
    # a snapshot between two gaps belongs to neither
    ([(100, 10, "a")], [(100.0, 109.0), (111.0, 114.0)], [(100.0, 109.0, None)]),
    # a snapshot of a freeze that was recorded before
    ([(60, 10, "old"), (100, 10, "a")], [(100.4, 120.0)], [(100.4, 120.0, "a")]),
])
def test_what_is_a_stall_and_which_snapshot_belongs_to_it(shots, gaps, stalls):
    assert _found(shots, gaps) == stalls


def test_each_snapshot_gets_the_end_of_its_own_freeze():
    messages = [{"t": "snapshot", "mono": 100, "after_s": 10, "id": "a"},
                {"t": "end", "id": "a", "gap_s": 12}, {"t": "end", "id": None, "gap_s": 1},
                {"t": "snapshot", "mono": 112, "after_s": 10, "id": "b"}]
    gaps = [(100.4, 112.0), (112.0, 126.0)]
    assert [(s and s["id"], e and e["gap_s"]) for _g, s, e in
            sw._stalls(messages, gaps, True, 10.0)] == [("a", 12), ("b", None)]


def test_short_gaps_are_no_stall_while_signs_of_life_come():
    assert _found([], [(100.0, 107.0)], silent=False) == []
    assert _found([], [(100.0, 111.0)], silent=False) == [(100.0, 111.0, None)]


def test_a_thread_that_reads_a_programs_output_waits():
    """The threads ``subprocess.run`` starts on Windows, as they really stand."""
    assert thread_places.waits(("C:/py/Lib/subprocess.py", 1599, "_readerthread"))


@pytest.mark.parametrize("line, idle, holds", [
    ("job = q.get()", True, False),
    ("item = self._queue.get()", True, False),
    ("time.sleep(_POLL_SECONDS)", True, False),
    ("data = sock.recv(64)", True, False),
    ("self.root.mainloop()", True, False),
    ("while user32.GetMessageW(byref(msg), None, 0, 0) > 0:", True, False),
    ("value = settings.get('port')", False, False),
    ("os.utime(path)", False, True),
    ("text = json.dumps(rows)", False, True),
])
def test_a_wait_is_known_by_the_call_on_its_line(tmp_path, line, idle, holds):
    file = tmp_path / "some_module.py"
    file.write_text(f"def f():\n    {line}\n", encoding="utf-8")
    frame = (str(file), 2, "f")
    assert thread_places.waits(frame) is idle
    assert thread_places.keeps_gil(frame) is holds


def test_localms_own_source_line_is_the_short_cause(monkeypatch):
    from localm import comgr_temp
    source = open(comgr_temp.__file__, encoding="utf-8").read().splitlines()
    number = next(i for i, row in enumerate(source, 1) if "def sweep(" in row)
    frames = [(comgr_temp.__file__, number, "sweep")]
    sw._load_source({1: frames})
    text = sw.brief_place(frames)
    code = source[number - 1].strip()
    assert text == f"{code[:80]}{'...' if len(code) > 80 else ''} in localm/comgr_temp.py:{number}"


@pytest.mark.parametrize("fired, age, stopped", [
    (5.02, 15.0, False),
    (14.8, 15.0, True),
    (None, 15.0, True),
    (5.9, 11.0, False),
])
def test_the_schedule_verdict_reads_how_late_the_native_timer_fired(fired, age, stopped):
    verdict = ev.schedule_verdict({"due_s": 5.0, "fired_after_s": fired, "age_s": age})
    assert verdict["stopped"] is stopped
    assert ("not scheduled" in verdict["text"] or "not running" in verdict["text"]) is stopped


def test_a_timer_younger_than_its_due_time_proves_nothing():
    assert ev.schedule_verdict({"due_s": 5.0, "fired_after_s": None, "age_s": 3.0}) is None
    assert ev.schedule_verdict(None) is None


@pytest.mark.skipif(sys.platform != "win32", reason="the native timer is a Windows one")
def test_the_native_timer_fires_on_time_while_a_thread_holds_the_gil():
    probe = ev.ScheduleProbe()
    try:
        assert probe.available
        probe.arm(0.3)
        ctypes.PyDLL("kernel32").Sleep(1000)
        verdict = ev.schedule_verdict(probe.read())
    finally:
        probe.close()
    assert verdict is not None and verdict["stopped"] is False


def _record(**kw) -> dict:
    rec = {"id": "r1", "at": time.time() - 15, "seconds": 14.7, "kind": "system",
           "cause": "python-idle", "where": "no Python code was running", "frames": [],
           "threads": sw._short_entries(sw.thread_entries(
               {LOOP: IDLE_LOOP, **{0x100 + i: IDLE_WORKER for i in range(8)}}, LOOP)),
           "ongoing": False}
    rec.update(kw)
    return rec


def test_idle_threads_with_the_same_stack_are_one_block_in_the_report():
    text = sw.render_record(_record())
    assert text.count("thread.py:90 in _worker") == 1
    assert "8 threads with the same stack" in text
    assert "[event loop thread]" in text and "windows_events.py:774 in _poll" in text


def test_the_report_carries_every_reading_taken_at_the_stall():
    before = {"at": 1.0, "ram_total": 32 * 1024 ** 3, "ram_free": 9 * 1024 ** 3,
              "paged_in_bytes": 0, "paged_out_bytes": 0, "proc_page_faults": 10,
              "cpu_total_s": 100.0, "cpu_busy_s": 20.0, "proc_cpu_s": 1.0}
    after = dict(before, at=15.0, ram_free=int(0.5 * 1024 ** 3),
                 paged_in_bytes=6 * 1024 ** 3, paged_out_bytes=1024 ** 3,
                 commit_used=60 * 1024 ** 3, commit_limit=63 * 1024 ** 3,
                 pagefile_total=8 * 1024 ** 3, pagefile_used=7 * 1024 ** 3,
                 proc_working_set=200 * 1024 ** 2, proc_commit=300 * 1024 ** 2,
                 proc_page_faults=40, cpu_total_s=200.0, cpu_busy_s=25.0, proc_cpu_s=1.1)
    evidence = {
        "system": {"before": before, "after": after},
        "gpu": {"adapters": [{"dedicated": 14 * 1024 ** 3, "shared": 2 * 1024 ** 3}],
                "process": {"dedicated": 0, "shared": 0}},
        "desktop": {"shell_ms": None, "waited_ms": 1000, "hung": True},
        "schedule": STOPPED,
        "server": {"loads": [{"model": "big-model", "running_s": 31.2,
                              "stage": "Loading the model"}],
                   "jobs": [{"kind": "pull", "phase": "download",
                             "pct": 40.0}],
                   "engines": {"other-model": "idle"},
                   "requests": [{"label": "POST /v1/chat/completions", "age_s": 12.5}]},
        "log": ["2026-12-04 12:56:05,950 INFO    localm: Register done"],
    }
    text = sw.render_record(_record(cause="not-scheduled", evidence=evidence,
                                    where=STOPPED["text"]))
    for needle in (
            "Cause: the whole process was not scheduled",
            "Model load in progress: big-model for 31.2 s, last stage: Loading the model",
            "Running job: pull / download 40%",
            "Requests in flight: 1", "POST /v1/chat/completions for 12.5 s",
            "was not scheduled for about 9.8 s",
            "RAM: 0.5 GB free of 32.0 GB", "9.0 GB free before it",
            "Commit charge: 60.0 GB of 63.0 GB limit",
            "Pagefile: 7.0 GB in use of 8.0 GB",
            "6144 MB was paged in from disk", "1024 MB was paged out to disk",
            "GPU adapter 0: 14.0 GB dedicated (VRAM) in use, 2.0 GB shared",
            "did not answer within 1000 ms (marked hung by Windows: yes)",
            "Log lines around the stall", "Register done"):
        assert needle in text, needle
    assert ev.memory_pressure(evidence["system"]) is not None


def test_a_reading_that_failed_says_why_instead_of_being_left_out():
    evidence = {"system": {"before": None, "after": {"error": "OSError: no counters"}},
                "gpu": {"note": "GPU memory is read only on Windows"},
                "desktop": {"error": "OSError: no shell"}, "schedule": {"note": "unknown"},
                "server": {"error": "RuntimeError: dict changed size"}, "log": []}
    text = sw.render_record(_record(evidence=evidence))
    for needle in ("OSError: no counters", "GPU memory is read only on Windows",
                   "OSError: no shell", "RuntimeError: dict changed size", "(unknown: unknown)"):
        assert needle in text, needle


def test_log_lines_are_cut_to_the_window_around_the_stall(monkeypatch):
    lines = [f"2026-12-04 12:{m:02d}:00,000 INFO    localm: line at minute {m}"
             for m in range(50, 59)]
    lines.insert(3, "continuation of a long line")
    import localm.debuglog as dl
    monkeypatch.setattr(dl, "recent_activity", lambda: lines)
    at = time.mktime(time.strptime("2026-12-04 12:55:00", "%Y-%m-%d %H:%M:%S"))
    kept = ev.log_window(at, at + 15)
    assert kept[0].endswith("minute 54") is False
    assert [k for k in kept if "minute" in k] == [
        "2026-12-04 12:55:00,000 INFO    localm: line at minute 55"]


@pytest.mark.skipif(sys.platform != "win32", reason="the readings are the Windows ones")
def test_the_windows_readings_name_memory_pagefile_paging_and_the_desktop():
    first = ev.system_sample()
    second = ev.system_sample()
    for key in ("ram_total", "ram_free", "commit_used", "commit_limit", "pagefile_total",
                "pagefile_used", "paged_in_bytes", "proc_page_faults", "cpu_busy_s",
                "proc_cpu_s"):
        assert key in second, (key, second)
    assert second["ram_free"] <= second["ram_total"]
    assert second["paged_in_bytes"] >= first["paged_in_bytes"]
    desktop = ev.desktop_probe()
    assert "shell_ms" in desktop or "note" in desktop or "error" in desktop


def test_the_server_activity_names_the_load_its_stage_and_the_requests(monkeypatch):
    from localm.inference import http_server as hs
    from localm.inference._hang_alarm import _TRACKER
    monkeypatch.setitem(hs._loads_in_flight, "demo-model", 1)
    monkeypatch.setitem(hs._load_started, "demo-model", time.monotonic() - 20)
    monkeypatch.setitem(hs._load_stage, "demo-model", "Loading the model")
    token = _TRACKER.start("POST /v1/chat/completions")
    try:
        act = hs.stall_server_activity(None)
    finally:
        _TRACKER.finish(token)
    load = next(row for row in act["loads"] if row["model"] == "demo-model")
    assert load["stage"] == "Loading the model" and 19 <= load["running_s"] <= 60
    assert any(r["label"] == "POST /v1/chat/completions" for r in act["requests"])


def test_the_notice_for_a_system_stall_does_not_say_python_was_busy():
    en = open("localm/plugins/gui/static/app/i18n-en.js", encoding="utf-8").read()
    line = next(row for row in en.splitlines() if '"activity.stall.system"' in row)
    assert "Python was busy" not in line and "{seconds}" in line and "{where}" in line
    js = open("localm/plugins/gui/static/app/models-sidebar.js", encoding="utf-8").read()
    assert '"activity.stall.system"' in js


def _without_a_helper(monkeypatch):
    from localm.inference import _stall_link as sl

    def no_helper(self, names):
        self.reason = "refused here"

    monkeypatch.setattr(sl.HelperLink, "start", no_helper)
    return sw.StallWatch(threshold=0.6, poll=0.05, heartbeat_gap=lambda: None, loop_thread=None)


def test_a_stall_without_a_snapshot_is_recorded_from_the_stacks_after_it(monkeypatch):
    """No helper: the record says that its stacks are from after the stall, and why."""
    w = _without_a_helper(monkeypatch).start()
    hold = (ctypes.PyDLL("kernel32").Sleep if sys.platform == "win32"
            else lambda ms: ctypes.PyDLL(None).usleep(ms * 1000))
    try:
        time.sleep(0.3)
        hold(1200)
        deadline = time.monotonic() + 5
        while not w.records() and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        w.stop()
    recs = w.records(with_threads=True)
    assert len(recs) == 1, recs
    assert (recs[0]["source"], recs[0]["source_note"]) == ("after", "refused here")
    assert recs[0]["threads"], "the live stacks were not kept"
    assert "read after the stall had ended" in sw.render_record(recs[0])
    assert "refused here" in sw.render_record(recs[0])


def test_a_keeper_that_wakes_up_late_while_python_runs_records_nothing(monkeypatch):
    w = _without_a_helper(monkeypatch)

    class _LateStop:
        def __init__(self, real):
            self.real, self.calls = real, 0

        def wait(self, timeout=None):
            self.calls += 1
            if self.calls == 2:
                time.sleep(1.2)
            return self.real.wait(timeout)

        def __getattr__(self, name):
            return getattr(self.real, name)

    late = w._stop = _LateStop(w._stop)
    w.start()
    try:
        time.sleep(2)
        assert late.calls > 3
        assert w.records() == []
    finally:
        w.stop()


def test_each_stall_class_has_its_own_notice_and_log_wording():
    import re
    en = open("localm/plugins/gui/static/app/i18n-en.js", encoding="utf-8").read()
    for key, must, must_not in (
            ("activity.stall.native", "code library", "was busy"),
            ("activity.stall.unproven", "most likely", "was busy"),
            ("activity.stall.system", "did not let LocaLM run", "own code"),
            ("activity.stall.idle", "none of LocaLM's own code ran", "the computer"),
            ("activity.stall.unseen", "could not be seen", "most likely")):
        line = next(row for row in en.splitlines() if f'"{key}"' in row)
        assert must in line and must_not not in line, line
        assert "{seconds}" in line and ("{where}" in line or key.endswith("unseen"))
    js = open("localm/plugins/gui/static/app/models-sidebar.js", encoding="utf-8").read()
    assert re.search(r'blocked-native.{0,40}activity\.stall\.native', js, re.S)
    assert re.search(r'unproven-thread.{0,40}activity\.stall\.unproven', js, re.S)
    assert re.search(r'python-idle.{0,40}activity\.stall\.idle', js, re.S)
    assert re.search(r'"unseen".{0,40}activity\.stall\.unseen', js, re.S)
    assert sw._LOG_TEXT["blocked-native"] != sw._LOG_TEXT["thread-cpu"]
    assert "busy" not in sw._LOG_TEXT["blocked-native"]
    assert "busy" not in sw._LOG_TEXT["unproven-thread"]


def test_a_blocked_native_stall_is_logged_as_a_native_call(caplog):
    import logging
    w = _watch()
    caplog.set_level(logging.WARNING, logger="localm")
    w._loop_thread = 0x1111
    w._probe.read = lambda: {"due_s": 1.5, "fired_after_s": 1.5, "age_s": 9.0}
    shot = {"t": "snapshot", "id": "1-2", "at": time.time() - 9, "mono": time.monotonic() - 9, "after_s": 3.0,
            "took_ms": 5.0, "late_s": 0.0, "stopped": None, "consistent": True,
            "locked": True, "holder": 0x2222, "moving": False, "threads": [
                {"ident": 0x2222, "native": 7, "error": None,
                 "frames": [["D:/app/localm/native_call.py", 12, "call_into_driver"]]},
                {"ident": 0x1111, "native": 8, "error": None,
                 "frames": [["asyncio/windows_events.py", 774, "_poll"]]}]}
    end = {"t": "end", "id": "1-2", "gap_s": 9.0, "late_s": 0.0, "held_from": 0.5,
           "held_to": 8.8, "held_by": 7, "held_cpu": 0.0}
    w._gil_stall(9.0, shot["mono"], {}, shot, end)
    rec = w.records()[0]
    assert rec["id"] == "1-2" and "held Python without using the CPU from 0 s to 9 s" in rec["where"]
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "blocked-native" in text and "native code held Python" in text
    assert "Python was busy" not in text


@pytest.mark.parametrize("clock_step", [0.0, 5.0])
def test_the_times_of_the_helper_are_moved_to_the_start_of_the_stall(clock_step):
    """The last sign of life came 1.5 s before Python stopped, and the PC's clock was
    set *clock_step* seconds forward during the stall."""
    w = _watch()
    w._probe.read = lambda: {"due_s": 1.5, "fired_after_s": 1.5, "age_s": 9.0}
    at, mono = time.time() - 9, time.monotonic() - 9
    shot = {"t": "snapshot", "id": "1-2", "at": at - clock_step, "mono": mono,
            "after_s": 3.0, "took_ms": 5.0,
            "late_s": 0.0, "stopped": None, "consistent": True, "locked": True,
            "holder": 0x2222, "moving": False, "threads": [
                {"ident": 0x2222, "native": 7, "error": None,
                 "frames": [["D:/app/localm/native_call.py", 12, "call_into_driver"]]}]}
    end = {"t": "end", "id": "1-2", "gap_s": 9.0, "late_s": 0.0, "held_from": 2.5,
           "held_to": 8.8, "held_by": 7, "held_cpu": 0.0}
    w._gil_stall(7.4, mono + 1.5, {}, shot, end)
    rec = w.records()[0]
    assert rec["seconds"] == 7.4 and rec["at"] == pytest.approx(at + 1.5, abs=0.1)
    assert "from 1 s to 7 s of it" in rec["where"]
    assert rec["source_note"].startswith("1.5 s into it")


def test_the_times_of_another_hold_are_not_given_to_this_one():
    """The longest hold of the silence came after the one the snapshot was read in."""
    w = _watch()
    w._probe.read = lambda: {"due_s": 1.5, "fired_after_s": 1.5, "age_s": 26.0}
    mono = time.monotonic() - 26
    shot = {"t": "snapshot", "id": "1-2", "at": time.time() - 26, "mono": mono, "after_s": 10.0,
            "took_ms": 5.0, "late_s": 0.0, "stopped": None, "consistent": True, "locked": True,
            "holder": 0x2222, "moving": False, "threads": [
                {"ident": 0x2222, "native": 7, "error": None,
                 "frames": [["D:/app/localm/native_call.py", 12, "call_into_driver"]]}]}
    end = {"t": "end", "id": "1-2", "gap_s": 26.0, "late_s": 0.0, "held_from": 13.2,
           "held_to": 26.0, "held_by": 7, "held_cpu": 12.2}
    w._gil_stall(11.6, mono + 0.4, None, shot, end)
    where = w.records()[0]["where"]
    assert "held Python" in where
    assert "12.2" not in where and "switching" not in where and "of it" not in where


def test_a_freeze_while_the_keeper_waits_for_the_ticker_is_not_cut(monkeypatch):
    """The clock runs on for the whole freeze, and the ticker wakes up after the keeper."""
    now = [100.0]
    monkeypatch.setattr(sw.time, "monotonic", lambda: now[0])

    class _Stop:
        waits = 0

        def wait(self, _timeout):
            self.waits += 1
            now[0] += 14.0 if self.waits == 1 else 0.06
            if self.waits == 2:
                ticker._gaps.append((100.0, now[0]))
                ticker._last = now[0]
            return False

    ticker = sw._Ticker(0.25, _Stop())
    ticker._last = 99.9
    ticker.settle()
    assert ticker.take() == [(100.0, 114.06)]


def test_the_threads_that_watch_the_server_are_never_a_guess(monkeypatch):
    """Without a helper the threads are read after the stall, which has woken them."""
    awake = [("D:/app/localm/inference/http_server.py", 4902, "_run")]
    monkeypatch.setattr(sw, "live_frames", lambda: {LOOP: IDLE_LOOP, WORKER: awake})
    monkeypatch.setattr(sw, "thread_names", lambda: {WORKER: (name, True)})
    for name, where in (("localm-hang-watchdog", "what held it up could not be seen"),
                        ("a-worker", "most likely thread a-worker")):
        w = _watch()
        w._probe.read = lambda: {"due_s": 1.5, "fired_after_s": 1.5, "age_s": 9.0}
        w._gil_stall(12.5, time.monotonic() - 12.5, {})
        assert where in w.records()[0]["where"], name


@pytest.mark.parametrize("shot, end, stopped, words", [
    ({"stopped": True}, {}, True, "had stopped this process"),
    ({"stopped": False, "late_s": 0.0}, {"late_s": 9.0}, True, "the PC stalled"),
    ({"stopped": False, "late_s": 0.0}, {"late_s": 0.0}, False, "ran on time"),
])
def test_the_helper_tells_whether_the_process_ran_where_no_native_timer_does(
        shot, end, stopped, words):
    w = _watch()
    w._probe.read = lambda: None
    verdict = w._schedule(12.0, shot, end)
    assert verdict["stopped"] is stopped and words in verdict["text"]


def test_a_gpu_reading_that_cannot_get_the_lock_says_so_and_never_blocks():
    from localm import gpu_usage

    gpu_usage._lock.acquire()
    try:
        t0 = time.monotonic()
        reading = ev.gpu_sample(wait_s=0.1)
        reader = ev.GpuReader()
        got = reader.read(wait_s=0.2)
        reader.close()
        took = time.monotonic() - t0
    finally:
        gpu_usage._lock.release()
    assert took < 2.0, took
    if sys.platform == "win32":
        assert "GPU reading busy" in reading["note"], reading
        assert "GPU reading busy" in got["note"], got
    else:
        assert "note" in reading and "note" in got


def test_a_collection_longer_than_the_threshold_does_not_record_a_second_stall():
    calls = []

    def slow_server():
        calls.append(1)
        if len(calls) == 1:
            time.sleep(0.9)
        return {"loads": [], "engines": {}, "requests": []}

    w = sw.StallWatch(threshold=0.4, poll=0.05, heartbeat_gap=lambda: 5.0,
                      loop_thread=None, server_activity=slow_server).start()
    try:
        deadline = time.monotonic() + 10
        while not calls and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(2.5)
    finally:
        w.stop()
    kinds = [r["kind"] for r in w.records()]
    assert kinds == ["loop"], kinds


def test_the_schedule_probe_lifecycle_is_safe_under_repeated_start_and_stop():
    """Start and stop a watch many times with threads busy, and arm against a
    close from another thread: no exception, no timer left, arm after close does
    nothing."""
    import threading

    stop_load = threading.Event()

    def load():
        while not stop_load.is_set():
            sum(i * i for i in range(2000))

    hogs = [threading.Thread(target=load, daemon=True) for _ in range(3)]
    for h in hogs:
        h.start()
    try:
        for _ in range(12):
            w = sw.StallWatch(threshold=0.3, poll=0.03, heartbeat_gap=lambda: None,
                              loop_thread=None).start()
            time.sleep(0.12)
            w.stop()
            assert w._probe._timer is None
            w._probe.arm(0.1)
            assert w._probe._timer is None
            w._probe.close()
        probe = ev.ScheduleProbe()
        errors = []

        def hammer_arm():
            try:
                for _ in range(300):
                    probe.arm(0.01)
            except Exception as e:
                errors.append(e)

        t = threading.Thread(target=hammer_arm)
        t.start()
        time.sleep(0.05)
        probe.close()
        probe.close()
        t.join(10)
        assert not t.is_alive() and not errors, errors
        assert probe._timer is None
        assert probe._buf in ev._PROBE_BUFFERS
    finally:
        stop_load.set()


def _fake_winapi(delete_result=1):
    import types
    calls = {"delete": 0, "create": 0}

    def delete(*args):
        calls["delete"] += 1
        return delete_result

    def create(*args):
        calls["create"] += 1
        return 1

    k32 = types.SimpleNamespace(DeleteTimerQueueTimer=delete, CreateTimerQueueTimer=create)
    fake = types.SimpleNamespace(k32=k32, wintypes=types.SimpleNamespace(HANDLE=lambda *a: object()))
    return fake, calls


def _armed_probe(monkeypatch, delete_result=1):
    fake, calls = _fake_winapi(delete_result)
    monkeypatch.setattr(ev, "_winapi", lambda: fake)
    probe = ev.ScheduleProbe()
    probe.available = True
    probe._addr = 1
    probe._timer = object()
    return probe, calls


def test_the_probe_buffer_is_pinned_beyond_every_container():
    import gc

    probe = ev.ScheduleProbe()
    buf = probe._buf
    ev._PROBE_BUFFERS.clear()
    if probe in ev._LIVE_PROBES:
        ev._LIVE_PROBES.remove(probe)
    del probe
    gc.collect()
    assert sys.getrefcount(buf) > 2, "nothing but this test holds the timer buffer"


def test_every_probe_still_open_is_closed_at_exit(monkeypatch):
    probe, calls = _armed_probe(monkeypatch)
    ev._LIVE_PROBES.append(probe)
    ev._close_live_probes()
    assert calls["delete"] == 1 and probe._timer is None and probe._closed
    assert probe not in ev._LIVE_PROBES


def test_the_exit_handler_is_registered_with_atexit():
    import subprocess

    code = ("import atexit; names = []\n"
            "atexit.register = lambda f, *a, **k: names.append(f.__name__)\n"
            "import localm.inference._stall_evidence\n"
            "print(names)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120).stdout
    assert "_close_live_probes" in out, out


def test_a_probe_busy_at_close_is_closed_for_arming_and_left_for_exit(monkeypatch):
    import threading

    probe, calls = _armed_probe(monkeypatch)
    ev._LIVE_PROBES.append(probe)
    probe._CLOSE_WAIT_S = 0.1
    held, release = threading.Event(), threading.Event()

    def hold():
        with probe._lock:
            held.set()
            release.wait(5)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    try:
        probe.close()
        assert probe._closed and calls["delete"] == 0 and probe in ev._LIVE_PROBES
    finally:
        release.set()
        t.join(5)
    probe.arm(1.0)
    assert calls["create"] == 0
    ev._close_live_probes()
    assert calls["delete"] == 1 and probe not in ev._LIVE_PROBES


def test_a_timer_that_cannot_be_deleted_closes_the_probe_and_creates_no_other(monkeypatch):
    probe, calls = _armed_probe(monkeypatch, delete_result=0)
    old = probe._timer
    probe.arm(1.0)
    assert probe._closed and calls["delete"] == 1 and calls["create"] == 0
    assert probe._timer is old
    probe.close()
    assert probe._timer is old and calls["create"] == 0
