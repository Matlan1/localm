# SPDX-License-Identifier: AGPL-3.0-or-later
"""The last activity of a server, kept in a file for the report after a crash."""

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from localm import bugreport, debuglog, instances
from localm.bugreport import activity, assembly, crash_recovery

ROOT = Path(__file__).resolve().parents[1]

_FATAL = "Windows fatal exception: access violation\n\nThread 0x1 (most recent call first):\n"


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_MODE", "log")
    debuglog.install_ring_buffer()
    yield tmp_path / "run"
    for path in (tmp_path / "run").glob("server-crash-activity.*"):
        activity.stop(path)


def _file(run_dir, instance_id="i1"):
    return run_dir / f"server-crash-activity.{instance_id}.log"


def _written(path, text, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists() and text in path.read_text(encoding="utf-8", errors="replace"):
            return True
        time.sleep(0.01)
    return False


def _gone(path, timeout=5.0):
    end = time.monotonic() + timeout
    while path.exists() and time.monotonic() < end:
        time.sleep(0.01)
    return not path.exists()


def test_the_file_holds_what_was_logged_before_and_since_without_content(tmp_path, run_dir):
    from localm._log_digest import CONTENT_LOGGER
    debuglog.logger.info("before the start")
    bugreport.arm_crash_guard(home=tmp_path, instance_id="i1")
    logging.getLogger(CONTENT_LOGGER).warning("a chat text")
    debuglog.record_native_line("a line of llama.cpp")
    debuglog.logger.info("the last line")
    path = _file(run_dir)
    assert _written(path, "the last line")
    text = path.read_text(encoding="utf-8")
    assert text.index("before the start") < text.index("a line of llama.cpp")
    assert "a chat text" not in text


def test_a_private_request_is_kept_only_with_keep_diagnostics(tmp_path, run_dir, monkeypatch):
    from localm.audit import request_privacy
    bugreport.arm_crash_guard(home=tmp_path, instance_id="i1")
    for keep in ("0", "1"):
        monkeypatch.setenv("LOCALM_KEEP_DIAGNOSTICS", keep)
        with request_privacy():
            debuglog.logger.info("private request, keep=%s", keep)
        debuglog.logger.info("after keep=%s", keep)
        assert _written(_file(run_dir), f"after keep={keep}")
    text = _file(run_dir).read_text(encoding="utf-8")
    assert "private request, keep=0" not in text and "private request, keep=1" in text


def test_privacy_mode_writes_no_file(tmp_path, run_dir, monkeypatch):
    monkeypatch.setenv("LOCALM_MODE", "privacy")
    bugreport.arm_crash_guard(home=tmp_path, instance_id="i1")
    debuglog.logger.info("a line")
    assert (run_dir / "server-crash.i1.marker").exists()
    assert not _file(run_dir).exists()


def test_the_file_goes_when_privacy_mode_is_switched_on(tmp_path, run_dir, monkeypatch):
    bugreport.arm_crash_guard(home=tmp_path, instance_id="i1")
    debuglog.logger.info("a line")
    assert _written(_file(run_dir), "a line")
    monkeypatch.setenv("LOCALM_MODE", "privacy")
    activity.recheck()
    assert _gone(_file(run_dir))
    debuglog.logger.info("a later line")
    time.sleep(0.2)
    assert not _file(run_dir).exists()


def test_the_config_route_asks_at_once():
    import inspect

    from localm.inference.routes import config
    source = inspect.getsource(config)
    assert (source.index("update_config, lambda cfg") < source.index("activity.recheck()")
            < source.index("set_credentials, cred_updates"))


_LOCK = '''
import os, sys, threading, time
from pathlib import Path
from localm import config, debuglog
from localm.bugreport import activity
debuglog.install_ring_buffer()
path = Path(sys.argv[1], "a.log")
settings = Path(config.CONFIG_FILE)
settings.write_text('{"mode": "full"}', encoding="utf-8")
activity.start(path)
debuglog.logger.info("first")
time.sleep(1.2)
settings.write_text(sys.argv[2], encoding="utf-8")
debuglog.logger.info("second")
time.sleep(1.2)
done = threading.Event()
threading.Thread(target=lambda: (debuglog.logger.info("third"), done.set()), daemon=True).start()
print("logging goes on" if done.wait(10) else "logging is locked", flush=True)
os._exit(0)
'''


@pytest.mark.parametrize("settings", ['{"mode": "full",', '{"mode": "full", "a_newer_key": 1}'],
                         ids=["damaged settings", "an unknown setting"])
def test_a_warning_of_the_settings_does_not_lock_the_log(tmp_path, settings):
    """The settings are read while the file is written, and that reading logs. In a process
    of its own: one whose log is locked does not end by itself."""
    env = {k: v for k, v in os.environ.items() if k not in ("LOCALM_MODE", "LOCALM_KEEP_DIAGNOSTICS")}
    done = subprocess.run([sys.executable, "-c", _LOCK, str(tmp_path), settings], cwd=ROOT,
                          env=dict(env, LOCALM_HOME=str(tmp_path)), capture_output=True,
                          text=True, timeout=60)
    assert done.stdout.strip().endswith("logging goes on"), done.stdout + done.stderr[-1500:]


_NESTED = '''
import json, os, sys, threading
from localm import debuglog
case, log, seen = sys.argv[1], debuglog.logger, []
debuglog.install_ring_buffer()
log.info("before")

class Handler(debuglog._OffThreadStreamHandler):
    def _write(self, text, record):
        seen.append(text)

handler = Handler(sys.stdout)

def nested():
    """As a __del__ that logs, run by the garbage collector inside a log call."""
    global nested
    nested = lambda: None
    log.info("from inside")

def run():
    if case == "the activity":
        debuglog.set_activity_sink(lambda entry: (seen.append(entry), nested()))
        log.info("after")
    elif case == "the count":
        with handler.writer()._count_lock:
            handler.writer().queue("inside", None)
    elif case == "the list of writers":
        with debuglog._log_writer._lock:
            handler.writer().queue("inside", None)
        handler.writer().drain(5)
    elif case == "the start of the thread":
        start = threading.Thread.start
        writer = handler.writer()
        threading.Thread.start = lambda self: (
            setattr(threading.Thread, "start", start), writer.queue("inside", None), start(self))
        writer.queue("after", None)
        writer.drain(5)
        seen.append(f"threads {sum(t.name == 'localm-log-writer' for t in threading.enumerate())}")
    elif case == "the making of the writer":
        make, before = debuglog._LogWriter.__init__, len(debuglog._log_writer.all())
        def init(self, of):
            debuglog._LogWriter.__init__ = make
            handler.writer().queue("inside", None)
            make(self, of)
        debuglog._LogWriter.__init__ = init
        handler.writer().queue("after", None)
        handler.writer().drain(5)
        seen.append(f"writers {len(debuglog._log_writer.all()) - before}")

worker = threading.Thread(target=run, daemon=True)
worker.start()
worker.join(10)
print(json.dumps("locked" if worker.is_alive() else [line.rsplit(" ", 1)[-1] for line in seen]),
      flush=True)
os._exit(0)
'''


@pytest.mark.parametrize("case, seen", [
    ("the activity", ["before", "inside", "after"]), ("the count", None),
    ("the list of writers", ["inside"]),
    ("the start of the thread", ["after", "inside", "1"]),
    ("the making of the writer", ["inside", "after", "1"])])
def test_a_log_call_inside_a_log_call_does_not_lock(tmp_path, case, seen):
    """In a process of its own: one whose log is locked does not end by itself."""
    done = subprocess.run([sys.executable, "-c", _NESTED, case], cwd=ROOT,
                          env=dict(os.environ, LOCALM_HOME=str(tmp_path)),
                          capture_output=True, text=True, timeout=60)
    out = done.stdout.strip().splitlines()[-1:]
    assert out and out != ['"locked"'], done.stdout + done.stderr[-1500:]
    assert seen is None or sorted(json.loads(out[0])) == sorted(seen), out


def test_the_file_stays_while_stopping_and_goes_at_the_end(tmp_path, run_dir):
    bugreport.arm_crash_guard(home=tmp_path, instance_id="i1")
    bugreport.clear_crash_marker(home=tmp_path, instance_id="i1")
    debuglog.logger.info("while stopping")
    assert _written(_file(run_dir), "while stopping")
    bugreport.release_crash_trace(home=tmp_path, instance_id="i1")
    debuglog.logger.info("after the stop")
    assert list(run_dir.iterdir()) == []


def test_the_file_keeps_the_newest_lines_within_its_limit(tmp_path, run_dir, monkeypatch):
    monkeypatch.setattr(activity, "_MAX_BYTES", 4000)
    bugreport.arm_crash_guard(home=tmp_path, instance_id="i1")
    for n in range(300):
        debuglog.logger.info("line %04d", n)
    assert _written(_file(run_dir), "line 0299")
    data = _file(run_dir).read_bytes()
    lines = data.decode("utf-8").splitlines()
    assert 1500 < len(data) <= 4000
    assert all(re.match(r"\d{4}-\d\d-\d\d .* line \d{4}$", line) for line in lines)
    assert [line[-4:] for line in lines] == [f"{n:04d}" for n in range(300 - len(lines), 300)]


def test_a_slow_disk_does_not_hold_up_a_log_call(tmp_path, run_dir, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(activity, "_append_bounded", lambda fh, data: release.wait(20))
    late = threading.Timer(8.0, release.set)
    late.start()
    try:
        began = time.monotonic()
        bugreport.arm_crash_guard(home=tmp_path, instance_id="i1")
        for _ in range(50):
            debuglog.logger.info("a line")
        assert time.monotonic() - began < 5
    finally:
        late.cancel()
        release.set()


def test_a_disk_error_ends_the_file_with_one_warning(tmp_path, run_dir, monkeypatch, caplog):
    def full(fh, data):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(activity, "_append_bounded", full)
    with caplog.at_level("WARNING", logger="localm"):
        bugreport.arm_crash_guard(home=tmp_path, instance_id="i1")
        debuglog.logger.warning("a line")
        assert _gone(_file(run_dir))
        time.sleep(0.2)
    said = [r.getMessage() for r in caplog.records if "last activity" in r.getMessage()]
    assert len(said) == 1 and "No space left on device" in said[0]


# -- the report ------------------------------------------------------------- #

def _crashed(tmp_path, monkeypatch, *, lines="the last thing it did\n", trace="",
             active_after=0.0, suffix="marker", diagnostics=True):
    """A run that ended without a clean stop; returns the contexts of the reports."""
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    now = time.time()
    record = run / f"server-crash.i1.{suffix}"
    record.write_text(json.dumps({"pid": 4242, "context": {}, "diagnostics": diagnostics}),
                      encoding="utf-8")
    os.utime(record, (now - 100, now - 100))
    if trace:
        path = run / "server-crash-trace.i1.txt"
        path.write_text(trace, encoding="utf-8")
        os.utime(path, (now - 60, now - 60))
    if lines is not None:
        _file(run).write_text(lines, encoding="utf-8")
        os.utime(_file(run), (now - 60 + active_after, now - 60 + active_after))
    told: list = []
    monkeypatch.setattr(instances, "pid_alive", lambda pid: False)
    monkeypatch.setattr(crash_recovery, "_native_fault_facts", lambda ctx, **k: None)
    monkeypatch.setattr(bugreport, "report_failure",
                        lambda **k: told.append(k) or tmp_path / "r.md")
    bugreport.check_and_report_prior_crash(home=tmp_path)
    assert not _file(run).exists()
    return told


@pytest.mark.parametrize("suffix", ["marker", "stopping"])
def test_the_report_shows_the_crashed_run_and_not_the_new_one(
        tmp_path, monkeypatch, run_dir, suffix):
    debuglog.logger.info("a line of the new server")
    told = _crashed(tmp_path, monkeypatch, trace=_FATAL, suffix=suffix)
    text = bugreport.build_report(summary="s", reason="r", context=told[0]["context"])
    assert "## Last activity of the run that crashed\n```\nthe last thing it did\n```" in text
    assert "a line of the new server" not in text and "## Recent activity" not in text


def test_a_report_without_kept_activity_says_so(tmp_path, monkeypatch, run_dir):
    told = _crashed(tmp_path, monkeypatch, lines=None)
    text = bugreport.build_report(summary="s", reason="r", context=told[0]["context"])
    assert "## Last activity of the run that crashed\n(none was kept)" in text


def test_the_section_is_cleaned_and_keeps_the_end():
    text = "\n".join(["Authorization: Bearer abcdef0123456789"] * 3
                     + ["x" * 99] * 200 + ["the end"])
    section = assembly._last_activity_section(text)
    assert section[3].endswith("the end") and len(section[3]) == 8000
    assert "abcdef0123456789" not in "\n".join(assembly._last_activity_section(text[:200]))


def test_a_run_that_may_not_be_reported_loses_its_activity_unread(tmp_path, monkeypatch, run_dir):
    assert _crashed(tmp_path, monkeypatch, diagnostics=False) == []


@pytest.mark.parametrize("platform, after, survived", [
    ("win32", 30.0, True), ("win32", 2.0, False), ("linux", 30.0, False)])
def test_a_fault_the_run_went_on_after_is_not_its_end(
        tmp_path, monkeypatch, run_dir, platform, after, survived):
    monkeypatch.setattr(crash_recovery.sys, "platform", platform)
    told = _crashed(tmp_path, monkeypatch, trace=_FATAL, active_after=after)
    assert ("access violation" in told[0]["summary"]) is not survived
    text = bugreport.build_report(summary="s", reason="r", context=told[0]["context"])
    assert ("the run went on after this fault" in text) is survived
    assert "Windows fatal exception: access violation" in text


def test_a_fault_a_stopping_run_went_on_after_is_not_reported(tmp_path, monkeypatch, run_dir):
    monkeypatch.setattr(crash_recovery.sys, "platform", "win32")
    assert _crashed(tmp_path, monkeypatch, trace=_FATAL, active_after=30.0,
                    suffix="stopping") == []


def test_a_trace_without_kept_activity_counts_as_before(tmp_path, monkeypatch, run_dir):
    monkeypatch.setattr(crash_recovery.sys, "platform", "win32")
    told = _crashed(tmp_path, monkeypatch, trace=_FATAL, lines=None)
    assert "access violation" in told[0]["summary"]
