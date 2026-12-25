# SPDX-License-Identifier: AGPL-3.0-or-later
"""A captured event-loop hang trace (from the always-on watchdog) must be bundled
into a bug report automatically, so a non-technical tester who just files their
normal report carries the freeze diagnosis with them - no env var, no py-spy."""

import json
import os
import time

import localm.config as cfg
from localm import bugreport


def _seed_registry(home, *, pid, instance_id="testsrv",
                   started="2026-07-10T12:00:00+00:00"):
    """Seed a live-instance registry entry the way a running server advertises one
    (<home>/run/<id>.json). Only the fields live_server_hang_trace reads (pid,
    started) matter here; the file is a plain JSON dict, exactly what
    instances.list_entries parses."""
    run = home / "run"
    run.mkdir(parents=True, exist_ok=True)
    (run / f"{instance_id}.json").write_text(json.dumps({
        "instance_id": instance_id, "pid": pid, "port": 1, "host": "127.0.0.1",
        "root_dir": str(home), "mode": "full", "started": started,
    }), encoding="utf-8")


def _seed_hang(home, name=None, body=None):
    """Seed a hang capture the way the product actually produces one: the stall
    watchdog runs INSIDE the server process (http_server.py) and names the file
    hang_<date>_<os.getpid()>.log, and the only caller of save_user_report is a
    route in that same process. So the trace of the run being reported carries
    THIS process's pid. A foreign pid would be a file the product never creates
    on this path, and one a report must NOT attach, since it belongs to some
    other run."""
    logs = home / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    name = name or f"hang_2026-07-10_120000_{os.getpid()}.log"
    body = body or (
        f"===== LOCALM HANG WATCHDOG: event loop stalled 31.0s (pid {os.getpid()}) =====\n"
        'File "engine.py", line 302, in _list_gpus_probe\n'
        "    free, total = torch.cuda.mem_get_info(i)\n")
    (logs / name).write_text(body, encoding="utf-8")
    return logs / name


def test_recent_hang_traces_reads_the_capture(tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    _seed_hang(home)
    ht = bugreport._recent_hang_traces(pid=os.getpid())
    assert "LOCALM HANG WATCHDOG" in ht
    assert "mem_get_info" in ht        # the culprit frame is carried through


def test_recent_hang_traces_empty_when_no_freeze(tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    (home / "logs").mkdir(parents=True)
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    assert bugreport._recent_hang_traces(pid=os.getpid()) == ""   # healthy run leaves nothing


def test_build_report_renders_hang_section():
    text = bugreport.build_report(
        "x", context={"hang_traces": "MARKER-Z event loop stalled 40s\n frame"})
    assert "Server stall" in text
    assert "MARKER-Z" in text


def test_save_user_report_attaches_hang_trace_without_include_log(tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    _seed_hang(home, body="HANG-MARKER event loop stalled 30.0s\n frame here\n")
    path = bugreport.save_user_report("the app froze", include_log=False)
    assert path is not None
    text = path.read_text(encoding="utf-8")
    assert "Server stall" in text     # attached even with include_log=False
    assert "HANG-MARKER" in text


# --------------------------------------------------------------------------- #
#  The `localm bug-report` CLI files from a SEPARATE process than the frozen  #
#  server, so it finds the live server via the run registry rather than by    #
#  its own pid.                                                               #
# --------------------------------------------------------------------------- #

def test_live_server_hang_trace_attaches_live_servers_freeze(tmp_path, monkeypatch):
    from localm import instances
    home = tmp_path / ".localm"
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    # The frozen server is a DIFFERENT process than this one (its pid is not
    # os.getpid()). Simulate that pid being alive: the freeze belongs to a server
    # still running while the reporter runs `localm bug-report`.
    server_pid = 4242424
    monkeypatch.setattr(instances, "pid_alive", lambda pid: pid == server_pid)
    monkeypatch.setattr("localm.procs.started_at", lambda pid: time.time() - 60)
    _seed_registry(home, pid=server_pid)
    _seed_hang(home, name=f"hang_2026-07-10_120000_{server_pid}.log",
               body="LIVE-SRV-MARKER event loop stalled 30.0s\n frame\n")
    trace = bugreport.live_server_hang_trace()
    # Matched by the REGISTRY pid, not this process's pid.
    assert "LIVE-SRV-MARKER" in trace


def test_live_server_hang_trace_empty_without_a_registered_server(tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    # A freeze on disk named for THIS process, but no run/*.json entry. The CLI
    # does not fall back to its own pid; with no live server registered there is
    # nothing to attach.
    _seed_hang(home, body="SELF-PID-TRACE event loop stalled 30.0s\n")
    assert bugreport.live_server_hang_trace() == ""


def test_live_server_hang_trace_skips_a_dead_registered_server(tmp_path, monkeypatch):
    from localm import instances
    home = tmp_path / ".localm"
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    # A stale registry entry for a server that already exited (pid not alive). Its
    # freeze belongs to the crash-recovery path on the next start, not this one.
    dead_pid = 4242424
    monkeypatch.setattr(instances, "pid_alive", lambda pid: False)
    _seed_registry(home, pid=dead_pid)
    _seed_hang(home, name=f"hang_2026-07-10_120000_{dead_pid}.log",
               body="DEAD-SRV-TRACE event loop stalled 30.0s\n")
    assert bugreport.live_server_hang_trace() == ""


def test_bug_report_cli_bundles_live_server_hang_trace(cli_runner):
    """End-to-end through the REAL `localm bug-report` command: a live server has
    registered itself and captured a freeze; the generated report must carry the
    hang-trace section. Drives the actual CLI + registry + collector, with no
    mock of the collector.
    """
    from localm import instances
    from localm.cli import main
    home = cfg.HOME_DIR   # cli_runner points HOME_DIR (and LOCALM_HOME) at a throwaway
    # register_instance stamps pid=os.getpid(), which is alive, so the real
    # pid_alive path runs (no monkeypatch).
    instances.register_instance(home, instance_id="livesrv", port=8080,
                                host="127.0.0.1", root_dir=str(home),
                                mode="full", token="tok")
    _seed_hang(home, body="CLI-E2E-MARKER event loop stalled 42.0s\n frame\n")

    result = cli_runner.invoke(main, ["bug-report", "-m", "server froze during test"])
    assert result.exit_code == 0, result.output

    reports = sorted((home / "bug-reports").glob("bug-*.md"))
    assert reports, f"no report file written; CLI output:\n{result.output}"
    text = reports[-1].read_text(encoding="utf-8")
    assert "Server stall" in text
    assert "CLI-E2E-MARKER" in text


def _the_blocking_call_in_this_test(release, written):
    written.wait(60)
    release.wait(60)


def test_saved_report_carries_the_loop_thread_first_and_every_thread(tmp_path, monkeypatch):
    """The watchdog's own writer produces the trace; the saved report renders
    the event loop thread first with its blocking frame, every other thread
    after it, and no absolute path."""
    import threading
    from pathlib import Path

    from localm.inference import http_server as hs
    real_home = str(Path.home())
    home = tmp_path / ".localm"
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    model = home / "models" / "stalled-model.gguf"
    release, written = threading.Event(), threading.Event()
    loop = threading.Thread(target=_the_blocking_call_in_this_test,
                            args=(release, written), name="report-loop", daemon=True)
    other = threading.Thread(target=release.wait, args=(60,), name="report-other",
                             daemon=True)
    third = threading.Thread(target=release.wait, args=(60,), daemon=True)
    for thread in (loop, other, third):
        thread.start()
    trace = _seed_hang(home, body="===== LOCALM HANG WATCHDOG: event loop stalled 12.0s =====\n"
                                  f"while reading {model}\n")
    try:
        running = [t for t in threading.enumerate() if t is not threading.current_thread()]
        with open(trace, "a", encoding="utf-8") as fh:
            hs._write_thread_stacks(fh, loop.ident)
        # A thread that ended in the meantime may be missing.
        expected = {t.ident for t in running if t.is_alive()}
        written.set()
        path = bugreport.save_user_report("the app froze", include_log=False)
    finally:
        written.set()
        release.set()
        for thread in (loop, other, third):
            thread.join(5)
    assert path is not None
    text = path.read_text(encoding="utf-8")
    section = text.split("## Server stall", 1)[1].split("\n## ", 1)[0]
    assert "the event loop thread first" in section
    headers = [ln for ln in section.splitlines() if ln.startswith("Thread 0x")]
    assert headers[0].startswith(f"Thread 0x{loop.ident:08x} "), headers[:2]
    assert '"report-loop"' in headers[0] and "[event loop thread]" in headers[0]
    assert any('"report-other" daemon=True' in h for h in headers), headers
    shown = {int(h.split()[1], 16) for h in headers}
    assert {loop.ident, other.ident, third.ident} <= expected
    assert expected <= shown, (expected - shown, headers)
    assert "the event loop thread was in" in section
    assert "test_bugreport_hang_trace.py:" in section
    assert "in _the_blocking_call_in_this_test" in section.split(headers[1], 1)[0]
    assert 'File "' not in section
    assert str(Path("~") / model.relative_to(tmp_path)) in section
    for absolute in (str(tmp_path), real_home):
        assert absolute.lower() not in text.lower(), absolute


def test_saved_report_attaches_the_stall_watch_stacks_without_a_trace_file(
        tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    (home / "logs").mkdir(parents=True)
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    stacks = ("===== LOCALM STALL WATCH: loop stall of 13.0 s =====\n"
              "STALL-STACKS-MARKER\n")
    path = bugreport.save_user_report("froze", include_log=False, stall_stacks=stacks)
    text = path.read_text(encoding="utf-8")
    assert "Server stall" in text and "STALL-STACKS-MARKER" in text
    _seed_hang(home, body="FILE-TRACE-MARKER\n")
    text = bugreport.save_user_report("froze", include_log=False,
                                      stall_stacks=stacks).read_text(encoding="utf-8")
    assert "STALL-STACKS-MARKER" in text and "FILE-TRACE-MARKER" not in text


def test_a_long_trace_keeps_its_head_and_its_evidence_tail(tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    body = "HEAD-MARK\n" + "frame\n" * 5000 + "TAIL-EVIDENCE-MARK\n"
    _seed_hang(home, body=body)
    ht = bugreport._recent_hang_traces(pid=os.getpid(), max_chars=3000)
    assert "HEAD-MARK" in ht and "TAIL-EVIDENCE-MARK" in ht
    assert "trace truncated" in ht and len(ht) < 3300


def test_an_unscrubbable_trace_is_reported_as_not_collected(tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    _seed_hang(home, body="SECRET-TRACE-TEXT event loop stalled\n")

    def _boom(text):
        raise RuntimeError("scrub failed")

    monkeypatch.setattr(bugreport, "_scrub_secrets", _boom)
    trace, why = bugreport._recent_hang_traces_result(pid=os.getpid())
    assert trace == "" and "RuntimeError" in why and "SECRET-TRACE-TEXT" not in why
    monkeypatch.undo()
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    text = bugreport.build_report("x", context={"hang_unavailable": why})
    assert "## Server stall" in text and "(not collected:" in text


def test_report_sources_render_scrubbed_and_a_failed_source_says_so(monkeypatch):
    from localm.bugreport import diagnostics
    monkeypatch.setattr(bugreport, "_diagnostic_sources", {})
    diagnostics.add_source("system_state", lambda: {"error": "OSError"})
    diagnostics.add_source("server_activity", lambda: [
        "Requests in flight: 1", "  GET /api/token=abcdef123456789012345678 for 1.0 s"])
    text = bugreport.build_report("x")
    assert "## System state (when this report was made)" in text
    assert "(not collected: OSError)" in text
    assert "## What the server was doing (when this report was made)" in text
    assert "abcdef123456789012345678" not in text


def test_bug_report_route_passes_the_stall_watch_stacks(monkeypatch):
    """POST /api/bug-report hands the active stall watch's newest stacks to
    save_user_report."""
    from fastapi.testclient import TestClient

    from localm.inference import _stall_watch as sw
    from localm.inference.http_server import create_app
    seen = {}

    def _fake_save(*a, **kw):
        seen.update(kw)
        return None

    monkeypatch.setattr(bugreport, "save_user_report", _fake_save)
    monkeypatch.setattr(sw, "recent_stall_stacks", lambda: "ROUTE-STACKS")
    from unittest.mock import MagicMock
    engine = MagicMock()
    engine.display_name = "test-model"
    engine.loaded = True
    app = create_app(engine)
    c = TestClient(app)
    r = c.post("/api/bug-report", json={"description": "froze"},
               headers={"Authorization": f"Bearer {app.state.shell_token}"})
    assert seen.get("stall_stacks") == "ROUTE-STACKS", (r.status_code, r.text, seen)


def _scrub_failing_on(monkeypatch, marker):
    real = bugreport._scrub_secrets

    def scrub(text):
        if marker in str(text):
            raise RuntimeError("scrub failed")
        return real(text)

    monkeypatch.setattr(bugreport, "_scrub_secrets", scrub)


def test_a_stall_text_that_cannot_be_redacted_is_left_out_with_the_reason(monkeypatch):
    _scrub_failing_on(monkeypatch, "UNREDACTABLE-MARK")
    text = bugreport.build_report(
        "x", context={"hang_traces": "UNREDACTABLE-MARK event loop stalled\n frame"})
    assert "UNREDACTABLE-MARK" not in text
    section = text.split("## Server stall", 1)[1].split("\n## ", 1)[0]
    assert "(not collected:" in section and "RuntimeError" in section


def test_a_saved_report_with_unredactable_stall_stacks_is_still_saved_without_them(
        tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    (home / "logs").mkdir(parents=True)
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    _scrub_failing_on(monkeypatch, "UNREDACTABLE-STACKS")
    path = bugreport.save_user_report("froze", include_log=False,
                                      stall_stacks="UNREDACTABLE-STACKS\n frame")
    assert path is not None
    text = path.read_text(encoding="utf-8")
    assert "UNREDACTABLE-STACKS" not in text and "(not collected:" in text


def test_a_system_state_text_that_cannot_be_redacted_is_left_out(monkeypatch):
    from localm.bugreport import diagnostics
    monkeypatch.setattr(bugreport, "_diagnostic_sources", {})
    diagnostics.add_source("system_state", lambda: ["RAM: UNREDACTABLE-SYS"])
    _scrub_failing_on(monkeypatch, "UNREDACTABLE-SYS")
    text = bugreport.build_report("x")
    assert "UNREDACTABLE-SYS" not in text
    assert "## System state" in text and "could not be redacted" in text
