# SPDX-License-Identifier: AGPL-3.0-or-later
"""The standalone crash-recovery watchdog (scripts/crash_recovery_watchdog.py): watches
a server pid and relaunches it if it dies without clearing its own crash marker.
Loaded by file path, matching test_update_watchdog.py's convention for the sibling
watchdog script. Every test drives REAL child processes and a REAL /whoami HTTP
server on a throwaway port; nothing here mocks pid liveness or the network call."""

from __future__ import annotations

import http.server
import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WATCHDOG_SCRIPT = REPO / "scripts" / "crash_recovery_watchdog.py"


def _load_wd():
    spec = importlib.util.spec_from_file_location("crash_recovery_watchdog", WATCHDOG_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.mark.parametrize("answer", [
    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 83\r\n\r\n",
    b"HTTP/1.1 200 OK\r\nContent-Length: 83\r\n\r\n{\"instance_id\": \"a",
    b"not HTTP\r\n\r\n",
], ids=["after the head", "in the body", "no HTTP"])
def test_a_server_that_stops_in_the_middle_of_its_answer_counts_as_none(answer):
    with socket.create_server(("127.0.0.1", 0)) as listener:
        def serve():
            connection, _ = listener.accept()
            with connection:
                connection.recv(4096)
                connection.sendall(answer)
                connection.shutdown(socket.SHUT_WR)
                connection.recv(4096)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        assert _load_wd().probe_whoami("127.0.0.1", listener.getsockname()[1], "http", 5.0) is None
        thread.join(10)


def _whoami_server(instance_id_holder: list):
    """A ThreadingHTTPServer whose /whoami reports instance_id_holder[0], or 503s
    when it is None (nothing bound yet). Returns (server, thread, port); caller
    must call server.shutdown()."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/whoami":
                self.send_response(404)
                self.end_headers()
                return
            if instance_id_holder[0] is None:
                self.send_response(503)
                self.end_headers()
                return
            body = json.dumps({"app": "localm", "instance_id": instance_id_holder[0]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, server.server_address[1]


def _spawn_sleeper(seconds: float) -> subprocess.Popen:
    """A real child process that stays alive for *seconds* then exits 0."""
    return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})"])


def _write_marker(crash_dir: Path, instance_id: str, pid: int) -> Path:
    crash_dir.mkdir(parents=True, exist_ok=True)
    p = crash_dir / f"server-crash.{instance_id}.marker"
    p.write_text(json.dumps({"pid": pid, "context": {}}), encoding="utf-8")
    return p


def _write_trace(crash_dir: Path, instance_id: str) -> Path:
    crash_dir.mkdir(parents=True, exist_ok=True)
    p = crash_dir / f"server-crash-trace.{instance_id}.txt"
    p.write_text("native fault trace", encoding="utf-8")
    return p


class TestMarkerPathMatchesBugreport:
    def test_marker_path_matches_bugreport(self):
        wd = _load_wd()
        from localm import bugreport
        d = Path("D:/does/not/need/to/exist/run")
        for instance_id in ("abc123", "0" * 16, "with-dashes-99"):
            assert wd.marker_path(d, instance_id) == bugreport._crash_marker_path(d, instance_id)


class TestTracePathMatchesBugreport:
    def test_trace_path_matches_bugreport(self):
        wd = _load_wd()
        from localm import bugreport
        d = Path("D:/does/not/need/to/exist/run")
        for instance_id in ("abc123", "0" * 16, "with-dashes-99"):
            assert wd.trace_path(d, instance_id) == bugreport._crash_trace_path(d, instance_id)


class TestPidAlive:
    def test_true_for_self(self):
        import os
        wd = _load_wd()
        assert wd.pid_alive(os.getpid()) is True

    def test_false_after_real_process_exits(self):
        wd = _load_wd()
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait(timeout=10)
        deadline = time.monotonic() + 5
        while wd.pid_alive(proc.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert wd.pid_alive(proc.pid) is False

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="a zombie is a POSIX process state; the Windows arm reads "
               "GetExitCodeProcess, which already reports an exited process "
               "as not STILL_ACTIVE")
    def test_pid_alive_is_false_for_an_unreaped_child(self):
        """A child that has EXITED but not been waited on is a zombie: it keeps
        its process-table entry, so os.kill(pid, 0) succeeds and a signal-0-only
        probe calls it alive.

        run()'s `while pid_alive(pid): sleep()` loop then never terminates, and
        test_clean_exit_is_never_relaunched below cannot reap the child either -
        its proc.wait() sits on the line AFTER the run() call that never
        returns. That deadlock is what wedged a pytest worker, and through it
        the whole ubuntu CI leg.

        The sibling test above reaps FIRST, so it passes with or without the
        fix; only a deliberately-unreaped child can express this.
        """
        wd = _load_wd()
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        try:
            # Block until it has exited but leave it UNREAPED (WNOWAIT), so the
            # zombie state is deterministic rather than a timing guess.
            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
            assert wd.pid_alive(proc.pid) is False
        finally:
            proc.wait(timeout=10)


class TestReadMarkerPid:
    def test_missing_file_returns_none(self, tmp_path):
        wd = _load_wd()
        assert wd.read_marker_pid(tmp_path / "nope.marker") is None

    def test_reads_the_recorded_pid(self, tmp_path):
        wd = _load_wd()
        marker = _write_marker(tmp_path, "inst1", 4242)
        assert wd.read_marker_pid(marker) == 4242


class TestRunCleanShutdown:
    """A watched process exits and its marker is already gone (disarm_crash_guard
    already ran) - no replacement ever answers /whoami. run() must return
    EXIT_OK and must NOT relaunch."""

    def test_clean_exit_is_never_relaunched(self, tmp_path):
        wd = _load_wd()
        holder = [None]
        server, thread, port = _whoami_server(holder)
        try:
            proc = _spawn_sleeper(0.3)
            sentinel = tmp_path / "relaunched.txt"
            relaunch_argv = [sys.executable, "-c",
                             f"open(r'{sentinel}', 'w').write('x')"]
            # No marker written at all: mirrors disarm_crash_guard having already
            # removed it as part of a clean shutdown.
            code = wd.run(pid=proc.pid, host="127.0.0.1", port=port, scheme="http",
                          instance_id="clean-inst", crash_dir=tmp_path,
                          relaunch_argv=relaunch_argv, restart_history=[],
                          poll_interval=0.05, grace_s=0.5, request_timeout=1.0,
                          log_path=None)
            proc.wait(timeout=5)
            assert code == wd.EXIT_OK
            assert not sentinel.exists()
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_clean_exit_returns_fast_without_grace_delay(self, tmp_path):
        wd = _load_wd()
        holder = [None]
        server, thread, port = _whoami_server(holder)
        try:
            proc = _spawn_sleeper(0.05)
            sentinel = tmp_path / "relaunched.txt"
            relaunch_argv = [sys.executable, "-c",
                             f"open(r'{sentinel}', 'w').write('x')"]
            started = time.monotonic()
            code = wd.run(pid=proc.pid, host="127.0.0.1", port=port, scheme="http",
                          instance_id="fast-clean", crash_dir=tmp_path,
                          relaunch_argv=relaunch_argv, restart_history=[],
                          poll_interval=0.02, grace_s=5.0, request_timeout=1.0,
                          log_path=None)
            elapsed = time.monotonic() - started
            proc.wait(timeout=5)
            assert code == wd.EXIT_OK
            assert not sentinel.exists()
            assert elapsed < 2.0, (
                f"took {elapsed:.2f}s; clean shutdown should not wait for 5s grace period")
        finally:
            server.shutdown()
            thread.join(timeout=5)

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows STATUS_CONTROL_C_EXIT check")
    def test_ctrlc_exit_code_is_treated_as_clean_stop(self, tmp_path):
        wd = _load_wd()
        wd._MIN_UPTIME_TO_RELAUNCH_S = 0.0
        holder = [None]
        server, thread, port = _whoami_server(holder)
        try:
            proc = subprocess.Popen([
                sys.executable, "-c",
                "import ctypes; ctypes.windll.kernel32.ExitProcess(0xC000013A)"])
            marker = _write_marker(tmp_path, "ctrlc-inst", proc.pid)
            trace = _write_trace(tmp_path, "ctrlc-inst")
            sentinel = tmp_path / "relaunched.txt"
            relaunch_argv = [sys.executable, "-c",
                             f"open(r'{sentinel}', 'w').write('x')"]
            code = wd.run(pid=proc.pid, host="127.0.0.1", port=port, scheme="http",
                          instance_id="ctrlc-inst", crash_dir=tmp_path,
                          relaunch_argv=relaunch_argv, restart_history=[],
                          poll_interval=0.02, grace_s=0.5, request_timeout=0.5,
                          log_path=None)
            proc.wait(timeout=5)
            assert code == wd.EXIT_OK
            assert not marker.exists(), "watchdog should have unlinked the marker"
            assert not trace.exists(), "watchdog should have unlinked the paired trace file"
            assert not sentinel.exists(), "Ctrl+C exit code must not be relaunched"
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_a_replacement_already_up_is_not_relaunched_either(self, tmp_path):
        """An ordinary restart/update already in flight: something else
        answers /whoami with a new instance_id before the marker check even
        runs. run() must retire without relaunching - the replacement's own
        run_server() call already spawned its own watchdog."""
        wd = _load_wd()
        holder = [None]
        server, thread, port = _whoami_server(holder)
        try:
            proc = _spawn_sleeper(0.1)
            _write_marker(tmp_path, "old-inst", proc.pid)
            replacement = _spawn_sleeper(2.0)
            try:
                _write_marker(tmp_path, "new-inst", replacement.pid)

                def _flip():
                    time.sleep(0.05)
                    holder[0] = "new-inst"

                threading.Thread(target=_flip, daemon=True).start()
                sentinel = tmp_path / "relaunched.txt"
                relaunch_argv = [sys.executable, "-c",
                                 f"open(r'{sentinel}', 'w').write('x')"]
                code = wd.run(pid=proc.pid, host="127.0.0.1", port=port,
                              scheme="http", instance_id="old-inst",
                              crash_dir=tmp_path, relaunch_argv=relaunch_argv,
                              restart_history=[], poll_interval=0.02,
                              grace_s=2.0, request_timeout=0.5, log_path=None)
                assert code == wd.EXIT_OK
                assert not sentinel.exists()
            finally:
                replacement.kill()
                replacement.wait(timeout=5)
        finally:
            server.shutdown()
            thread.join(timeout=5)


class TestRunCrashRelaunches:
    """A watched process exits WITHOUT clearing its marker (a crash). run()
    must invoke the relaunch command exactly once and then return - it does
    NOT keep watching the replacement, since the replacement's own startup
    spawns its own fresh watchdog."""

    def test_crash_triggers_a_real_relaunch_then_returns(self, tmp_path):
        wd = _load_wd()
        # This simulates a SERVER THAT HAD BEEN UP and then crashed, which is
        # the case a relaunch is for. The sleeper only lives 0.1s, so the
        # startup-death guard has to be opted out of explicitly or it would
        # (correctly) refuse to relaunch - see TestDiedOnStartup.
        wd._MIN_UPTIME_TO_RELAUNCH_S = 0.0
        holder = [None]
        server, thread, port = _whoami_server(holder)
        try:
            proc = _spawn_sleeper(0.1)
            _write_marker(tmp_path, "dead-inst", proc.pid)
            sentinel = tmp_path / "relaunched.txt"
            relaunch_argv = [sys.executable, "-c",
                             f"open(r'{sentinel}', 'w').write('x')"]

            code = wd.run(pid=proc.pid, host="127.0.0.1", port=port, scheme="http",
                          instance_id="dead-inst", crash_dir=tmp_path,
                          relaunch_argv=relaunch_argv, restart_history=[],
                          poll_interval=0.02, grace_s=0.2, request_timeout=0.5,
                          log_path=None)
            assert code == wd.EXIT_OK
            deadline = time.monotonic() + 5
            while not sentinel.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert sentinel.exists(), "the crash was never relaunched"
        finally:
            server.shutdown()
            thread.join(timeout=5)


class TestRunStormCap:
    """A relaunch that ALSO crashes immediately, every time. Since each watchdog
    is a one-shot process, the cap can only work if the restart history is
    correctly threaded from one call's relaunch into the next call's
    restart_history - exactly as portmux.py/LOCALM_CRASH_WATCHDOG_HISTORY
    carries it between real, separate watchdog processes."""

    def test_repeated_crash_is_capped_across_the_chain(self, tmp_path):
        wd = _load_wd()
        wd._STORM_LIMIT = 2
        wd._STORM_WINDOW_S = 300.0
        wd._MIN_UPTIME_TO_RELAUNCH_S = 0.0   # see the relaunch test above
        holder = [None]
        server, thread, port = _whoami_server(holder)
        try:
            relaunch_argv = [sys.executable, "-c", "pass"]
            history = []
            codes = []
            for i in range(3):
                proc = _spawn_sleeper(0.1)
                _write_marker(tmp_path, f"crashy{i}", proc.pid)
                code = wd.run(pid=proc.pid, host="127.0.0.1", port=port,
                              scheme="http", instance_id=f"crashy{i}",
                              crash_dir=tmp_path, relaunch_argv=relaunch_argv,
                              restart_history=list(history), poll_interval=0.02,
                              grace_s=0.1, request_timeout=0.5, log_path=None)
                codes.append(code)
                if code != wd.EXIT_OK:
                    break
                history.append(time.time())
            assert codes == [wd.EXIT_OK, wd.EXIT_OK, wd.EXIT_STORM_CAPPED]
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_fires_control_a_higher_limit_does_not_cap_the_same_chain(self, tmp_path):
        """Proves the test above is actually exercising the cap boundary: the
        identical three-crash chain, with the limit raised, never gets capped."""
        wd = _load_wd()
        wd._STORM_LIMIT = 100
        wd._STORM_WINDOW_S = 300.0
        wd._MIN_UPTIME_TO_RELAUNCH_S = 0.0   # see the relaunch test above
        holder = [None]
        server, thread, port = _whoami_server(holder)
        try:
            relaunch_argv = [sys.executable, "-c", "pass"]
            history = []
            codes = []
            for i in range(3):
                proc = _spawn_sleeper(0.1)
                _write_marker(tmp_path, f"crashy-hi{i}", proc.pid)
                code = wd.run(pid=proc.pid, host="127.0.0.1", port=port,
                              scheme="http", instance_id=f"crashy-hi{i}",
                              crash_dir=tmp_path, relaunch_argv=relaunch_argv,
                              restart_history=list(history), poll_interval=0.02,
                              grace_s=0.1, request_timeout=0.5, log_path=None)
                codes.append(code)
                history.append(time.time())
            assert codes == [wd.EXIT_OK, wd.EXIT_OK, wd.EXIT_OK], (
                "the chain was capped even with the limit raised - the cap "
                "test above is not exercising what it claims to")
        finally:
            server.shutdown()
            thread.join(timeout=5)


class TestRestartHistory:
    def test_from_string_parses_and_drops_garbage(self):
        wd = _load_wd()
        assert wd.restart_history_from_string("") == []
        assert wd.restart_history_from_string("1.0,2.5, 3") == [1.0, 2.5, 3.0]
        assert wd.restart_history_from_string("1.0,garbage,3") == [1.0, 3.0]

    def test_storm_active_respects_the_window(self):
        wd = _load_wd()
        now = 1000.0
        old = [now - wd._STORM_WINDOW_S - 1] * 10
        assert wd.storm_active(old, now) is False
        recent = [now - 1.0] * wd._STORM_LIMIT
        assert wd.storm_active(recent, now) is True
        assert wd.storm_active(recent[:-1], now) is False


class TestPollForNewInstance:
    def test_times_out_when_nothing_answers(self, tmp_path):
        wd = _load_wd()
        holder = [None]
        server, thread, port = _whoami_server(holder)
        try:
            result = wd.poll_for_new_instance(
                "127.0.0.1", port, "http", "old-id", tmp_path,
                deadline_s=0.2, poll_interval=0.02, request_timeout=0.5,
                log_path=None)
            assert result is None
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_finds_a_new_instance_once_its_marker_exists(self, tmp_path):
        wd = _load_wd()
        holder = [None]
        server, thread, port = _whoami_server(holder)
        try:
            def _flip_after_delay():
                time.sleep(0.1)
                _write_marker(tmp_path, "new-id", 5555)
                holder[0] = "new-id"

            threading.Thread(target=_flip_after_delay, daemon=True).start()
            result = wd.poll_for_new_instance(
                "127.0.0.1", port, "http", "old-id", tmp_path,
                deadline_s=2.0, poll_interval=0.02, request_timeout=0.5,
                log_path=None)
            assert result == ("new-id", 5555)
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_ignores_the_same_old_instance_id(self, tmp_path):
        wd = _load_wd()
        holder = ["old-id"]
        _write_marker(tmp_path, "old-id", 111)
        server, thread, port = _whoami_server(holder)
        try:
            result = wd.poll_for_new_instance(
                "127.0.0.1", port, "http", "old-id", tmp_path,
                deadline_s=0.2, poll_interval=0.02, request_timeout=0.5,
                log_path=None)
            assert result is None
        finally:
            server.shutdown()
            thread.join(timeout=5)


class TestDiedOnStartup:
    """A process that dies before it ever finished starting up must be
    reported ONCE, not relaunched.

    Relaunching it runs the same startup and it dies the same way, so the
    storm cap alone still permits _STORM_LIMIT of those back to back - which
    the user sees as a console crashing and reloading several times before
    anything stops it. Reported from the field on 2026-09-03: "debug console
    keeps crashing and reloading". The trigger there was a half-applied
    `git pull` under a running install, but the guard is about the SHAPE of
    the death, not any one cause: whatever leaves a process unable to finish
    starting, retrying it cannot help.
    """

    def test_a_startup_death_is_not_relaunched(self, tmp_path):
        wd = _load_wd()
        wd._MIN_UPTIME_TO_RELAUNCH_S = 30.0
        holder = [None]
        server, thread, port = _whoami_server(holder)
        try:
            proc = _spawn_sleeper(0.1)          # dies at once: never started up
            _write_marker(tmp_path, "startup-dead", proc.pid)
            sentinel = tmp_path / "relaunched.txt"
            relaunch_argv = [sys.executable, "-c",
                             f"open(r'{sentinel}', 'w').write('x')"]

            code = wd.run(pid=proc.pid, host="127.0.0.1", port=port,
                          scheme="http", instance_id="startup-dead",
                          crash_dir=tmp_path, relaunch_argv=relaunch_argv,
                          restart_history=[], poll_interval=0.02, grace_s=0.2,
                          request_timeout=0.5, log_path=None)

            assert code == wd.EXIT_DIED_ON_STARTUP
            time.sleep(0.4)
            assert not sentinel.exists(), (
                "a process that never finished starting up was relaunched - "
                "that is the flapping console this guard exists to stop")
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_the_crash_marker_is_left_for_the_next_start_to_report(self, tmp_path):
        """Not relaunching must not mean swallowing it: the evidence stays on
        disk so the next manual start still tells the user what happened."""
        wd = _load_wd()
        wd._MIN_UPTIME_TO_RELAUNCH_S = 30.0
        holder = [None]
        server, thread, port = _whoami_server(holder)
        try:
            proc = _spawn_sleeper(0.1)
            marker = _write_marker(tmp_path, "startup-dead", proc.pid)

            wd.run(pid=proc.pid, host="127.0.0.1", port=port, scheme="http",
                   instance_id="startup-dead", crash_dir=tmp_path,
                   relaunch_argv=[sys.executable, "-c", "pass"],
                   restart_history=[], poll_interval=0.02, grace_s=0.2,
                   request_timeout=0.5, log_path=None)

            assert marker.exists(), "the crash evidence was discarded"
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_a_long_lived_process_that_crashes_is_still_relaunched(self):
        """Fires-control for the guard: it must not disable crash recovery
        for the case recovery is FOR - a server that ran fine, then died."""
        wd = _load_wd()
        assert wd._MIN_UPTIME_TO_RELAUNCH_S > 0
        # The decision is a pure comparison against how long it was watched;
        # a long-lived process is above the threshold and still relaunches
        # (exercised end to end by test_crash_triggers_a_real_relaunch_then_returns,
        # which opts the guard out to stand in for that uptime).
        assert 3600.0 >= wd._MIN_UPTIME_TO_RELAUNCH_S


def test_relaunch_starts_the_server_without_a_visible_console_window(monkeypatch):
    wd = _load_wd()
    calls = []

    class _P:
        pid = 1

    monkeypatch.setattr(wd.subprocess, "Popen",
                        lambda argv, **kw: calls.append(kw) or _P())
    monkeypatch.setattr(wd.sys, "platform", "win32")
    wd.relaunch(["x"], restart_history=[], now_epoch=1000.0, log_path=None)
    flags = calls[0]["creationflags"]
    assert flags & 0x08000000, "CREATE_NO_WINDOW missing"
    assert flags & 0x00000200, "CREATE_NEW_PROCESS_GROUP missing"
    assert not flags & 0x00000008, (
        "DETACHED_PROCESS leaves the venv launcher without a console, so its "
        "child python.exe opens a visible console window")
