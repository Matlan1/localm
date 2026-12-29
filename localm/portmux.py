# SPDX-License-Identifier: AGPL-3.0-or-later
"""Same-port HTTP -> HTTPS handling for network binds.

When localm binds past loopback it serves HTTPS (built-in TLS, see ``tls.py``).
A browser that opens the plain ``http://`` URL on that port then speaks cleartext
to a TLS socket, the handshake fails, and the user sees a bare "connection
reset". This module handles that case WITHOUT a reverse proxy: it owns the public
listening socket, peeks the first byte of every connection, and either

  * TLS (the handshake starts with byte ``0x16``) -> transparently relays the
    raw bytes to an internal loopback uvicorn that terminates TLS and serves the
    app (TLS still terminates at uvicorn; this module only shuffles bytes), or
  * plaintext (an HTTP request) -> answers with a ``308`` redirect to the
    ``https://`` URL plus a small HTML catch page.

BOTH BINDS COME THROUGH HERE, INCLUDING THE PLAIN-HTTP LOOPBACK DEFAULT. The TLS
path relays to an internal TLS uvicorn as described above; the plain-HTTP path
runs the SAME first-byte peek (``_serve_async_plain``) so a client that wrongly
opens a TLS connection on this HTTP port is closed cleanly at the socket layer
instead of feeding a ClientHello into uvicorn's HTTP parser. Any setup failure
falls back to a direct uvicorn bind (``_run_uvicorn_on_socket``).

**CONSEQUENCE: the app never sees the client's socket.** Every accepted
connection is relayed over a fresh internal loopback connection, so the peer
uvicorn reports is PORTMUX'S OWN socket, owned by the server process, and
resolves to the SERVER'S OWN pid rather than the client's. Any local-identity or
peer-credential reasoning at the app layer is therefore invalid, not merely
imprecise: a check built on it would answer "trusted" for every caller while
appearing to ask.

Nothing trusts ``request.client.host`` for a security decision - the
loopback/network split is made from the configured bind host (see ``gui/web.py``
and ``http_server.py``'s ``bind_host`` gates) - and no such check may be added.
``visitor_address`` tells the management log where a request came from; it is not
such a check either.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import html
import logging
import re
import signal
import sys
import threading
import time
import traceback
import weakref
from typing import Callable, Optional

from localm.netlisten import create_listen_socket

# Child of the "localm" logger so records flow through its handlers (the debug
# file handler and the fd-2-stable console handler).
_log = logging.getLogger("localm.portmux")

# A TLS record begins with the handshake content-type byte 0x16; a plaintext
# HTTP request begins with an ASCII method letter. One byte distinguishes them.
_TLS_FIRST_BYTE = 0x16

# Seconds a stop gives in-flight responses before cancelling them, passed to
# uvicorn as timeout_graceful_shutdown at every bind. Left unset, a stop waits
# for the longest open response. See test_the_bound_is_short_enough_to_feel_immediate.
GRACEFUL_SHUTDOWN_TIMEOUT = 3.0
# Seconds a stop waits for the connections it has cut off to be gone.
_CUT_OFF_TIMEOUT = 1.0

# Host header shapes accepted before being reflected into a redirect:
# host[:port] for a DNS name or IPv4, or [v6]:port for IPv6.
_HOST_RE = re.compile(r"^[A-Za-z0-9.\-]+(:\d+)?$")
_HOST6_RE = re.compile(r"^\[[0-9A-Fa-f:]+\](:\d+)?$")
# A request target we are willing to preserve across the redirect: an absolute
# path of printable ASCII with no spaces or control characters.
_PATH_RE = re.compile(r"^/[!-~]*$")

_READ_CHUNK = 65536

# Seconds all tries together may take to connect to the internal uvicorn for an
# accepted connection, and the waits before each further try.
_UPSTREAM_BUDGET_S = 1.0
_UPSTREAM_RETRY_DELAYS = (0.05, 0.25)
# True since the last accepted connection could not be handed to the server.
_upstream_down = False

# Signals routed to a graceful stop of run_server() (see route_stop_signals).
# Names this platform does not define are skipped.
STOP_SIGNALS = ("SIGHUP", "SIGTERM", "SIGBREAK")

# run_server() calls in progress in this process, across threads.
_active_runs = 0
# A routed stop signal arrived during the current run_server() call.
_stop_requested = False
# The current run_server() call has finished serving and is disarming.
_stopping = False
# A shutdown was asked of the server of the current run_server() call.
_stop_noted = False
# One callable per server currently serving, each ending that server's serve.
_stop_hooks: list[Callable[[], None]] = []


def _discard_stop_hook(hook) -> None:
    try:
        _stop_hooks.remove(hook)
    except ValueError:
        pass


@contextlib.contextmanager
def _stop_hook(hook):
    """Register *hook* in _stop_hooks for the duration of the block."""
    _stop_hooks.append(hook)
    try:
        yield
    finally:
        _discard_stop_hook(hook)


_servers: weakref.WeakSet = weakref.WeakSet()


def _register_server(server):
    """Remember uvicorn *server* so :func:`stopping` can see a stop asked of it
    by Ctrl+C, a signal or :func:`_request_stop`. Returns *server*."""
    _servers.add(server)
    return server


def stopping() -> bool:
    """True once a uvicorn server this module is running has been asked to stop. A
    connection that never ends by itself (an event stream) reads this to end,
    because uvicorn leaves an in-progress response running until its graceful
    shutdown period is over."""
    return any(getattr(s, "should_exit", False) for s in list(_servers))


def note_stop() -> None:
    """Remember that a shutdown was asked of the server being served, before it happens,
    so that a restart under way does not go on. Nothing when none is served."""
    global _stop_noted
    if _active_runs > 0:
        _stop_noted = True


def stop_asked() -> bool:
    """Whether a stop was asked of the server being served: by a signal, Ctrl+C or
    :func:`note_stop`."""
    return stopping() or (_active_runs > 0 and (_stop_requested or _stopping or _stop_noted))


def _a_stop_ends_a_restart() -> None:
    """A stop of a server still starting after a restart: nothing starts it again."""
    from localm import restart_record
    if restart_record.pending():
        restart_record.done()


def _track_server(server, serve_task) -> None:
    """Make uvicorn *server* stoppable by _request_stop until *serve_task*
    (its serve() task) is done. A stop requested earlier in the current
    run_server() call is applied at once."""
    def hook():
        server.should_exit = True
    _stop_hooks.append(hook)
    serve_task.add_done_callback(lambda _task: _discard_stop_hook(hook))
    serve_task.add_done_callback(lambda _task: _servers.discard(server))
    if _stop_requested and _active_runs > 0:
        hook()


def _request_stop() -> None:
    """Record a stop request and end every registered server's serve through
    its stop hook; once the active run_server() call is disarming, only record
    it. Does nothing when no run_server() call is active."""
    global _stop_requested
    _a_stop_ends_a_restart()
    if _active_runs <= 0:
        return
    _stop_requested = True
    if not _stopping:
        for hook in list(_stop_hooks):
            hook()


def _on_stop_signal(signum, frame) -> None:
    """Handler installed by route_stop_signals(). Requests a stop (see
    _request_stop) while a run_server() call is active. With none active it
    does nothing when a stop was already requested (a repeated signal while
    the process winds down); otherwise it restores the default disposition and
    re-delivers *signum*, so the signal has its default effect."""
    _request_stop()
    if _stop_requested:
        return
    try:
        signal.signal(signum, signal.SIG_DFL)
    except (OSError, ValueError, RuntimeError):
        return
    signal.raise_signal(signum)


def request_stop() -> None:
    """End every server run_server() is serving, as a stop signal does. Does
    nothing when no run_server() call is active."""
    _request_stop()


def ignore_interrupt(signum, frame) -> None:
    """The SIGINT handler while the wakeup thread acts on Ctrl+C (see
    route_stop_signals): does nothing."""


def _deliver_woken_stops(sock, routed, on_interrupt=None) -> None:
    """Read signal numbers from the wakeup socket until it closes, requesting a
    stop for each one in *routed*. With *on_interrupt*, each SIGINT calls it
    once; what it raises is logged."""
    while True:
        try:
            data = sock.recv(64)
        except OSError:
            return
        if not data:
            return
        for number in data:
            if on_interrupt is not None and number == signal.SIGINT:
                try:
                    on_interrupt()
                except Exception:
                    _log.warning("portmux: Ctrl+C could not be handled", exc_info=True)
            elif number in routed:
                _request_stop()


def _start_stop_waker(routed, on_interrupt=None):
    """Point signal.set_wakeup_fd at a socket pair and run _deliver_woken_stops
    on its other end in a daemon thread, so a routed signal requests the stop,
    and SIGINT calls *on_interrupt*, without waiting for the main thread to run
    Python code. Returns a callable that restores the previous wakeup fd and
    ends the thread, or None (logged) when the wakeup fd cannot be set."""
    import socket
    try:
        reader, writer = socket.socketpair()
    except OSError as e:
        _log.warning("portmux: stop signals will wait for the main thread: %s", e)
        return None
    try:
        writer.setblocking(False)
        previous = signal.set_wakeup_fd(writer.fileno())
    except (OSError, ValueError, RuntimeError) as e:
        reader.close()
        writer.close()
        _log.warning("portmux: stop signals will wait for the main thread: %s", e)
        return None
    thread = threading.Thread(target=_deliver_woken_stops,
                              args=(reader, {int(sig) for sig in routed}, on_interrupt),
                              name="localm-stop-signals", daemon=True)
    thread.start()

    def stop():
        try:
            signal.set_wakeup_fd(previous)
        except (OSError, ValueError, RuntimeError):
            pass
        writer.close()
        thread.join(timeout=5)
        reader.close()
    return stop


@contextlib.contextmanager
def route_stop_signals(names=STOP_SIGNALS, *, serving_elsewhere: bool = False,
                       on_interrupt: Optional[Callable[[], None]] = None):
    """On the main thread, point every signal named in *names* that is at its
    default disposition (SIG_DFL) at _on_stop_signal for the duration of the
    block, then put SIG_DFL back on each one still pointing there. Ignored or
    otherwise handled signals are left alone, and so is every signal when this
    runs off the main thread. Names this platform does not define are skipped.

    With *serving_elsewhere* (run_server() runs on another thread while this
    thread may sit in native code that does not return to Python, such as a
    webview loop), the routed signals also reach a helper thread through
    signal.set_wakeup_fd (see _start_stop_waker); the previous wakeup fd is
    restored on exit. Yields the list of signals it routed.

    With *on_interrupt* as well, and SIGINT at Python's default handler, SIGINT
    raises no KeyboardInterrupt for the duration of the block: the helper thread
    calls *on_interrupt* once for each, so it must return at once. An ignored or
    otherwise handled SIGINT is left alone, and SIGINT is not taken when the
    wakeup fd cannot be set."""
    from localm import restart_record
    # A signal a restart's record still handles is at its default again for this block.
    restart_record.restore_signals()
    routed = []
    if threading.current_thread() is threading.main_thread():
        for name in names:
            sig = getattr(signal, name, None)
            if sig is None:
                continue
            try:
                if signal.getsignal(sig) is signal.SIG_DFL:
                    signal.signal(sig, _on_stop_signal)
                    routed.append(sig)
            except (OSError, ValueError, RuntimeError):
                pass
    interrupt = False
    if (on_interrupt is not None and serving_elsewhere
            and threading.current_thread() is threading.main_thread()
            and signal.getsignal(signal.SIGINT) is signal.default_int_handler):
        signal.signal(signal.SIGINT, ignore_interrupt)
        interrupt = True
    stop_waker = None
    if serving_elsewhere and (routed or interrupt):
        stop_waker = _start_stop_waker(routed, on_interrupt if interrupt else None)
    if interrupt and stop_waker is None:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield routed
    finally:
        if stop_waker is not None:
            stop_waker()
        if interrupt and signal.getsignal(signal.SIGINT) is ignore_interrupt:
            signal.signal(signal.SIGINT, signal.default_int_handler)
        for sig in routed:
            try:
                if signal.getsignal(sig) is _on_stop_signal:
                    signal.signal(sig, signal.SIG_DFL)
            except (OSError, ValueError, RuntimeError):
                pass


def argv_with_port(args: list, port: Optional[int]) -> list:
    """*args* (the command-line arguments after ``localm``) for a relaunch on
    *port*: every ``-p`` / ``--port`` option (``-p 8642``, ``-p8642``,
    ``--port 8642``, ``--port=8642``) is removed and a single ``-p <port>`` is
    appended, so a process that is relaunched repeatedly does not accumulate
    one more ``-p`` each time. A ``gui`` or ``serve`` command also gets ``--new``,
    so the relaunched server starts on its own port and does not attach to
    another server of the folder. With a falsy *port*, a copy of *args* is
    returned unchanged."""
    if not port:
        return list(args)
    kept: list = []
    skip_value = False
    for arg in args:
        if skip_value:
            skip_value = False
            continue
        if arg in ("-p", "--port"):
            skip_value = True
            continue
        if arg.startswith("--port=") or (arg.startswith("-p") and arg[2:].isdigit()):
            continue
        kept.append(arg)
    if kept[:1] in (["gui"], ["serve"]) and "--new" not in kept:
        kept.append("--new")
    return kept + ["-p", str(port)]


def _crash_watchdog_disabled() -> bool:
    import os
    return os.environ.get("LOCALM_CRASH_WATCHDOG", "").strip().lower() in (
        "0", "off", "false", "no")


def _spawn_crash_recovery_watchdog(*, host: str, port: int, tls: bool,
                                   instance_id: Optional[str], up_for: float = 0.0,
                                   restarted: bool = False):
    """Spawn ``scripts/crash_recovery_watchdog.py`` DETACHED, watching this
    process's own pid, so it can relaunch the server if this process dies
    without reaching ``disarm_crash_guard``. Never raises: a watchdog that
    fails to spawn must not block or fail server startup. Set
    ``LOCALM_CRASH_WATCHDOG=off`` to disable it. *up_for* is the seconds this
    server has been serving already; the watchdog counts them as time it watched.
    *restarted* says that a restart started this server; the watchdog then starts it
    again also when it dies right away.
    Returns the watchdog's process, or None when none was started."""
    if not instance_id:
        return
    in_container = False
    try:
        import json
        import os
        import subprocess

        from localm import bugreport, debuglog, procs
        from localm.bindhost import self_connect_host
        from localm.updater import in_container_image, repo_root

        in_container = in_container_image()
        if _crash_watchdog_disabled():
            _log.info("the crash watchdog is turned off (LOCALM_CRASH_WATCHDOG), so "
                      "a crash of this server leaves the coder's background jobs "
                      "running")
            return
        script = repo_root() / "scripts" / "crash_recovery_watchdog.py"
        if not script.is_file():
            _no_coder_job_teardown("this install has no crash watchdog "
                                   "(scripts/crash_recovery_watchdog.py)",
                                   in_container=in_container)
            return
        crash_dir = bugreport._crash_dir(home=None)
        from localm import selfcmd
        relaunch_argv = selfcmd.argv(*argv_with_port(sys.argv[1:], port))
        argv = [sys.executable, str(script),
               "--pid", str(os.getpid()),
               "--host", self_connect_host(host),
               "--port", str(port),
               "--scheme", "https" if tls else "http",
               "--instance-id", str(instance_id),
               "--crash-dir", str(crash_dir),
               "--relaunch-argv", json.dumps(relaunch_argv)]
        # A prior watchdog's own relaunch of THIS process sets this so the
        # rolling crash-storm window (each watchdog is a short-lived, one-shot
        # process, so it cannot keep the count in its own memory) survives
        # across the whole relaunch chain rather than resetting to zero every
        # time a fresh watchdog is spawned.
        restart_history = os.environ.get("LOCALM_CRASH_WATCHDOG_HISTORY", "")
        if restart_history:
            argv += ["--restart-history", restart_history]
        if up_for >= 1:
            argv += ["--up-for", f"{up_for:.0f}"]
        if restarted:
            argv.append("--restarted")
        argv.append("--listen")
        me = procs.current()
        here = _procs_here()
        if me is not None and here:
            argv += ["--procs-dir", os.path.join(procs.root(), procs.FOLDER),
                     "--procs-here", here, "--server-start", me.start]
        else:
            missing = (f"this localm keeps no process record ({procs.problem()})"
                       if me is None else
                       "this server's own file in the process record was not found")
            _no_coder_job_teardown(missing, in_container=in_container)
        if debuglog.debug_enabled() and bugreport._diagnostics_allowed():
            argv += ["--log-file", str(debuglog.logs_dir() / "crash-watchdog.log")]
        kwargs = dict(stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL, close_fds=True)
        if sys.platform == "win32":
            kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200))
        else:
            kwargs["start_new_session"] = True
        watchdog = procs.start(argv, purpose="crash watchdog", **kwargs)
        threading.Thread(target=_tell, args=(watchdog,), daemon=True,
                         name="localm-tell-watchdog").start()
        return watchdog
    except Exception as e:
        try:
            _log.warning("could not spawn the crash-recovery watchdog: %s", e)
            _no_coder_job_teardown(f"the crash watchdog could not start ({e})",
                                   in_container=in_container)
        except Exception:
            pass


# What the crash watchdog is to know of the loaded model, and set when that changes.
_told = ""
_told_changed = threading.Condition()


def tell_watchdog(line: str) -> None:
    """Have the crash watchdog told *line*, one line of ASCII: what the server it starts
    after a crash is to load. Only the newest counts. Never waits for the watchdog."""
    global _told
    with _told_changed:
        _told = line
        _told_changed.notify_all()


def _tell(watchdog) -> None:
    """Write each new line of :func:`tell_watchdog` to *watchdog* until it is gone."""
    said = ""
    while True:
        with _told_changed:
            while _told == said:
                _told_changed.wait()
            said = _told
        try:
            watchdog.stdin.write(said.encode("ascii") + b"\n")
            watchdog.stdin.flush()
        except (OSError, ValueError) as e:
            _log.info("the crash watchdog is not told the loaded model any more: %s", e)
            return


def _no_coder_job_teardown(why: str, *, in_container: bool) -> None:
    """Say at server start that a crash of this server does not stop the
    coder's background jobs, and *why*. In the container image
    (*in_container*) the server is the container's main process, so a crash
    ends the container and every job in it: that is logged, not shown."""
    if in_container:
        _log.info("%s; in this container a crash of the server ends the container "
                  "and the coder's background jobs with it", why)
        return
    msg = (f"If this server crashes, the background jobs the coder started keep "
           f"running, because {why}. A normal stop (localm stop, Ctrl+C) stops "
           "them.")
    _safe_notice(msg)
    try:
        _log.warning("%s", msg)
    except Exception:
        pass


def _procs_here() -> Optional[str]:
    """The machine and folder id that names the files of localm's process
    record, read off this process's own file (``<id>-<pid>-<start>.proc``), or
    None when it has none."""
    try:
        import os

        from localm import procs
        me = procs.current()
        if me is None:
            return None
        tail = f"-{me.pid}-{me.start}.proc"
        for name in os.listdir(os.path.join(procs.root(), procs.FOLDER)):
            if name.endswith(tail) and len(name) > len(tail):
                return name[:-len(tail)]
    except Exception:
        return None
    return None


def _own_procs_start() -> Optional[str]:
    """This process's start as localm's process record names it, or None."""
    try:
        from localm import procs
        me = procs.current()
        return me.start if me is not None else None
    except Exception:
        return None


def _stop_leftover_coder_jobs(crash_dir) -> int:
    """Stop the coder background jobs that an earlier server of this home left
    running when it died without a clean stop (its crash marker or stopping
    record is still in *crash_dir*), through ``stop_leftovers`` of
    ``scripts/crash_recovery_watchdog.py``: matched by pid and recorded start,
    never by name or port. Returns how many it stopped. Never raises."""
    try:
        import importlib.util
        import os
        from pathlib import Path

        from localm import procs

        if procs.current() is None:
            return 0
        script = Path(procs.root()) / "scripts" / "crash_recovery_watchdog.py"
        if not script.is_file():
            _log.warning("%s is missing: coder jobs left by an earlier server "
                         "that crashed cannot be stopped", script.name)
            return 0
        spec = importlib.util.spec_from_file_location("_localm_crash_watchdog", script)
        if spec is None or spec.loader is None:
            raise ImportError(str(script))
        watchdog = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(watchdog)
        stopped = watchdog.stop_leftovers(
            Path(crash_dir), Path(os.path.join(procs.root(), procs.FOLDER)),
            here=_procs_here())
        if stopped:
            _log.warning("stopped %d coder background job(s) left running by an "
                         "earlier localm server of this home that did not stop "
                         "cleanly", stopped)
        return stopped
    except Exception as e:
        _log.warning("could not stop the coder jobs left by an earlier server "
                     "that crashed: %s: %s", type(e).__name__, e)
        return 0


# What run_server armed for the server it is serving: (the arguments of
# _arm_crash_guard, the crash watchdog's process, the time.monotonic() it began
# serving), or None. _rearm_lock serialises arming it again.
_guard: Optional[tuple] = None
_rearm_lock = threading.Lock()


def _arm_crash_guard(bugreport, host: str, port: int, tls: bool,
                     instance_id: Optional[str], up_for: float = 0.0) -> None:
    """Arm the crash guard of *bugreport* (``localm.bugreport``) for this server,
    serving for *up_for* seconds so far, and start its crash watchdog."""
    global _guard
    from localm import restart_record
    bugreport.arm_crash_guard(context={"host": host, "port": port, "tls": tls,
                                       "procs_start": _own_procs_start()},
                              instance_id=instance_id)
    # Armed: the record of the restart this server came from has done its work.
    restarted = restart_record.pending()
    restart_record.done()
    watchdog = _spawn_crash_recovery_watchdog(host=host, port=port, tls=tls,
                                              instance_id=instance_id, up_for=up_for,
                                              restarted=restarted)
    _guard = ((bugreport, host, port, tls, instance_id), watchdog,
              time.monotonic() - up_for)


def watchdog_pid() -> Optional[int]:
    """The pid of the crash watchdog of the server being served, or None."""
    guard = _guard
    watchdog = guard[1] if guard else None
    return watchdog.pid if watchdog is not None and watchdog.poll() is None else None


def rearm_crash_guard() -> None:
    """Arm the crash guard again, with a new crash watchdog, for the server that
    run_server is serving, for a caller that disarmed the guard and goes on serving.
    The earlier watchdog, when it still runs, is ended first. Nothing when no server
    is serving or it is stopping. Thread-safe."""
    with _rearm_lock:
        if _guard is None or _stopping or _stop_requested:
            return
        args, watchdog, since = _guard
        if watchdog is not None and watchdog.poll() is None:
            watchdog.terminate()
            watchdog.wait(timeout=10)
        _arm_crash_guard(*args, up_for=time.monotonic() - since)


def run_server(
    app,
    host: str,
    port: int,
    ssl_certfile: Optional[str] = None,
    ssl_keyfile: Optional[str] = None,
    log_level: str = "warning",
) -> None:
    """Serve *app* on ``(host, port)``, blocking until interrupted.

    Without TLS it serves plain HTTP and closes a TLS connection opened on that
    port at the socket layer. With TLS it serves HTTPS and also catches a
    plain-HTTP request on the same port with an https redirect. Either falls
    back to a direct uvicorn bind if that first-byte peek cannot start.

    Pure transport: mDNS name advertising lives in the CLI that also prints the
    reachable URLs (``localm serve`` / ``localm gui``), so the advertised name and
    the printed name can never disagree - see ``localm/netname.py`` and the
    ``start_advertiser`` callers.

    On the main thread, SIGHUP, SIGTERM and SIGBREAK that are at their default
    disposition end serving gracefully for the whole call instead of ending the
    process (see route_stop_signals), so the crash marker is cleared on those
    stops as on Ctrl+C. The marker is cleared only after serving has ended,
    via bugreport.clear_crash_marker rather than disarm_crash_guard: faulthandler
    and the native-fault trace stay attached so a caller whose own teardown still
    has to unload native engines/the embedder (run_advertised's finally, which
    runs after this function returns) is still covered. That caller disarms the
    guard fully once its own teardown has run.
    """
    import uvicorn

    from localm import bugreport, restart_record
    global _active_runs, _stop_requested, _stopping, _stop_noted, _guard
    # Report a prior hard crash, then arm the crash guard for this run. Disarmed
    # in the finally on a clean exit. instance_id scopes the marker to this
    # instance. *app* is a generic ASGI callable, so .state is read via getattr.
    instance_id = getattr(getattr(app, "state", None), "instance_id", None)
    _stop_requested = False
    _stopping = False
    _stop_noted = False
    _active_runs += 1
    try:
        with route_stop_signals():
            crash_dir = bugreport._crash_dir(home=None)
            _stop_leftover_coder_jobs(crash_dir)
            for record, data in restart_record.leftovers(crash_dir):
                restart_record.to_marker(crash_dir, record, data)
            bugreport.check_and_report_prior_crash()
            _arm_crash_guard(bugreport, host, port, bool(ssl_certfile), instance_id)
            try:
                if not _stop_requested:
                    _serve(uvicorn, app, host, port, ssl_certfile, ssl_keyfile,
                           log_level)
            finally:
                _stopping = True
                _guard = None
                bugreport.clear_crash_marker(instance_id=instance_id)
    except KeyboardInterrupt:
        # Ctrl+C before the server is armed: nothing starts it again.
        restart_record.done()
        raise
    finally:
        _active_runs -= 1


def _serve(uvicorn, app, host, port, ssl_certfile, ssl_keyfile, log_level) -> None:
    """run_server()'s serving step: blocks until serving ends. A Ctrl+C
    (KeyboardInterrupt) ends it normally."""
    if not ssl_certfile:
        # Plain-HTTP bind. Fronted with the same first-byte peek the TLS path
        # uses, so a TLS connection opened on this HTTP port is closed at the
        # socket layer instead of reaching uvicorn's HTTP parser.
        try:
            asyncio.run(_serve_async_plain(app, host, port, log_level))
        except KeyboardInterrupt:
            pass
        except Exception:   # pragma: no cover - defensive fallback
            # Fall back to a direct uvicorn bind if the peek layer fails.
            import traceback
            traceback.print_exc()
            _run_uvicorn_on_socket(uvicorn, app, host, port,
                                   log_level=log_level)
        return

    try:
        asyncio.run(_serve_async(app, host, port, ssl_certfile, ssl_keyfile,
                                 log_level))
    except KeyboardInterrupt:
        pass
    except Exception:   # pragma: no cover - defensive fallback
        # Fall back to a direct TLS bind if the peek layer fails.
        import traceback
        traceback.print_exc()
        _run_uvicorn_on_socket(uvicorn, app, host, port,
                               log_level=log_level,
                               ssl_certfile=ssl_certfile,
                               ssl_keyfile=ssl_keyfile)


@functools.cache
def _http_protocol_ignoring_closed_connections():
    """uvicorn's own HTTP protocol class, except that bytes handed to a
    connection it has already closed are ignored."""
    from uvicorn.protocols.http.auto import AutoHTTPProtocol

    class IgnoringClosedConnections(AutoHTTPProtocol):
        transport: asyncio.Transport

        def data_received(self, data: bytes) -> None:
            # The Windows event loop can deliver bytes after close().
            if not self.transport.is_closing():
                super().data_received(data)

    return IgnoringClosedConnections


def _run_uvicorn_on_socket(uvicorn, app, host, port, *, log_level,
                           ssl_certfile=None, ssl_keyfile=None) -> None:
    """The last-resort direct uvicorn bind, on a socket built the same way the
    normal path builds it.

    uvicorn's own bind (a ``Config`` with host and port) reaches asyncio's
    create_server and silently re-applies IPV6_V6ONLY, which would serve IPv6
    only on a ``::`` bind and contradict the URLs already printed.
    ``Server.run(sockets=[...])`` takes the prepared socket instead, so the
    reachable set is the same on the degraded path as on the normal one.

    If even the socket cannot be built, this falls back to uvicorn's own binding
    (see _run_uvicorn_own_bind) and logs a warning naming the failure.

    Either server is stoppable by _request_stop, from any thread, while it
    serves, and a Ctrl+C (KeyboardInterrupt) ends either one normally."""
    global _direct
    _direct = True
    config_kwargs = dict(app=app, log_level=log_level,
                         timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_TIMEOUT,
                         http=_http_protocol_ignoring_closed_connections())
    if ssl_certfile:
        config_kwargs.update(ssl_certfile=ssl_certfile, ssl_keyfile=ssl_keyfile)
    try:
        sock = create_listen_socket(host, port)
    except OSError as e:
        _log.warning("portmux: could not build the listening socket for %s:%s "
                     "(%s); falling back to uvicorn's own bind, which serves "
                     "IPv6 only for a :: host", host, port, e)
        _run_uvicorn_own_bind(uvicorn, host, port, config_kwargs)
        return
    try:
        server = _register_server(
            uvicorn.Server(uvicorn.Config(host=host, port=port, **config_kwargs)))
    except BaseException:
        sock.close()
        raise

    def hook():
        server.should_exit = True
    with _stop_hook(hook):
        try:
            if _stop_requested and _active_runs > 0:
                hook()
            try:
                server.run(sockets=[sock])
            except KeyboardInterrupt:
                pass
        finally:
            _servers.discard(server)


def _run_uvicorn_own_bind(uvicorn, host, port, config_kwargs) -> None:
    """Serve through uvicorn's own bind, as uvicorn.run(host=..., port=...) does
    for one worker without reload: a Ctrl+C (KeyboardInterrupt) ends it
    normally, and a server that never started (its lifespan startup failed, or
    the bind failed) exits with uvicorn's startup-failure code. The server is
    stoppable by _request_stop from any thread while it serves, and nothing is
    served when a stop was already requested in the current run_server() call."""
    from uvicorn.main import STARTUP_FAILURE
    server = _register_server(
        uvicorn.Server(uvicorn.Config(host=host, port=port, **config_kwargs)))

    def hook():
        server.should_exit = True
    with _stop_hook(hook):
        try:
            if _stop_requested and _active_runs > 0:
                return
            try:
                server.run()
            except KeyboardInterrupt:
                pass
        finally:
            _servers.discard(server)
    if not server.started:
        sys.exit(STARTUP_FAILURE)


def _track_conn_task(inflight: set[asyncio.Task], coro) -> None:
    """Schedule *coro* as a per-connection task, kept in *inflight* until it
    ends so that a stop can cancel and await it."""
    task = asyncio.ensure_future(coro)
    inflight.add(task)
    task.add_done_callback(inflight.discard)


async def _cancel_inflight_conns(inflight: set[asyncio.Task]) -> None:
    """Cancel and await every still-pending task tracked via
    :func:`_track_conn_task`, so shutdown never abandons a connection mid-relay.
    A task that already finished on its own (the common case) is not touched."""
    pending = [t for t in inflight if not t.done()]
    for t in pending:
        t.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


class _Front:
    """The connections one public listener has accepted: a task per connection
    running ``handle(reader, writer)``, and every transport, which a stop closes
    itself."""

    def __init__(self, handle):
        self._handle = handle
        self._tasks: set[asyncio.Task] = set()
        self._transports: weakref.WeakSet = weakref.WeakSet()
        self._closing = False

    def connected(self, reader, writer) -> None:
        """``start_server``'s callback. A connection announced once
        :meth:`close` has begun is dropped."""
        if self._closing:
            writer.transport.abort()
            return
        self._transports.add(writer.transport)
        _track_conn_task(self._tasks, self._handle(reader, writer))

    async def close(self, listener) -> None:
        """Close *listener* and every connection it accepted, and return once
        all are gone. Bytes already queued for a client have
        ``GRACEFUL_SHUTDOWN_TIMEOUT`` seconds to leave; a client that has not
        taken them by then is cut off. Returns with a warning when one is
        still counted as open ``_CUT_OFF_TIMEOUT`` seconds later."""
        self._closing = True
        listener.close()
        await _cancel_inflight_conns(self._tasks)
        for transport in list(self._transports):
            if not transport.is_closing():
                transport.close()
        try:
            await asyncio.wait_for(listener.wait_closed(), GRACEFUL_SHUTDOWN_TIMEOUT)
        except TimeoutError:
            # Only transports with bytes left: abort() on one that has already
            # finished closing raises.
            unread = [t for t in self._transports if t.get_write_buffer_size()]
            _log.debug("portmux: stopping, %d connection(s) not reading were cut off",
                       len(unread))
            for transport in unread:
                transport.abort()
            try:
                await asyncio.wait_for(listener.wait_closed(), _CUT_OFF_TIMEOUT)
            except TimeoutError:
                _log.warning("portmux: a connection is still counted as open after "
                             "every one was closed; stopping without waiting for it")


def _accepted_after_close(context) -> bool:
    """True for the loop error the Windows event loop raises when a connection
    arrives while its listening socket is being closed."""
    error = context.get("exception")
    if not isinstance(error, AssertionError) or error.__traceback__ is None:
        return False
    callback = getattr(context.get("handle"), "_callback", None)
    if not getattr(callback, "__qualname__", "").endswith("_start_serving.<locals>.loop"):
        return False
    return traceback.extract_tb(error.__traceback__)[-1].name == "_attach"


def _quiet_accept_after_close(loop) -> None:
    """Log the error :func:`_accepted_after_close` names at DEBUG instead of
    reporting it. Every other error of *loop* goes to the handler it had."""
    previous = loop.get_exception_handler()

    def handle(loop, context):
        if _accepted_after_close(context):
            _log.debug("portmux: a connection arrived while its listener was closing "
                       "and was dropped")
        elif previous is None:
            loop.default_exception_handler(context)
        else:
            previous(loop, context)

    loop.set_exception_handler(handle)


def _internal_port(server) -> Optional[int]:
    """The port a started internal uvicorn *server* listens on, or None when it
    has already closed its sockets (it was stopped during its startup)."""
    for listener in server.servers:
        for sock in listener.sockets:
            return sock.getsockname()[1]
    return None


async def _serve_async(app, host, port, ssl_certfile, ssl_keyfile, log_level) -> None:
    import uvicorn

    # Internal loopback uvicorn that terminates TLS and serves the real app on an
    # ephemeral port (0 -> the OS picks a free one).
    config = uvicorn.Config(
        app, host="127.0.0.1", port=0, log_level=log_level,
        ssl_certfile=ssl_certfile, ssl_keyfile=ssl_keyfile,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_TIMEOUT,
        http=_http_protocol_ignoring_closed_connections(),
    )
    server = _register_server(uvicorn.Server(config))
    serve_task = asyncio.ensure_future(server.serve())
    _track_server(server, serve_task)

    # Wait until uvicorn is actually listening so we know the internal port.
    while not server.started and not serve_task.done():
        await asyncio.sleep(0.02)
    if serve_task.done():
        serve_task.result()   # re-raise uvicorn's startup error
        return
    internal_port = _internal_port(server)
    if internal_port is None:
        await serve_task
        return
    _harden_uvicorn_logging()
    _quiet_accept_after_close(asyncio.get_running_loop())

    front = _Front(lambda reader, writer: _handle_conn(reader, writer, internal_port, port))

    # Family-aware listening socket, not start_server(host=..., port=...):
    # asyncio forces IPV6_V6ONLY on every AF_INET6 socket it builds, which would
    # make `-H ::` IPv6-only.
    _lsock = create_listen_socket(host, port)
    try:
        demux = await asyncio.start_server(front.connected, sock=_lsock)
    except BaseException:
        _lsock.close()
        raise

    # Keeps the Windows event loop waking up so it can process Ctrl+C.
    wakeup_task = None
    if sys.platform == "win32":
        async def _wakeup():
            while True:
                await asyncio.sleep(0.5)
        wakeup_task = asyncio.ensure_future(_wakeup())

    try:
        await serve_task          # runs until Ctrl+C / should_exit
    finally:
        if wakeup_task:
            wakeup_task.cancel()
        await front.close(demux)
        server.should_exit = True


async def _serve_async_plain(app, host, port, log_level) -> None:
    """Serve plain HTTP behind the same first-byte peek as the TLS path: real HTTP
    is relayed to an internal uvicorn; a TLS handshake on this HTTP port (a client
    that wrongly tried HTTPS) is closed cleanly and surfaced once, so uvicorn's
    HTTP parser never sees the TLS bytes and the 'Invalid HTTP request' flood
    cannot happen at the source."""
    import uvicorn

    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level=log_level,
                            timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_TIMEOUT,
                            http=_http_protocol_ignoring_closed_connections())
    server = _register_server(uvicorn.Server(config))
    serve_task = asyncio.ensure_future(server.serve())
    _track_server(server, serve_task)

    while not server.started and not serve_task.done():
        await asyncio.sleep(0.02)
    if serve_task.done():
        serve_task.result()   # re-raise uvicorn's startup error
        return
    internal_port = _internal_port(server)
    if internal_port is None:
        await serve_task
        return
    _harden_uvicorn_logging()
    _quiet_accept_after_close(asyncio.get_running_loop())

    state = {"warned": False, "count": 0}
    front = _Front(lambda reader, writer: _handle_conn_plain(
        reader, writer, internal_port, port, state))

    # Family-aware listening socket, not start_server(host=..., port=...):
    # asyncio forces IPV6_V6ONLY on every AF_INET6 socket it builds, which would
    # make `-H ::` IPv6-only.
    _lsock = create_listen_socket(host, port)
    try:
        demux = await asyncio.start_server(front.connected, sock=_lsock)
    except BaseException:
        _lsock.close()
        raise

    # Keeps the Windows event loop waking up so it can process Ctrl+C.
    wakeup_task = None
    if sys.platform == "win32":
        async def _wakeup():
            while True:
                await asyncio.sleep(0.5)
        wakeup_task = asyncio.ensure_future(_wakeup())

    try:
        await serve_task          # runs until Ctrl+C / should_exit
    finally:
        if wakeup_task:
            wakeup_task.cancel()
        await front.close(demux)
        server.should_exit = True


async def _handle_conn_plain(reader, writer, internal_port, public_port, state) -> None:
    """Peek the first byte: a TLS ClientHello (wrong scheme on the HTTP port) is
    closed cleanly and noted; anything else is a real HTTP connection and is
    relayed to the internal uvicorn unchanged.

    One try/finally around the WHOLE body, not just the part after the first
    byte: this task can be cancelled by :func:`_cancel_inflight_conns` on
    shutdown, and cancellation can land anywhere including inside the initial
    ``readexactly``, which must still close the writer."""
    try:
        first = await reader.readexactly(1)
        if first[0] == _TLS_FIRST_BYTE:
            # A TLS handshake cannot be completed on a plain-HTTP port, so the
            # connection is closed and the cause surfaced once.
            _note_tls_on_http(public_port, state)
        else:
            await _relay(first, reader, writer, internal_port)
    except (asyncio.IncompleteReadError, ConnectionError, OSError):
        pass
    finally:
        _safe_close(writer)


def _note_tls_on_http(public_port, state) -> None:
    """Surface a wrong-scheme (HTTPS-on-the-HTTP-port) connection honestly without
    flooding: one prominent notice with the cause + fix, the rest counted at debug
    level. The first notice is written to a STABLE stderr duplicate so it is
    immune to the model-load fd-2 redirect; writing through the live stderr during
    that window turns a benign reject into a WinError-6 cascade."""
    state["count"] += 1
    if state["warned"]:
        # Already surfaced once this run; further occurrences are counted at debug
        # level only.
        try:
            _log.debug("TLS handshake on the plain-HTTP port %d again (count=%d)",
                       public_port, state["count"])
        except Exception:
            pass
        return
    state["warned"] = True
    msg = (
        "A client tried to use HTTPS on the plain-HTTP port %d. This is almost "
        "always a browser that cached an HTTPS upgrade for this address (HSTS, a "
        "service worker, or HTTPS-First/Only mode): it keeps opening TLS "
        "connections that this HTTP port cannot answer. Open http://127.0.0.1:%d "
        "explicitly, or clear this site's data. (Further occurrences this run are "
        "logged at debug level.)" % (public_port, public_port)
    )
    _safe_notice(msg)               # one-time, fd-2-safe console line
    try:
        _log.debug("%s", msg)        # also recorded in the debug log file
    except Exception:
        pass


async def _handle_conn(reader, writer, internal_port, public_port) -> None:
    """Peek the first byte and route: TLS -> relay to uvicorn, else -> redirect.

    One try/finally around the WHOLE body, including the initial ``readexactly``
    - see :func:`_handle_conn_plain`."""
    try:
        first = await reader.readexactly(1)
        if first[0] == _TLS_FIRST_BYTE:
            await _relay(first, reader, writer, internal_port)
        else:
            await _redirect_to_https(first, reader, writer, public_port)
    except (asyncio.IncompleteReadError, ConnectionError, OSError):
        pass
    finally:
        _safe_close(writer)


async def _connect_within(internal_port, seconds):
    """``asyncio.open_connection`` to the internal uvicorn, or TimeoutError when
    it is not open after *seconds*. A connect the event loop already completed
    counts even when the loop itself was late."""
    task = asyncio.ensure_future(asyncio.open_connection("127.0.0.1", internal_port))
    # Reads the outcome, so a refusal nobody awaited is not reported as a crash.
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    try:
        await asyncio.wait({task}, timeout=seconds)
        for _ in range(20):
            if task.done():
                return task.result()
            await asyncio.sleep(0)
        raise TimeoutError(f"not open after {seconds:.2g} s")
    finally:
        if not task.done():
            task.cancel()


async def _open_upstream(internal_port):
    """A connection to the internal uvicorn as ``(reader, writer)``, tried again
    while ``_UPSTREAM_BUDGET_S`` lasts when it cannot be opened. None when every
    try failed; the caller's client is then closed without an answer. The first
    failure of an outage is logged at WARNING, later ones and those while the
    server stops at DEBUG."""
    global _upstream_down
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _UPSTREAM_BUDGET_S
    error: Exception = TimeoutError("no time to connect")
    for delay in (*_UPSTREAM_RETRY_DELAYS, None):
        left = deadline - loop.time()
        if left <= 0:
            break
        try:
            opened = await _connect_within(internal_port, left)
        except OSError as e:
            error = e
        else:
            if _upstream_down:
                _upstream_down = False
                _log.info("portmux: connections reach the server again")
            return opened
        if delay is None or stopping() or loop.time() + delay >= deadline:
            break
        await asyncio.sleep(delay)
    quiet = _upstream_down or stopping()
    _upstream_down = _upstream_down or not stopping()
    _log.log(logging.DEBUG if quiet else logging.WARNING,
             "portmux: an accepted connection could not be handed to the server "
             "(%s: %s) and was closed unanswered", type(error).__name__, error)
    return None


# The address of every visitor whose connection is being relayed, under the port of
# the relay's own connection to the internal uvicorn.
_visitors: dict[int, str] = {}
# True once uvicorn listens on the public port itself, without the relay.
_direct = False


def visitor_address(request) -> str:
    """The IP address whose connection brought *request*, or "" when that is not
    known: the connection is gone, or the request has an ``X-Forwarded-For`` header,
    by which uvicorn replaces ``request.client``. For a proxy that sends no such
    header, the address of the proxy. For a log only."""
    if request.client is None or "x-forwarded-for" in request.headers:
        return ""
    host = request.client.host if _direct else _visitors.get(request.client.port, "")
    return host.removeprefix("::ffff:").partition("%")[0]


async def _relay(first, c_reader, c_writer, internal_port) -> None:
    """Transparently pipe a connection to the internal uvicorn. The already
    consumed first byte is written through first so the stream is intact. Generic
    over scheme: the TLS path relays the ClientHello onward; the plain path relays
    the HTTP request line onward."""
    upstream = await _open_upstream(internal_port)
    if upstream is None:
        return
    u_reader, u_writer = upstream
    inner = (u_writer.get_extra_info("sockname") or (None, 0))[1]
    _visitors[inner] = (c_writer.get_extra_info("peername") or ("",))[0]
    try:
        u_writer.write(first)
        await u_writer.drain()
        await asyncio.gather(
            _pump(c_reader, u_writer),
            _pump(u_reader, c_writer),
        )
    finally:
        _visitors.pop(inner, None)
        _safe_close(u_writer)


async def _pump(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
    """Copy bytes src -> dst until EOF, then half-close dst so the peer sees it."""
    try:
        while True:
            data = await src.read(_READ_CHUNK)
            if not data:
                break
            dst.write(data)
            await dst.drain()
    except (ConnectionError, OSError, asyncio.CancelledError):
        pass
    finally:
        try:
            if dst.can_write_eof():
                dst.write_eof()
        except (OSError, RuntimeError):
            pass


async def _redirect_to_https(first, c_reader, c_writer, public_port) -> None:
    """Answer a plaintext HTTP request with a 308 to the https:// equivalent on
    the same host:port, plus a small HTML catch page."""
    try:
        rest = await asyncio.wait_for(c_reader.readuntil(b"\r\n\r\n"), timeout=5)
    except (TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError, OSError) as exc:
        rest = getattr(exc, "partial", b"") or b""

    head = (first + rest).decode("latin-1", "replace")
    lines = head.split("\r\n")
    request_line = lines[0] if lines else ""
    parts = request_line.split(" ")
    path = parts[1] if len(parts) >= 2 else "/"
    if not _PATH_RE.match(path):
        path = "/"

    host_header = ""
    for ln in lines[1:]:
        if ln.lower().startswith("host:"):
            host_header = ln.split(":", 1)[1].strip()
            break

    location = None
    if _HOST_RE.match(host_header) or _HOST6_RE.match(host_header):
        # Append the port when the Host header omits it, so the redirect targets
        # this non-standard port rather than :443. IPv6 keeps its port after the
        # closing bracket.
        bracketed = host_header.startswith("[")
        has_port = ("]:" in host_header) if bracketed else (":" in host_header)
        authority = host_header if has_port else f"{host_header}:{public_port}"
        location = f"https://{authority}{path}"

    if location:
        safe = html.escape(location, quote=True)
        body = (
            "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<meta http-equiv=\"refresh\" content=\"0;url={safe}\">"
            "<title>localm - secure connection</title></head>"
            "<body style=\"font-family:system-ui,Segoe UI,sans-serif;"
            "background:#0f1115;color:#d7dde7;padding:2rem\">"
            "<h2 style=\"color:#4f9cf9\">localm uses a secure connection</h2>"
            f"<p>This server speaks <b>https</b>. Redirecting to "
            f"<a style=\"color:#4f9cf9\" href=\"{safe}\">{safe}</a> ...</p>"
            "<p style=\"color:#8b94a5\">If your browser does not redirect, "
            "tap the link above.</p></body></html>"
        ).encode()
        head_bytes = (
            "HTTP/1.1 308 Permanent Redirect\r\n"
            f"Location: {location}\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin-1")
    else:
        # No usable Host header (e.g. HTTP/1.0 without one): cannot build a
        # redirect target, so just explain the situation.
        body = (
            b"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            b"<title>localm - secure connection</title></head>"
            b"<body style=\"font-family:system-ui,Segoe UI,sans-serif;"
            b"background:#0f1115;color:#d7dde7;padding:2rem\">"
            b"<h2 style=\"color:#4f9cf9\">localm uses a secure connection</h2>"
            b"<p>This server speaks <b>https</b>, not http. Reopen this address "
            b"with <b>https://</b> in front.</p></body></html>"
        )
        head_bytes = (
            "HTTP/1.1 400 Bad Request\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin-1")

    c_writer.write(head_bytes + body)
    await c_writer.drain()


def _safe_close(writer: Optional[asyncio.StreamWriter]) -> None:
    if writer is None:
        return
    try:
        writer.close()
    except (OSError, RuntimeError):
        pass


_stable_stream = None
_stable_resolved = False


def _get_stable_stream():
    """A duplicate of stderr taken ONCE (cached) so it is immune to the model-load
    fd-2 juggling the llama.cpp backend uses to silence native output (the same
    mechanism debuglog uses for the console mirror). MUST be resolved early, while
    fd 2 is the real console - resolving it lazily during a redirect window would
    duplicate the redirected fd and lose the output. Returns None when stderr has
    no duplicable fd (a detached process); callers fall back."""
    global _stable_stream, _stable_resolved
    if not _stable_resolved:
        _stable_resolved = True
        try:
            from localm.debuglog import _stable_console_stream
            _stable_stream = _stable_console_stream()
        except Exception:
            _stable_stream = None
    return _stable_stream


def _safe_notice(msg: str) -> None:
    """Write a one-time operational notice through the stable stderr duplicate.

    Writing a log line through the LIVE stderr during the model-load fd-2 redirect
    window raises OSError [WinError 6] on Windows, and Python's logging then prints
    a multi-line '--- Logging error ---' traceback per line. A failure to emit the
    courtesy hint must never take down the server, so the write is best-effort;
    the connection itself is already handled by the caller."""
    try:
        stream = _get_stable_stream() or sys.stderr
        stream.write("WARNING " + msg + "\n")
        stream.flush()
    except Exception:
        pass


def _harden_uvicorn_logging() -> None:
    """Point uvicorn's console log handlers at the same stable stderr duplicate.

    uvicorn configures its own loggers (uvicorn / uvicorn.error / uvicorn.access)
    with StreamHandlers on the LIVE sys.stderr. During the model-load fd-2
    redirect window those writes raise WinError 6 and cascade into
    '--- Logging error ---' tracebacks. Redirecting the handlers to a stable fd-2
    duplicate makes uvicorn's own warnings/errors survive that window; this
    changes WHERE they are written and drops none of them. Resolves the stable
    stream early, while fd 2 is still clean at server startup. Best-effort and
    idempotent."""
    stable = _get_stable_stream()
    if stable is None:
        return
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "uvicorn.asgi"):
        for h in logging.getLogger(name).handlers:
            if (isinstance(h, logging.StreamHandler)
                    and not isinstance(h, logging.FileHandler)):
                try:
                    h.setStream(stable)
                except Exception:
                    pass
