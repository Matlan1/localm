# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a press of Ctrl+C does while the app window is up beside the server
(localm.plugins.gui.cli._CtrlC), and how Ctrl+C reaches it
(appface.route_window_interrupt, portmux.route_stop_signals)."""

from __future__ import annotations

import io
import os
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from rich.console import Console

from localm import appface, portmux
from localm.inference import http_server as hs
from localm.plugins.gui import cli


def _until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "never happened"
        time.sleep(0.01)


class _Server:
    """A server thread that ends when it is asked to stop."""

    def __init__(self, monkeypatch):
        self.asked = threading.Event()
        self.thread = threading.Thread(target=self.asked.wait, args=(10,), daemon=True)
        monkeypatch.setattr(portmux, "request_stop", self.asked.set)


class _Window:
    def __init__(self, monkeypatch, *names):
        self.names, self.failed, self.cancelled = list(names), 0, 0
        monkeypatch.setattr(appface, "saving_files", lambda: (list(self.names), self.failed))

        def cancel():
            self.cancelled += 1
            self.names.clear()

        monkeypatch.setattr(appface, "cancel_saving", cancel)


@pytest.fixture(autouse=True)
def _no_thread_outlives_its_test():
    yield
    for thread in threading.enumerate():
        if thread.name == "localm-ctrl-c":
            thread.join(5)
            assert not thread.is_alive(), "a Ctrl+C thread is still running"


@pytest.fixture
def said(monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr("localm.console.console", Console(file=out, width=400))
    monkeypatch.setattr(hs, "_stopping_announced", threading.Event())
    return out


def _ctrl_c(server, **kwargs):
    ends, now = [], [100.0]
    kwargs.setdefault("end_now", lambda: ends.append(True))
    handler = cli._CtrlC(server.thread, clock=lambda: now[0], **kwargs)
    return handler, ends, now


def test_with_nothing_being_saved_a_press_stops_the_server(monkeypatch, said):
    server = _Server(monkeypatch)
    _Window(monkeypatch)
    server.thread.start()
    handler, ends, _ = _ctrl_c(server)
    handler.press()
    server.thread.join(5)
    assert server.asked.is_set() and ends == []
    _until(lambda: "Stopping localm" in said.getvalue())


def test_a_press_before_the_server_has_started_is_not_lost(monkeypatch, said):
    server = _Server(monkeypatch)
    _Window(monkeypatch)
    handler, _, _ = _ctrl_c(server)
    handler.press()
    _until(server.asked.is_set)
    server.asked.clear()
    server.thread.start()
    server.thread.join(5)
    assert not server.thread.is_alive()


def test_a_later_press_while_stopping_ends_the_process_and_a_double_tap_does_not(
        monkeypatch, said):
    server = _Server(monkeypatch)
    _Window(monkeypatch)
    server.thread.start()
    handler, ends, now = _ctrl_c(server)
    handler.press()
    now[0] += 0.5
    handler.press()
    assert ends == []
    now[0] += 1.0
    handler.press()
    assert ends == [True]
    server.thread.join(5)


def test_a_file_being_saved_is_named_and_the_server_stops_once_it_is_saved(monkeypatch, said):
    server = _Server(monkeypatch)
    window = _Window(monkeypatch, "clip [final] ü.wav")
    server.thread.start()
    handler, ends, _ = _ctrl_c(server)
    handler.press()
    assert ("clip [final] ü.wav is still being saved. localm stops when it is saved. "
            "Press Ctrl+C again to quit anyway.") in said.getvalue()
    time.sleep(0.5)
    assert not server.asked.is_set()
    window.names.clear()
    server.thread.join(5)
    assert server.asked.is_set() and window.cancelled == 0 and ends == []


def test_a_double_tap_keeps_the_file_and_a_later_press_quits_anyway(monkeypatch, said):
    server = _Server(monkeypatch)
    window = _Window(monkeypatch, "a.png")
    server.thread.start()
    handler, ends, now = _ctrl_c(server)
    handler.press()
    now[0] += 0.5
    handler.press()
    time.sleep(0.4)
    assert window.cancelled == 0 and not server.asked.is_set()
    now[0] += 1.0
    handler.press()
    server.thread.join(5)
    assert window.cancelled == 1 and server.asked.is_set() and ends == []


def test_a_save_that_fails_keeps_localm_running(monkeypatch, said):
    server = _Server(monkeypatch)
    window = _Window(monkeypatch, "a.png")
    server.thread.start()
    handler, ends, _ = _ctrl_c(server)
    handler.press()
    window.failed = 1
    window.names.clear()
    _until(lambda: "A file could not be saved, so localm keeps running." in said.getvalue())
    time.sleep(0.4)
    assert not server.asked.is_set()
    handler.press()
    server.thread.join(5)
    assert server.asked.is_set() and ends == []


def test_several_files_are_all_named():
    assert cli.ctrl_c_saving_message(["a", "b"]) == (
        "a and b are still being saved. localm stops when they are saved. "
        "Press Ctrl+C again to quit anyway.")


def test_stopping_is_announced_once(said):
    hs._announce_stopping()
    hs._announce_stopping()
    assert said.getvalue().count("Stopping localm") == 1


_STEPS = (("marker", "localm.plugins.gui.cli._console_close_cleanup"),
          ("media", "localm.inference.http_server._end_private_media_runs"),
          ("jobs", "localm.jobmanager.terminate_children_for_exit"),
          ("comfy", "localm.media.comfy_client.stop_all_spawned_comfy"),
          ("held", "localm.media.held.discard_all"))


class _Left(BaseException):
    pass


def _forced_end(monkeypatch, done, **instead):
    for name, target in _STEPS:
        monkeypatch.setattr(target, instead.get(name, lambda name=name: done.append(name)))
    def leave(code):
        done.append(code)
        raise _Left

    monkeypatch.setattr("os._exit", leave)
    if sys.platform == "win32":
        monkeypatch.setattr("_winapi.ExitProcess", leave)
    with pytest.raises(_Left):
        cli._end_now()


def test_a_forced_end_runs_every_step_in_order_and_exits(monkeypatch):
    done: list = []
    _forced_end(monkeypatch, done)
    assert done == ["marker", "media", "jobs", "comfy", "held", 130]


def test_a_failing_step_leaves_the_others(monkeypatch):
    done: list = []

    def broken():
        raise ImportError("no such part")

    _forced_end(monkeypatch, done, marker=broken, jobs=broken)
    assert done == ["media", "comfy", "held", 130]


def test_a_hanging_step_does_not_hold_up_the_exit(monkeypatch):
    monkeypatch.setattr(cli, "_END_NOW_S", 1.5)
    monkeypatch.setattr(cli, "_END_NOW_STEP_S", 0.1)
    done, release = [], threading.Event()
    started = time.monotonic()
    try:
        _forced_end(monkeypatch, done, media=release.wait)
        assert time.monotonic() - started < 4.0
        assert done == ["marker", "jobs", "comfy", "held", 130]
    finally:
        release.set()


@pytest.mark.skipif(sys.platform != "win32", reason="the .NET runtime is Windows only")
def test_a_forced_end_does_not_wait_for_the_dotnet_runtime(tmp_path):
    pytest.importorskip("clr_loader")
    child = (
        "import time, clr\n"
        "import localm.inference.http_server, localm.jobmanager, localm.media.held\n"
        "import localm.media.comfy_client, localm.plugins.coder.background\n"
        "from localm.plugins.gui import cli\n"
        "print(time.time(), flush=True)\n"
        "cli._end_now()\n")
    done = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True,
                          env=dict(os.environ, LOCALM_HOME=str(tmp_path)),
                          creationflags=subprocess.CREATE_NO_WINDOW, timeout=120)
    ended = time.time()
    assert done.returncode == 130, done.stderr
    assert ended - float(done.stdout.split()[0]) < 1.5


def test_a_press_inside_a_press_does_not_hang(monkeypatch, said):
    server = _Server(monkeypatch)
    server.thread.start()
    handler, _, _ = _ctrl_c(server)

    def saving_files():
        monkeypatch.setattr(appface, "saving_files", lambda: ([], 0))
        handler.press()
        return [], 0

    monkeypatch.setattr(appface, "saving_files", saving_files)
    pressing = threading.Thread(target=handler.press, daemon=True)
    pressing.start()
    pressing.join(5)
    assert not pressing.is_alive()


# ------------------------------------------------- taking Ctrl+C from the library

def _backend(monkeypatch, tmp_path, platform, source):
    name = f"stand_in_backend_{platform}_{abs(hash(source))}"
    (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(appface.sys, "platform", platform)
    line = appface._WINDOW_INTERRUPT[platform][1]
    monkeypatch.setitem(appface._WINDOW_INTERRUPT, platform, (name, line))
    return name


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_the_backend_installs_the_given_handler(monkeypatch, tmp_path, platform):
    name = _backend(monkeypatch, tmp_path, platform,
                    "def _sigint_handler(signum, frame):\n    pass\n\n"
                    "def create_window():\n    signal.signal(signal.SIGINT, _sigint_handler)\n")
    assert appface.route_window_interrupt(portmux.ignore_interrupt) == ""
    assert sys.modules[name]._sigint_handler is portmux.ignore_interrupt


def test_the_macos_backend_installs_nothing(monkeypatch, tmp_path):
    name = _backend(monkeypatch, tmp_path, "darwin",
                    "class AppHelper:\n    @staticmethod\n    def installMachInterrupt():\n"
                    "        raise AssertionError('installed')\n\n"
                    "def show():\n    AppHelper.installMachInterrupt()\n")
    assert appface.route_window_interrupt(portmux.ignore_interrupt) == ""
    sys.modules[name].AppHelper.installMachInterrupt()


@pytest.mark.parametrize("source", [
    "def create_window():\n    signal.signal(signal.SIGINT, _sigint_handler)\n",
    "def _sigint_handler(signum, frame):\n    pass\n",
])
def test_a_backend_that_looks_different_is_left_alone(monkeypatch, tmp_path, source):
    name = _backend(monkeypatch, tmp_path, "linux", source)
    before = getattr(__import__(name), "_sigint_handler", None)
    assert appface.route_window_interrupt(portmux.ignore_interrupt) != ""
    assert getattr(sys.modules[name], "_sigint_handler", None) is before


def test_the_installed_pywebview_has_the_names_localm_replaces():
    pytest.importorskip("webview")
    import importlib.util
    from pathlib import Path

    platforms = Path(importlib.util.find_spec("webview").origin).parent / "platforms"
    for platform, (module, line) in appface._WINDOW_INTERRUPT.items():
        source = (platforms / f"{module.rsplit('.', 1)[1]}.py").read_text(encoding="utf-8")
        assert line in source, (platform, line)
        if platform != "darwin":
            assert "def _sigint_handler(signum, frame):" in source, platform


# --------------------------------------------------- the signal reaching the handler

@pytest.fixture
def _default_sigint():
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


def test_ctrl_c_is_delivered_while_the_main_thread_waits(_default_sigint):
    pressed = []

    def press():
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)
        _until(lambda: len(pressed) == 2)

    with portmux.route_stop_signals((), serving_elsewhere=True,
                                    on_interrupt=lambda: pressed.append(
                                        threading.current_thread().name)):
        worker = threading.Thread(target=press)
        worker.start()
        worker.join(10)
    assert pressed == ["localm-stop-signals"] * 2
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_an_ignored_ctrl_c_stays_ignored(_default_sigint):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with portmux.route_stop_signals((), serving_elsewhere=True, on_interrupt=lambda: None):
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN


def test_a_press_after_the_server_has_ended_goes_to_the_same_handler(monkeypatch, _default_sigint):
    pressed, stopped = [], threading.Event()
    stopped.set()
    monkeypatch.setattr(appface, "run_native_window", lambda *a, **k: True)
    monkeypatch.setattr(appface, "route_window_interrupt", lambda handler: "")
    monkeypatch.setattr(cli._CtrlC, "press", lambda self: pressed.append(True))

    cli._serve_beside_native_window(
        lambda: None, SimpleNamespace(self_host="127.0.0.1", port=1), "http://127.0.0.1:1/",
        on_quit=lambda: None, server_stopped=stopped)

    try:
        signal.raise_signal(signal.SIGINT)
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C raised while the process was exiting")
    assert pressed == [True]
