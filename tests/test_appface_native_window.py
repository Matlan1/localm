# SPDX-License-Identifier: AGPL-3.0-or-later
"""appface.native_window_available / run_native_window: `localm gui` prefers a
native OS webview window over a browser tab when the optional
`localm[desktop]` extra (pywebview) is installed, falling back to
webbrowser.open otherwise.

run_native_window must NEVER raise, and must report False (triggering the
fallback) whenever a real, loaded window cannot be confirmed - not merely
whenever pywebview is absent. It also MUST run on the caller's own thread and
block until every window closes, which is pywebview's own hard requirement
(webview/__init__.py: "pywebview must be run on a main thread."), so gui/cli.py
inverts which thread runs the server specifically so this function can be handed
the process's real main thread. That inversion (want_native / _serve in
gui/cli.py) is verified by actually launching `localm gui`, not by a unit test
here - mocking hs.run_advertised plus real threading plus the socket-poll loop
would not meaningfully increase confidence over running it for real.

The pytest-guard tests use monkeypatch.delitem(sys.modules, "pytest", ...) to
lift start_app_face's own "never spin up real UI inside the suite" guard for
exactly one call. Nothing in run_native_window itself imports pytest, and every
faked "webview" module below is a plain MagicMock, never a real window.
"""

import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from localm import appface
from localm.plugins.gui import cli as guicli


def test_native_window_available_false_under_pytest_guard():
    fake = MagicMock()
    sys.modules["webview"] = fake
    try:
        assert appface.native_window_available() is False
    finally:
        del sys.modules["webview"]


def test_native_window_available_false_when_not_installed(monkeypatch):
    """Forces the not-installed branch via sys.modules regardless of whether
    pywebview happens to be installed in this venv - the standard idiom for
    making `import webview` raise ImportError without touching sys.path."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    monkeypatch.setitem(sys.modules, "webview", None)
    assert appface.native_window_available() is False


def test_native_window_available_uses_config_pys_own_default_for_a_missing_key(
        monkeypatch):
    """A config dict missing the key entirely (an older config written before
    the key existed) must resolve the same as config.py's OWN default, not a
    second hardcoded copy of that value in appface - the two silently drifting
    apart is how a default change fails to take effect where it matters."""
    from localm.config import DEFAULT_CONFIG
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    monkeypatch.setitem(sys.modules, "webview", MagicMock())
    monkeypatch.setattr("localm.config.load_config", lambda: {})

    expected = DEFAULT_CONFIG["desktop_window_mode"] != "browser"
    assert appface.native_window_available() is expected


def test_native_window_available_true_when_importable(monkeypatch):
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    monkeypatch.setitem(sys.modules, "webview", MagicMock())
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})
    assert appface.native_window_available() is True


def test_native_window_available_false_when_mode_is_browser(monkeypatch):
    """The explicit opt-out: even with pywebview genuinely importable, the
    user's desktop_window_mode="browser" preference must win."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    monkeypatch.setitem(sys.modules, "webview", MagicMock())
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "browser"})
    assert appface.native_window_available() is False


def test_native_window_allowed_defaults_true_when_config_read_fails(monkeypatch):
    """A config problem must never silently disable a feature the user did
    not ask to disable - same posture as the quit_on_close read."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    monkeypatch.setitem(sys.modules, "webview", MagicMock())

    def _boom():
        raise RuntimeError("disk on fire")

    monkeypatch.setattr("localm.config.load_config", _boom)
    assert appface.native_window_available() is True


def test_run_native_window_returns_false_when_mode_is_browser(monkeypatch):
    """Covers the attach-path call site directly: it calls run_native_window
    without ever going through native_window_available(), so the preference
    check has to live here too, not only in the other function."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake = MagicMock()
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "browser"})

    assert appface.run_native_window("http://127.0.0.1:8642/") is False
    fake.create_window.assert_not_called()


def test_run_native_window_returns_false_under_pytest_guard_even_if_webview_would_succeed():
    fake = MagicMock()
    sys.modules["webview"] = fake
    try:
        assert appface.run_native_window("http://127.0.0.1:8642/") is False
        fake.create_window.assert_not_called()
    finally:
        del sys.modules["webview"]


def test_run_native_window_returns_false_when_pywebview_not_installed(monkeypatch):
    """Forces the not-installed branch via sys.modules regardless of whether
    pywebview happens to be installed in this venv - without this, an
    installed pywebview would make this open a REAL native window and block
    inside webview.start() for the window's lifetime."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    monkeypatch.setitem(sys.modules, "webview", None)
    assert appface.run_native_window("http://127.0.0.1:8642/") is False


class _ClosingEvent:
    """Fake for window.events.closing: captures whatever handler
    run_native_window registers via `+=` so a test can invoke it directly, the
    same shape the real pywebview Event class supports (``__iadd__`` appends to a
    callback list)."""

    def __init__(self):
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self


class _FakeLoaded:
    """window.events.loaded: wait(timeout) returns at once when the event is set
    and otherwise blocks for at most min(timeout, 0.05) seconds, setting
    *timed_out* when it gives up."""

    def __init__(self, is_set):
        self._event = threading.Event()
        if is_set:
            self._event.set()
        self.timed_out = threading.Event()
        self.wait = MagicMock(side_effect=self._wait)

    def _wait(self, timeout=None):
        if self._event.wait(None if timeout is None else min(timeout, 0.05)):
            return True
        self.timed_out.set()
        return False

    def set(self):
        self._event.set()


def _join_confirmation_helper():
    """Wait for run_native_window's confirmation helper thread to finish."""
    for t in threading.enumerate():
        if t.name == "localm-webview-confirm":
            t.join(5.0)
            assert not t.is_alive(), "the confirmation helper outlived the window loop"


@pytest.fixture(autouse=True)
def _no_helper_outlives_its_test(monkeypatch):
    """Wait for the confirmation helper before *monkeypatch* is undone."""
    yield
    _join_confirmation_helper()


def _fake_webview(*, loaded=True, create_raises=False, start_sleep=0.2):
    """A fake `webview` module. `start`'s side_effect sleeps briefly before
    returning - the REAL webview.start() blocks for the whole window
    lifetime, which is what gives run_native_window's watcher thread (reading
    window.events.loaded from a separate thread, since the calling thread is
    busy inside the blocking start() call) time to run. A mock that returns
    instantly would race that thread the wrong way and make the "loaded"
    case flaky for a reason that has nothing to do with the code under test."""
    fake = MagicMock()
    window = SimpleNamespace(
        events=SimpleNamespace(loaded=_FakeLoaded(loaded), closing=_ClosingEvent()),
        hide=MagicMock(), destroy=MagicMock(), show=MagicMock())
    if create_raises:
        fake.create_window.side_effect = RuntimeError("boom")
    else:
        fake.create_window.return_value = window
    fake.start.side_effect = lambda *a, **k: time.sleep(start_sleep)
    return fake, window


def test_run_native_window_returns_true_when_the_window_actually_loads(monkeypatch):
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, window = _fake_webview(loaded=True)
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})

    assert appface.run_native_window("http://127.0.0.1:8642/") is True
    fake.create_window.assert_called_once()
    fake.start.assert_called_once()
    window.events.loaded.wait.assert_called_once()
    # window.show() calls the real .Activate() to take OS foreground focus, and
    # must fire once the page loads rather than be silently swallowed.
    window.show.assert_called_once()


def test_run_native_window_enables_text_selection(monkeypatch):
    """pywebview's text_select defaults to False, which injects
    body{user-select:none} CSS on every navigation - selecting or copying text
    in the native window depends on this being passed explicitly."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, _ = _fake_webview(loaded=True)
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})

    assert appface.run_native_window("http://127.0.0.1:8642/") is True
    fake.create_window.assert_called_once()
    assert fake.create_window.call_args.kwargs.get("text_select") is True


def test_run_native_window_forces_qt_backend_on_linux(monkeypatch):
    """pywebview's default Linux order tries GTK first (webview/guilib.py), which
    this project never installs (see pyproject.toml's desktop extra) - forcing
    gui="qt" skips a guaranteed GTK-import failure and goes straight to the
    backend the extra installs there."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, _ = _fake_webview(loaded=True)
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr(appface.sys, "platform", "linux")
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})

    assert appface.run_native_window("http://127.0.0.1:8642/") is True
    fake.start.assert_called_once()
    assert fake.start.call_args.kwargs.get("gui") == "qt"


def test_run_native_window_does_not_force_gui_on_windows(monkeypatch):
    """Windows keeps pywebview's own default (WinForms) - forcing anything
    here would be solving a problem this platform does not have."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, _ = _fake_webview(loaded=True)
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr(appface.sys, "platform", "win32")
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})

    assert appface.run_native_window("http://127.0.0.1:8642/") is True
    fake.start.assert_called_once()
    assert "gui" not in fake.start.call_args.kwargs


def test_run_native_window_returns_false_when_the_window_never_reports_loaded(monkeypatch):
    """Fires-control for the success test above: a window pywebview happily
    "creates" and "starts" but that never actually finishes loading
    (events.loaded.wait times out - e.g. WebView2 present but broken) must
    fall back, not be reported as a success just because start() ran."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, _ = _fake_webview(loaded=False)
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})

    assert appface.run_native_window("http://127.0.0.1:8642/") is False
    # Confirm this returned False because loaded.wait timed out, not because
    # the preference gate blocked it before create_window/start ever ran -
    # the same shape as this file's other opt-in-mode tests must guard against.
    fake.create_window.assert_called_once()
    fake.start.assert_called_once()


@pytest.mark.parametrize("hide_on_close", [True, False])
def test_run_native_window_returns_true_for_a_page_that_loads_after_the_confirmation_wait(
        monkeypatch, hide_on_close):
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, window = _fake_webview(loaded=False)
    seen = {}

    def start(*a, **k):
        seen["timed_out"] = window.events.loaded.timed_out.wait(5.0)
        window.events.loaded.set()
    fake.start.side_effect = start
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})

    result = appface.run_native_window("http://127.0.0.1:8642/",
                                       hide_on_close=hide_on_close)

    assert seen["timed_out"], "the confirmation wait never ran out before the page loaded"
    assert result is True


def test_a_page_that_loads_late_still_gets_its_setup_and_foreground(monkeypatch):
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, window = _fake_webview(loaded=False)
    shown = threading.Event()
    window.show.side_effect = shown.set
    bound = []
    monkeypatch.setattr(appface, "_enable_clipboard_bindings",
                        lambda w: bound.append(w) or "")
    seen = {}

    def start(*a, **k):
        window.events.loaded.timed_out.wait(5.0)
        window.events.loaded.set()
        seen["shown"] = shown.wait(2.0)
    fake.start.side_effect = start
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})

    appface.run_native_window("http://127.0.0.1:8642/")
    _join_confirmation_helper()

    assert seen["shown"], "the window was never brought to the foreground"
    assert bound == [window]
    window.show.assert_called_once()


def test_a_window_closed_to_the_tray_is_not_shown_again_by_a_late_load(monkeypatch):
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, window = _fake_webview(loaded=False)
    bound = threading.Event()
    monkeypatch.setattr(appface, "_enable_clipboard_bindings",
                        lambda w: bound.set() or "")
    seen = {}

    def start(*a, **k):
        window.events.loaded.timed_out.wait(5.0)
        window.events.closing.handlers[0]()
        window.events.loaded.set()
        seen["bound"] = bound.wait(2.0)
    fake.start.side_effect = start
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto",
                                 "desktop_window_quit_on_close": False})

    appface.run_native_window("http://127.0.0.1:8642/")
    _join_confirmation_helper()

    assert seen["bound"], "the copy and paste setup never ran"
    window.hide.assert_called_once()
    window.show.assert_not_called()


def test_the_confirmation_helper_ends_with_the_window_loop(monkeypatch):
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, _ = _fake_webview(loaded=False)
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})

    assert appface.run_native_window("http://127.0.0.1:8642/") is False
    _join_confirmation_helper()


def test_a_stop_seen_before_the_window_loop_ends_the_confirmation_helper(monkeypatch):
    fake = _native_window_ready(monkeypatch)
    window = MagicMock()
    window.events.loaded = _FakeLoaded(False)
    stopped = threading.Event()

    def create_window(*a, **k):
        stopped.set()
        return window
    fake.create_window.side_effect = create_window

    assert appface.run_native_window("http://127.0.0.1:8642/",
                                     server_stopped=stopped) is True
    _join_confirmation_helper()


def test_run_native_window_hides_and_vetoes_close_when_quit_setting_is_off(monkeypatch):
    """Default behavior (config key desktop_window_quit_on_close = False):
    the window's own close button hides it and vetoes the real close,
    matching how closing a browser tab has always left the server running."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, window = _fake_webview(loaded=True, start_sleep=0.05)
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto",
                                "desktop_window_quit_on_close": False})

    appface.run_native_window("http://127.0.0.1:8642/")

    assert len(window.events.closing.handlers) == 1
    result = window.events.closing.handlers[0]()
    assert result is False, "must veto the close (hide instead)"
    window.hide.assert_called_once()


def test_run_native_window_allows_close_and_calls_on_quit_when_setting_is_on(monkeypatch):
    """The opt-in preference: closing the window quits the app for real and
    triggers on_quit (the same callable the tray's Stop button uses)."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, window = _fake_webview(loaded=True, start_sleep=0.05)
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto",
                                "desktop_window_quit_on_close": True})
    quit_called = threading.Event()

    appface.run_native_window("http://127.0.0.1:8642/", on_quit=quit_called.set)

    result = window.events.closing.handlers[0]()
    assert result is True, "must allow the real close"
    assert quit_called.wait(timeout=2.0), "on_quit should have been called"
    window.hide.assert_not_called()


def test_run_native_window_hide_on_close_false_closes_without_hiding(monkeypatch):
    """The attach-path shape: this process owns no server to keep alive, so
    its window just closes - no hide, no config lookup, no on_quit."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, window = _fake_webview(loaded=True, start_sleep=0.05)
    monkeypatch.setitem(sys.modules, "webview", fake)

    quit_called = threading.Event()
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})
    appface.run_native_window("http://127.0.0.1:8642/", hide_on_close=False,
                              on_quit=quit_called.set)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: pytest.fail("the close must not read the config"))

    [handler] = window.events.closing.handlers
    assert handler() is True
    window.hide.assert_not_called()
    assert not quit_called.wait(timeout=0.2)


def test_run_native_window_returns_false_and_never_raises_when_create_window_fails(monkeypatch):
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, _ = _fake_webview(create_raises=True)
    monkeypatch.setitem(sys.modules, "webview", fake)

    assert appface.run_native_window("http://127.0.0.1:8642/") is False


def test_run_native_window_returns_false_and_never_raises_when_start_fails(monkeypatch):
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, _ = _fake_webview(loaded=False)
    fake.start.side_effect = RuntimeError("boom")
    monkeypatch.setitem(sys.modules, "webview", fake)

    assert appface.run_native_window("http://127.0.0.1:8642/") is False


def test_show_native_window_returns_false_when_no_window_active():
    assert appface._native_window is None, "no run_native_window call should be active here"
    assert appface.show_native_window() is False


def test_close_native_window_is_a_noop_when_no_window_active():
    assert appface._native_window is None
    appface.close_native_window()   # must not raise


def test_show_and_close_native_window_reach_the_active_window(monkeypatch):
    """show_native_window/close_native_window are called from a DIFFERENT
    thread than run_native_window's own caller (the tray/status thread vs.
    whichever thread is blocked inside webview.start()) - drive that for
    real with a controllable fake start() instead of a fixed sleep, so the
    test is deterministic about the window still being "active" when they
    fire, not racing a magic timeout."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    # loaded=False keeps the window.show() call count unambiguous: the automatic
    # foreground-focus call never fires, so the only show() call is this test's.
    fake, window = _fake_webview(loaded=False)
    release_start = threading.Event()
    fake.start.side_effect = lambda *a, **k: release_start.wait(timeout=5.0)
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto",
                                "desktop_window_quit_on_close": False})

    runner = threading.Thread(
        target=appface.run_native_window, args=("http://127.0.0.1:8642/",))
    runner.start()
    try:
        deadline = time.monotonic() + 2.0
        while appface._native_window is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert appface._native_window is window, "window should be the active one"

        assert appface.show_native_window() is True
        window.show.assert_called_once()

        appface.close_native_window()
        window.destroy.assert_called_once()
    finally:
        release_start.set()
        runner.join(timeout=5.0)


# --------------------------------------------------------------------------- #
#  gui/cli.py wiring: the attach-to-existing-instance path                    #
# --------------------------------------------------------------------------- #

@pytest.fixture
def running(monkeypatch):
    """Pretend a full-mode localm is already serving this directory."""
    entry = {
        "pid": 26164, "port": 8793, "host": "127.0.0.1", "scheme": "http",
        "mode": "full", "token": "tok", "root_dir": "/proj",
    }
    monkeypatch.setattr("localm.winconsole.disable_quickedit", lambda: None)
    monkeypatch.setattr("localm.instances.resolve_root_dir", lambda *a, **k: "/proj")
    monkeypatch.setattr("localm.instances.find_attachable", lambda *a, **k: entry)
    monkeypatch.setattr("localm.inference.http_engine.remote_model_status",
                        lambda *a, **k: ("unknown", None))
    return entry


def test_gui_attach_prefers_native_window_and_skips_the_browser(running, monkeypatch):
    calls = {"native": [], "browser": []}
    monkeypatch.setattr(
        "localm.appface.run_native_window",
        lambda url, *a, **k: (calls["native"].append(url), True)[1])
    monkeypatch.setattr(
        "webbrowser.open", lambda url, *a, **k: calls["browser"].append(url))

    result = CliRunner().invoke(guicli.main, [])   # no --no-browser: exercise the open step

    assert result.exit_code == 0, result.output
    assert calls["native"], "the native window should have been tried"
    assert not calls["browser"], "must not ALSO open a browser tab once native succeeded"


def test_gui_attach_falls_back_to_the_browser_when_native_unavailable(running, monkeypatch):
    calls = {"browser": []}
    monkeypatch.setattr("localm.appface.run_native_window", lambda url, *a, **k: False)
    monkeypatch.setattr(
        "webbrowser.open", lambda url, *a, **k: calls["browser"].append(url))

    result = CliRunner().invoke(guicli.main, [])

    assert result.exit_code == 0, result.output
    assert calls["browser"], "must fall back to the browser when no native window opened"


def test_gui_attach_no_browser_flag_skips_both(running, monkeypatch):
    calls = {"native": [], "browser": []}
    monkeypatch.setattr(
        "localm.appface.run_native_window",
        lambda url, *a, **k: (calls["native"].append(url), True)[1])
    monkeypatch.setattr(
        "webbrowser.open", lambda url, *a, **k: calls["browser"].append(url))

    result = CliRunner().invoke(guicli.main, ["--no-browser"])

    assert result.exit_code == 0, result.output
    assert not calls["native"]
    assert not calls["browser"]


def _native_window_ready(monkeypatch):
    """Lift the pytest guard and the preference check, with a fake webview."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake = MagicMock()
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr(appface, "_native_window_allowed_by_preference", lambda: True)
    return fake


def test_a_server_that_stopped_before_the_window_opens_gets_no_window(monkeypatch):
    fake = _native_window_ready(monkeypatch)
    stopped = threading.Event()
    stopped.set()

    assert appface.run_native_window("http://127.0.0.1:8642/",
                                     server_stopped=stopped) is True

    fake.create_window.assert_not_called()
    fake.start.assert_not_called()
    assert appface._native_window is None


def test_a_stop_during_window_creation_opens_no_window(monkeypatch):
    """The server thread can finish between the first check and the window
    becoming findable by close_native_window(); the window loop must then not
    start, or nothing would ever close it."""
    fake = _native_window_ready(monkeypatch)
    stopped = threading.Event()

    def create_window(*a, **k):
        stopped.set()
        appface.close_native_window()
        return MagicMock()
    fake.create_window.side_effect = create_window

    assert appface.run_native_window("http://127.0.0.1:8642/",
                                     server_stopped=stopped) is True

    fake.start.assert_not_called()
    assert appface._native_window is None


def test_a_running_server_still_gets_its_window(monkeypatch):
    fake = _native_window_ready(monkeypatch)
    window = MagicMock()
    fake.create_window.return_value = window
    window.events.loaded.wait.return_value = False

    appface.run_native_window("http://127.0.0.1:8642/",
                              server_stopped=threading.Event())

    fake.start.assert_called_once()
    assert appface._native_window is None


class _ShownWaitingWindow:
    """A stand-in window whose destroy() waits for the window loop to show it,
    as pywebview's Window.destroy does, and fails when it never is."""

    def __init__(self):
        self.events = MagicMock()
        self.events.shown = threading.Event()
        self.events.loaded.wait.return_value = False
        self.destroy_calls = 0

    def destroy(self):
        self.destroy_calls += 1
        if not self.events.shown.wait(2.0):
            raise RuntimeError("Main window failed to start")


class _StopOnSecondCheck(threading.Event):
    """A server_stopped event that, on its second is_set() check, lets a racing
    server thread signal the stop and close the window before answering."""

    def __init__(self):
        super().__init__()
        self.checks = 0
        self.closed = False
        self._stop_signalled = threading.Event()
        self._racer = None

    def _race(self):
        self.set()
        self._stop_signalled.set()
        appface.close_native_window()
        self.closed = True

    def is_set(self):
        self.checks += 1
        if self.checks == 2:
            self._racer = threading.Thread(target=self._race)
            self._racer.start()
            self._stop_signalled.wait(5)
        return super().is_set()


def test_a_stop_racing_the_window_publish_neither_hangs_nor_stalls(monkeypatch):
    """The server thread signals the stop and calls close_native_window() while
    the main thread is between creating the window and starting its loop. The
    window must not open, and the close must not sit in destroy() waiting for a
    window that will never be shown."""
    fake = _native_window_ready(monkeypatch)
    window = _ShownWaitingWindow()
    fake.create_window.return_value = window
    stopped = _StopOnSecondCheck()

    result = appface.run_native_window("http://127.0.0.1:8642/",
                                       server_stopped=stopped)
    stopped._racer.join(10)

    assert stopped.closed
    assert window.destroy_calls == 0, (
        "close_native_window() called destroy() on a window whose loop never started")
    assert result is True
    fake.start.assert_not_called()
    assert appface._native_window is None


def test_start_app_face_creates_no_status_window_when_told_not_to(monkeypatch):
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    window = MagicMock()
    window.start.return_value = True
    monkeypatch.setattr(appface, "_StatusWindow", lambda **kw: window)
    tray = MagicMock()
    tray.start.return_value = False
    monkeypatch.setattr(appface, "_WinTray", lambda **kw: tray, raising=False)
    monkeypatch.setattr(appface.sys, "platform", "win32")
    assert appface.start_app_face(url="http://127.0.0.1:1/",
                                  show_window=False) is None
    window.start.assert_not_called()


class _FakeQtProfile:
    """The part of pywebview's QWebEngineProfile that the app window relies on."""

    def __init__(self, name=None):
        self.name = name
        self.cache_path = None
        self.storage_path = None

    def setCachePath(self, path):
        self.cache_path = path

    def setPersistentStoragePath(self, path):
        self.storage_path = path


def _fake_qt_backend(monkeypatch):
    """Install a stand-in for webview.platforms.qt and return it."""
    qt = SimpleNamespace(QWebEngineProfile=_FakeQtProfile)
    monkeypatch.setitem(sys.modules, "webview.platforms", SimpleNamespace(qt=qt))
    monkeypatch.setitem(sys.modules, "webview.platforms.qt", qt)
    return qt


def _start_kwargs(monkeypatch, platform, qt=None):
    """The keyword arguments run_native_window hands webview.start on *platform*."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, _ = _fake_webview(loaded=True)
    monkeypatch.setitem(sys.modules, "webview", fake)
    if qt is not None:
        fake.platforms = SimpleNamespace(qt=qt)
    monkeypatch.setattr(appface.sys, "platform", platform)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})
    assert appface.run_native_window("http://127.0.0.1:8642/") is True
    fake.start.assert_called_once()
    return fake.start.call_args.kwargs


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_the_app_window_keeps_its_profile_inside_the_data_folder(monkeypatch, platform):
    from localm.config import home_dir
    kwargs = _start_kwargs(monkeypatch, platform, _fake_qt_backend(monkeypatch))

    assert kwargs.get("storage_path") == str(home_dir() / "app-window")
    assert (home_dir() / "app-window").is_dir()
    assert kwargs["private_mode"] is False


def test_the_macos_window_keeps_pywebviews_own_store_and_creates_no_profile_folder(
        monkeypatch):
    """pywebview's macOS backend has no storage path option and its private mode
    only wipes at the next window creation, so the window is left as it was."""
    from localm.config import home_dir
    kwargs = _start_kwargs(monkeypatch, "darwin")

    assert "storage_path" not in kwargs
    assert kwargs["private_mode"] is False
    assert not (home_dir() / "app-window").exists()


def test_an_uncreatable_profile_folder_runs_the_window_private_and_says_so(
        monkeypatch, caplog):
    """A file where the profile folder belongs makes the real mkdir fail. The
    window must still open, keep nothing, and must not fall back to pywebview's
    shared profile outside the data folder."""
    from localm.config import home_dir
    home_dir().mkdir(parents=True, exist_ok=True)
    (home_dir() / "app-window").write_text("not a folder", encoding="utf-8")

    with caplog.at_level("WARNING", logger="localm"):
        kwargs = _start_kwargs(monkeypatch, "win32")

    assert "storage_path" not in kwargs
    assert kwargs["private_mode"] is True
    assert any("app-window" in r.getMessage() and r.levelname == "WARNING"
               for r in caplog.records), [r.getMessage() for r in caplog.records]


def test_the_qt_web_cache_and_storage_stay_inside_the_data_folder(monkeypatch):
    """pywebview's Qt backend builds its own profile, keeps the HTTP cache in the
    user's cache folder, and points the storage at its shared folder; every
    profile it builds afterwards must use the app-window folder for both."""
    from localm.config import home_dir
    qt = _fake_qt_backend(monkeypatch)
    _start_kwargs(monkeypatch, "linux", qt)
    profile_dir = str(home_dir() / "app-window")

    profile = qt.QWebEngineProfile("pywebview")
    profile.setPersistentStoragePath("shared-pywebview-folder")

    assert profile.name == "pywebview"
    assert profile.cache_path == str(Path(profile_dir) / "cache")
    assert profile.storage_path == profile_dir


def test_confining_the_qt_profile_twice_wraps_it_once(monkeypatch):
    qt = _fake_qt_backend(monkeypatch)
    _start_kwargs(monkeypatch, "linux", qt)
    confined = qt.QWebEngineProfile
    _start_kwargs(monkeypatch, "linux", qt)

    assert qt.QWebEngineProfile is confined


def test_a_qt_backend_that_cannot_be_confined_runs_the_window_private_and_says_so(
        monkeypatch, caplog):
    """No webview.platforms.qt to wrap: the web cache would land outside the
    data folder, so the window keeps nothing instead."""
    monkeypatch.setitem(sys.modules, "webview.platforms.qt", None)
    with caplog.at_level("WARNING", logger="localm"):
        kwargs = _start_kwargs(monkeypatch, "linux")

    assert "storage_path" not in kwargs
    assert kwargs["private_mode"] is True
    assert any("app-window" in r.getMessage() and r.levelname == "WARNING"
               for r in caplog.records), [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize("path, expected", [
    (r"\\server\share\localm\app-window", True),
    (r"D:\localm\app-window", False),
])
def test_a_unc_path_is_a_network_path_and_a_local_drive_is_not(monkeypatch, path, expected):
    monkeypatch.setattr(appface.sys, "platform", "win32")
    monkeypatch.setattr("ctypes.windll",
                        SimpleNamespace(kernel32=SimpleNamespace(
                            GetDriveTypeW=lambda root: 3)), raising=False)

    assert appface._is_network_path(path) is expected


def test_a_mapped_network_drive_is_a_network_path(monkeypatch):
    monkeypatch.setattr(appface.sys, "platform", "win32")
    seen = []
    monkeypatch.setattr("ctypes.windll",
                        SimpleNamespace(kernel32=SimpleNamespace(
                            GetDriveTypeW=lambda root: seen.append(root) or 4)),
                        raising=False)

    assert appface._is_network_path(r"Z:\localm\app-window") is True
    assert seen == ["Z:\\"]


def test_a_data_folder_on_a_network_drive_runs_the_window_private_and_says_so(
        monkeypatch, caplog):
    """WebView2 does not support a profile on a network drive, and a window that
    fails to initialise there stays blank with no browser fallback."""
    monkeypatch.setattr(appface, "_is_network_path", lambda path: True)
    from localm.config import home_dir
    with caplog.at_level("WARNING", logger="localm"):
        kwargs = _start_kwargs(monkeypatch, "win32")

    assert "storage_path" not in kwargs
    assert kwargs["private_mode"] is True
    assert not (home_dir() / "app-window").exists()
    assert any("app-window" in r.getMessage() and r.levelname == "WARNING"
               for r in caplog.records), [r.getMessage() for r in caplog.records]


def test_the_profile_is_set_up_before_the_window_is_published(monkeypatch):
    """A stop signalled while the profile is being set up (importing the Qt
    backend takes seconds) must find no published window to destroy."""
    seen = []
    real = appface._window_start_kwargs

    def spy():
        seen.append(appface._native_window)
        return real()

    monkeypatch.setattr(appface, "_window_start_kwargs", spy)
    _start_kwargs(monkeypatch, "win32")

    assert seen == [None]


def test_the_app_window_allows_downloads_before_the_loop_starts(monkeypatch):
    """pywebview cancels every download in its window unless ALLOW_DOWNLOADS is
    set, which made the chat export button (and every other <a download>) do
    nothing. The value is read inside start() because that is when the window
    can begin a download."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, _window = _fake_webview(loaded=True)
    fake.settings = {"ALLOW_DOWNLOADS": False}
    seen = {}
    fake.start.side_effect = lambda *a, **k: (
        seen.update(allow=fake.settings["ALLOW_DOWNLOADS"]), time.sleep(0.2))
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})

    assert appface.run_native_window("http://127.0.0.1:8642/") is True
    assert seen == {"allow": True}


def test_a_pywebview_without_the_download_setting_still_opens_the_window(
        monkeypatch, caplog):
    """An older pywebview has no such setting: the window must still open, and
    the missing setting is logged rather than hidden."""
    import logging
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, _window = _fake_webview(loaded=True)
    class _NoNewKeys(dict):
        """pywebview's ImmutableDict: an unknown key is refused."""

        def __setitem__(self, key, value):
            if key not in self:
                raise KeyError(key)
            super().__setitem__(key, value)

    fake.settings = _NoNewKeys()
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})

    with caplog.at_level(logging.WARNING, logger="localm"):
        assert appface.run_native_window("http://127.0.0.1:8642/") is True
    assert any("downloads could not be enabled" in r.getMessage() for r in caplog.records
               if r.levelno >= logging.WARNING)


def test_the_installed_pywebview_accepts_the_download_setting_we_set():
    """The real artefact, not a fake: the key must exist in the installed
    pywebview's settings or setting it would be refused."""
    webview = pytest.importorskip("webview")
    assert "ALLOW_DOWNLOADS" in webview.settings


def test_a_window_run_registers_the_heap_freeze_for_the_exit(monkeypatch):
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake, window = _fake_webview(loaded=True)
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})
    registered: list = []
    monkeypatch.setattr(appface.atexit, "register", registered.append)

    assert appface.run_native_window("http://127.0.0.1:8642/") is True
    assert registered == [appface._freeze_heap_for_exit]


@pytest.mark.parametrize("loaded, expected", [(True, ["collect", "freeze"]), (False, [])])
def test_the_heap_is_frozen_only_with_pythonnet_loaded(monkeypatch, loaded, expected):
    done: list = []
    if loaded:
        monkeypatch.setitem(sys.modules, "pythonnet", SimpleNamespace())
    else:
        monkeypatch.delitem(sys.modules, "pythonnet", raising=False)
    monkeypatch.setattr(appface, "gc", SimpleNamespace(
        collect=lambda: done.append("collect"), freeze=lambda: done.append("freeze")))

    appface._freeze_heap_for_exit()

    assert done == expected


_PYTHONNET_EXIT = """
import atexit, gc, sys
sys.path.insert(0, sys.argv[1])
seen, at_start = [], gc.get_freeze_count()
atexit.register(lambda: print("full %d unfrozen %d" % (
    len(seen), sum(1 for frozen in seen if frozen <= at_start)), flush=True))
import clr
from localm import appface
gc.callbacks.append(lambda phase, info: phase == "start" and info["generation"] == 2
                    and seen.append(gc.get_freeze_count()))
atexit.register(appface._freeze_heap_for_exit)
"""


@pytest.mark.skipif(sys.platform != "win32", reason="pythonnet is the Windows window's")
def test_pythonnets_exit_collections_leave_the_frozen_heap_alone():
    pytest.importorskip("pythonnet")
    root = str(Path(__file__).resolve().parents[1])

    done = subprocess.run([sys.executable, "-c", _PYTHONNET_EXIT, root], capture_output=True,
                          text=True, timeout=120, creationflags=0x08000000)

    assert done.returncode == 0, done.stderr[-2000:]
    full, unfrozen = (int(part) for part in done.stdout.split()[1::2])
    assert full > 10, done.stdout
    # The one collection before the freeze.
    assert unfrozen == 1, done.stdout
