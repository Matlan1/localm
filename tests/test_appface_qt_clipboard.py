# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Linux app window must answer every permission request its page raises.

pywebview's Qt backend answers with bare ints, PyQt6 rejects them with a
TypeError inside the slot, and the request stays pending: the first
navigator.clipboard call never settles and the copy buttons do nothing. The
stand-ins below reject anything but a PermissionPolicy member the way PyQt6
does. The behaviour was measured in a real pywebview 6.2.1 Qt window on Linux
with real clicks; these tests pin the decision table and the wiring.
"""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from localm import appface

PAGE = "http://127.0.0.1:8642/"


class _Url:
    def __init__(self, url):
        scheme, rest = url.split("://", 1)
        host, _, port = rest.rstrip("/").partition(":")
        self._parts = (scheme, host, int(port) if port else -1)

    def scheme(self):
        return self._parts[0]

    def host(self):
        return self._parts[1]

    def port(self):
        return self._parts[2]


class _Policy:
    PermissionGrantedByUser = "granted"
    PermissionDeniedByUser = "denied"


class _Feature:
    def __init__(self, name):
        self.name = name


class _WebPage:
    """The shipped handler raises exactly as PyQt6 does for an int answer."""

    def __init__(self, url=PAGE):
        self._url = _Url(url)
        self.answers = []

    def url(self):
        return self._url

    def setFeaturePermission(self, origin, feature, policy):
        if not isinstance(policy, str):
            raise TypeError("setFeaturePermission(...): argument 3 has unexpected "
                            "type 'int'")
        self.answers.append((feature.name, policy))

    def onFeaturePermissionRequested(self, url, feature):
        self.setFeaturePermission(url, feature, 2)


def _qt_backend(monkeypatch, **overrides):
    qt = SimpleNamespace(
        is_webengine=True,
        BrowserView=SimpleNamespace(WebPage=type("WebPage", (_WebPage,), {})),
        QWebPage=SimpleNamespace(PermissionPolicy=_Policy))
    for key, value in overrides.items():
        setattr(qt, key, value)
    monkeypatch.setitem(sys.modules, "webview.platforms", SimpleNamespace(qt=qt))
    monkeypatch.setitem(sys.modules, "webview.platforms.qt", qt)
    return qt


def _ask(qt, feature, origin=PAGE):
    page = qt.BrowserView.WebPage()
    page.onFeaturePermissionRequested(_Url(origin), _Feature(feature))
    return page.answers


def test_the_shipped_handler_cannot_answer_a_request(monkeypatch):
    qt = _qt_backend(monkeypatch)
    with pytest.raises(TypeError):
        _ask(qt, "ClipboardReadWrite")


def test_the_clipboard_is_granted_to_the_windows_own_origin(monkeypatch):
    qt = _qt_backend(monkeypatch)
    assert appface._fix_qt_clipboard() == ""
    assert _ask(qt, "ClipboardReadWrite") == [("ClipboardReadWrite", "granted")]


def test_the_clipboard_is_denied_to_any_other_origin(monkeypatch):
    qt = _qt_backend(monkeypatch)
    appface._fix_qt_clipboard()
    for origin in ("http://127.0.0.1:9999/", "http://evil.example/", "https://127.0.0.1:8642/"):
        assert _ask(qt, "ClipboardReadWrite", origin) == [("ClipboardReadWrite", "denied")]


@pytest.mark.parametrize("feature", ["MediaAudioCapture", "MediaVideoCapture",
                                     "MediaAudioVideoCapture"])
def test_microphone_and_camera_are_granted_to_the_windows_own_origin_only(
        monkeypatch, feature):
    qt = _qt_backend(monkeypatch)
    appface._fix_qt_clipboard()
    assert _ask(qt, feature) == [(feature, "granted")]
    assert _ask(qt, feature, "http://evil.example/") == [(feature, "denied")]


@pytest.mark.parametrize("feature", ["Notifications", "Geolocation", "MouseLock",
                                     "DesktopVideoCapture"])
def test_every_other_request_is_denied_with_a_policy_member(monkeypatch, feature):
    qt = _qt_backend(monkeypatch)
    appface._fix_qt_clipboard()
    assert _ask(qt, feature) == [(feature, "denied")]


def test_fixing_the_handler_twice_installs_it_once(monkeypatch):
    qt = _qt_backend(monkeypatch)
    assert appface._fix_qt_clipboard() == ""
    first = qt.BrowserView.WebPage.onFeaturePermissionRequested
    assert appface._fix_qt_clipboard() == ""
    assert qt.BrowserView.WebPage.onFeaturePermissionRequested is first


def test_a_backend_that_is_not_webengine_is_left_alone_and_says_why(monkeypatch):
    qt = _qt_backend(monkeypatch, is_webengine=False)
    shipped = qt.BrowserView.WebPage.onFeaturePermissionRequested
    reason = appface._fix_qt_clipboard()
    assert "QtWebEngine" in reason
    assert qt.BrowserView.WebPage.onFeaturePermissionRequested is shipped


@pytest.mark.parametrize("broken", [
    {"QWebPage": SimpleNamespace()},
    {"BrowserView": SimpleNamespace()},
])
def test_a_backend_without_the_expected_classes_returns_a_reason_and_never_raises(
        monkeypatch, broken):
    _qt_backend(monkeypatch, **broken)
    assert appface._fix_qt_clipboard() != ""


def test_a_missing_qt_backend_returns_a_reason(monkeypatch):
    monkeypatch.setitem(sys.modules, "webview.platforms.qt", None)
    assert appface._fix_qt_clipboard() != ""


def _fake_webview():
    fake = MagicMock()
    window = SimpleNamespace(
        events=SimpleNamespace(loaded=SimpleNamespace(wait=lambda timeout=None: True),
                               closing=MagicMock()),
        hide=MagicMock(), destroy=MagicMock(), show=MagicMock())
    fake.create_window.return_value = window
    fake.start.side_effect = lambda *a, **k: time.sleep(0.2)
    return fake


def _run_window(monkeypatch, platform, fix):
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    monkeypatch.setitem(sys.modules, "webview", _fake_webview())
    monkeypatch.setattr(appface.sys, "platform", platform)
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"desktop_window_mode": "auto"})
    monkeypatch.setattr(appface, "_fix_qt_clipboard", fix)
    assert appface.run_native_window(PAGE) is True


def test_the_linux_window_fixes_the_handler_before_it_is_published(monkeypatch):
    calls = []
    _run_window(monkeypatch, "linux", lambda: calls.append(appface._native_window) or "")
    assert calls == [None]


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_windows_and_macos_windows_do_not_touch_the_qt_backend(monkeypatch, platform):
    calls = []
    _run_window(monkeypatch, platform, lambda: calls.append(1) or "")
    assert calls == []


def test_a_handler_that_cannot_be_installed_is_logged_as_a_warning(monkeypatch, caplog):
    with caplog.at_level("WARNING", logger="localm"):
        _run_window(monkeypatch, "linux", lambda: "no such class")
    assert any("permission requests" in r.getMessage() and "no such class" in r.getMessage()
               and r.levelname == "WARNING" for r in caplog.records)
