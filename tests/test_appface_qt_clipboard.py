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


class _Action:
    def __init__(self, text, separator=False):
        self.text = text
        self.separator = separator

    def isSeparator(self):
        return self.separator


class _Menu:
    def __init__(self, entries):
        self.entries = list(entries)
        self.popped_at = None

    def actions(self):
        return list(self.entries)

    def removeAction(self, action):
        self.entries.remove(action)

    def addAction(self, action):
        self.entries.append(action)

    def popup(self, position):
        self.popped_at = position


class _QWebView:
    def setContextMenuPolicy(self, policy):
        self.policy = policy


class _View(_QWebView):
    def __init__(self, shown=("Back", "Cut", "Copy", "Reload", "Paste")):
        self._page_actions = {}
        self._shown = shown
        self.standard = None

    def page(self):
        return SimpleNamespace(action=self._action)

    def _action(self, name):
        return self._page_actions.setdefault(name, _Action(name))

    def createStandardContextMenu(self):
        entries = []
        for name in self._shown:
            if name == "-":
                entries.append(_Action("", separator=True))
            elif name in _EDIT_NAMES:
                entries.append(self._action(name))
            else:
                entries.append(_Action(name))
        self.standard = _Menu(entries)
        return self.standard

    def contextMenuEvent(self, event):
        raise AssertionError("the shipped menu handler ran")


_EDIT_NAMES = ("Undo", "Redo", "Cut", "Copy", "Paste", "SelectAll", "CopyLinkToClipboard",
               "CopyImageToClipboard", "CopyImageUrlToClipboard")


def _menu_backend(monkeypatch, **overrides):
    actions = SimpleNamespace(**{n: n for n in _EDIT_NAMES})
    qt = SimpleNamespace(
        is_webengine=True,
        BrowserView=SimpleNamespace(WebView=type("WebView", (_View,), {})),
        QWebView=_QWebView,
        QWebPage=SimpleNamespace(WebAction=actions),
        QtCore=SimpleNamespace(Qt=SimpleNamespace(
            ContextMenuPolicy=SimpleNamespace(DefaultContextMenu="default"))))
    for key, value in overrides.items():
        setattr(qt, key, value)
    monkeypatch.setitem(sys.modules, "webview.platforms", SimpleNamespace(qt=qt))
    monkeypatch.setitem(sys.modules, "webview.platforms.qt", qt)
    return qt


def _right_click(qt, shown):
    view = qt.BrowserView.WebView(shown)
    view.contextMenuEvent(SimpleNamespace(globalPos=lambda: (10, 20)))
    return view


def test_the_right_click_menu_keeps_only_the_editing_actions(monkeypatch):
    qt = _menu_backend(monkeypatch)
    assert appface._fix_qt_edit_menu() == ""
    view = _right_click(qt, ("Back", "-", "Cut", "Copy", "Reload", "Paste", "Save page"))
    assert [a.text for a in view.standard.entries] == ["Cut", "Copy", "Paste", "SelectAll"]
    assert view.standard.popped_at == (10, 20)


def test_select_all_is_offered_once(monkeypatch):
    qt = _menu_backend(monkeypatch)
    appface._fix_qt_edit_menu()
    view = _right_click(qt, ("Copy", "SelectAll"))
    assert [a.text for a in view.standard.entries] == ["Copy", "SelectAll"]


def test_a_menu_with_only_page_navigation_offers_select_all(monkeypatch):
    qt = _menu_backend(monkeypatch)
    appface._fix_qt_edit_menu()
    view = _right_click(qt, ("Back", "Forward", "Reload", "View page source"))
    assert [a.text for a in view.standard.entries] == ["SelectAll"]


def test_the_window_keeps_the_default_context_menu_policy(monkeypatch):
    qt = _menu_backend(monkeypatch)
    appface._fix_qt_edit_menu()
    view = qt.BrowserView.WebView()
    view.setContextMenuPolicy("no-context-menu")
    assert view.policy == "default"


def test_fixing_the_edit_menu_twice_installs_it_once(monkeypatch):
    qt = _menu_backend(monkeypatch)
    assert appface._fix_qt_edit_menu() == ""
    first = qt.BrowserView.WebView.contextMenuEvent
    assert appface._fix_qt_edit_menu() == ""
    assert qt.BrowserView.WebView.contextMenuEvent is first


def test_an_edit_menu_backend_that_is_not_webengine_says_why(monkeypatch):
    _menu_backend(monkeypatch, is_webengine=False)
    assert "QtWebEngine" in appface._fix_qt_edit_menu()


@pytest.mark.parametrize("broken", [{"QWebPage": SimpleNamespace()},
                                    {"QtCore": SimpleNamespace()},
                                    {"BrowserView": SimpleNamespace()}])
def test_a_backend_without_the_expected_view_returns_a_reason_and_never_raises(
        monkeypatch, broken):
    _menu_backend(monkeypatch, **broken)
    assert appface._fix_qt_edit_menu() != ""


def test_the_linux_window_installs_the_edit_menu_and_says_when_it_cannot(monkeypatch, caplog):
    calls = []
    monkeypatch.setattr(appface, "_fix_qt_edit_menu", lambda: calls.append(1) or "no view")
    with caplog.at_level("WARNING", logger="localm"):
        _run_window(monkeypatch, "linux", lambda: "")
    assert calls == [1]
    assert any("right-click menu" in r.getMessage() and "no view" in r.getMessage()
               for r in caplog.records)


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_windows_and_macos_windows_get_no_edit_menu_patch(monkeypatch, platform):
    calls = []
    monkeypatch.setattr(appface, "_fix_qt_edit_menu", lambda: calls.append(1) or "")
    _run_window(monkeypatch, platform, lambda: "")
    assert calls == []
