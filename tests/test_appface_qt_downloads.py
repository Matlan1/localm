# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Linux app window saves every download the page starts.

pywebview's Qt backend calls ``setPath`` on PyQt6's download request, which has
no such method, so nothing is ever written. The stand-ins below offer exactly
the members of PyQt6's ``QWebEngineDownloadRequest`` that are used, and no
``setPath``. test_appface_qt_downloads_window.py drives a real window.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from localm import appface


class _Signal:
    def __init__(self):
        self.slots = []

    def connect(self, slot):
        self.slots.append(slot)

    def emit(self, *args):
        for slot in list(self.slots):
            slot(*args)


class _Url:
    def __init__(self, url):
        self._url = url

    def scheme(self):
        return self._url.split(":", 1)[0]

    def path(self):
        return self._url.split(":", 1)[1] if self.scheme() in ("blob", "data") else urlsplit(self._url).path

    def toString(self):
        return self._url


class _Enum:
    def __init__(self, name):
        self.name = name


class _Page:
    def __init__(self, player_name=""):
        self.player_name = player_name
        self.scripts = []

    def runJavaScript(self, script, callback):
        self.scripts.append(script)
        callback(self.player_name)


class _Download:
    """The members of PyQt6's QWebEngineDownloadRequest the handler may use."""

    def __init__(self, folder, name, url="blob:http://127.0.0.1:8642/9f0c", mime="text/plain",
                 player_name=""):
        self._folder, self._name, self._url, self._mime = str(folder), name, url, mime
        self._page = _Page(player_name)
        self._state = "DownloadRequested"
        self._reason = "NoReason"
        self.isFinishedChanged = _Signal()
        self.calls = []

    def downloadDirectory(self):
        return self._folder

    def setDownloadDirectory(self, folder):
        self._folder = folder

    def downloadFileName(self):
        return self._name

    def setDownloadFileName(self, name):
        self._name = name

    def url(self):
        return _Url(self._url)

    def mimeType(self):
        return self._mime

    def page(self):
        return self._page

    def state(self):
        return _Enum(self._state)

    def interruptReason(self):
        return _Enum(self._reason)

    def interruptReasonString(self):
        return "The file cannot be written locally, due to access restrictions"

    def isFinished(self):
        return self._state in ("DownloadCompleted", "DownloadCancelled", "DownloadInterrupted")

    def accept(self):
        self.calls.append("accept")
        self._state = "DownloadInProgress"

    def cancel(self):
        self.calls.append("cancel")
        self._state = "DownloadCancelled"

    def finish(self, state, reason="NoReason"):
        self._state, self._reason = state, reason
        self.isFinishedChanged.emit()


class _Window:
    uid = "master"
    localization = {"global.saveFile": "Save file"}

    def windowTitle(self):
        return "LocaLM"


class _Button:
    def __init__(self, text):
        self.text, self.clicked = text, _Signal()

    def click(self):
        self.clicked.emit()


class _Backend:
    """webview.platforms.qt with the shipped download handler, a save dialog
    that answers *chosen*, message boxes that record themselves and timers that
    fire when the test calls tick()."""

    def __init__(self, chosen=None):
        self.asked = []
        self.boxes = []
        self.timers = []
        self.chosen = chosen
        backend = self

        class BrowserView:
            instances = {"master": _Window()}

            def on_download_requested(self, download):
                download.setPath(download.url().path())

        class FileDialog:
            @staticmethod
            def getSaveFileName(parent, title, path, *rest):
                backend.asked.append((title, path, rest))
                answer = backend.chosen
                if callable(answer):
                    answer = answer(path)
                return (path if answer is None else answer), ""

        class MessageBox:
            Icon = SimpleNamespace(Warning="warning", Question="question")
            ButtonRole = SimpleNamespace(AcceptRole="accept", DestructiveRole="destroy")

            def __init__(self, icon, title, text, parent=None):
                self.icon, self.text, self.shown, self.format = icon, text, False, None
                self.buttons, self.escape, self.raised = [], None, 0
                backend.boxes.append(self)

            def setTextFormat(self, value):
                self.format = value

            def addButton(self, text, role):
                self.buttons.append(_Button(text))
                return self.buttons[-1]

            def setEscapeButton(self, button):
                self.escape = button

            def raise_(self):
                self.raised += 1

            def show(self):
                self.shown = True

            def hide(self):
                self.shown = False

        class EventLoop:
            def quit(self):
                pass

            def exec(self):
                raise AssertionError("the answer had already arrived")

        class Timer:
            def __init__(self, parent=None):
                self.timeout, self.running = _Signal(), False
                backend.timers.append(self)

            def start(self, ms):
                self.running = True

            def stop(self):
                self.running = False

            @staticmethod
            def singleShot(ms, slot):
                pass

        self.qt = SimpleNamespace(
            is_webengine=True, BrowserView=BrowserView, QFileDialog=FileDialog,
            QMessageBox=MessageBox,
            QtCore=SimpleNamespace(
                QEventLoop=EventLoop, QTimer=Timer,
                Qt=SimpleNamespace(TextFormat=SimpleNamespace(PlainText="plain"))))

    def request(self, download):
        self.qt.BrowserView.on_download_requested(_Window(), download)

    def tick(self):
        for timer in list(self.timers):
            if timer.running:
                timer.timeout.emit()


@pytest.fixture(autouse=True)
def _nothing_saving(monkeypatch):
    monkeypatch.setattr(appface, "_saving", {})
    monkeypatch.setattr(appface, "_cancel_requested", set())
    monkeypatch.setattr(appface, "_save_failures", 0)
    monkeypatch.setattr(appface, "_close_question", None)
    monkeypatch.setattr(appface, "_question_wanted", [])
    monkeypatch.setattr(appface, "_temp_files", {})


@pytest.fixture
def backend(monkeypatch):
    fake = _Backend()
    monkeypatch.setitem(sys.modules, "webview.platforms", SimpleNamespace(qt=fake.qt))
    monkeypatch.setitem(sys.modules, "webview.platforms.qt", fake.qt)
    assert appface._fix_qt_downloads() == ""
    return fake


def test_the_offered_name_is_the_files_name_in_the_download_folder(backend, tmp_path):
    download = _Download(tmp_path, "My chat.md")
    backend.request(download)
    assert backend.asked == [("Save file", os.path.join(str(tmp_path), "My chat.md"), ())]
    assert download.calls == ["accept"]


def test_the_chosen_folder_and_name_are_used(backend, tmp_path):
    other = tmp_path / "picked"
    other.mkdir()
    backend.chosen = str(other / "renamed.txt")
    download = _Download(tmp_path, "a.txt")
    backend.request(download)
    assert download.downloadDirectory() == str(other)
    assert download.downloadFileName() == "renamed.txt"
    assert download.calls == ["accept"]


def test_cancelling_the_dialog_cancels_the_download(backend, tmp_path):
    backend.chosen = ""
    download = _Download(tmp_path, "a.txt")
    backend.request(download)
    assert download.calls == ["cancel"]
    assert backend.boxes == []


def test_a_missing_download_folder_falls_back_to_the_home_folder(backend, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(appface.os.path, "expanduser", lambda p: str(home))
    backend.request(_Download(tmp_path / "gone", "a.txt"))
    assert backend.asked[0][1] == os.path.join(str(home), "a.txt")


@pytest.mark.parametrize("url", ["blob:http://127.0.0.1:8642/9f0c",
                                 "blob:http://[::1]:8642/9f0c"])
@pytest.mark.parametrize("suggested", ["9f0c", "9f0c.wav"])
def test_a_player_download_takes_the_players_name(backend, tmp_path, url, suggested):
    download = _Download(tmp_path, suggested, url=url, mime="audio/wav",
                         player_name="My song.flac")
    backend.request(download)
    assert os.path.basename(backend.asked[0][1]) == "My song.flac"
    assert url in download.page().scripts[0]


@pytest.mark.parametrize("given,offered", [
    ("../../etc/passwd", "passwd"),
    ("a\\b\\c.wav", "c.wav"),
    ("bad\nname\x00\u202e.wav", "badname.wav"),
    ("..", "9f0c.wav"),
    ("  ", "9f0c.wav"),
    (None, "9f0c.wav"),
    (7, "9f0c.wav"),
])
def test_a_name_from_the_page_is_cleaned(backend, tmp_path, monkeypatch, given, offered):
    monkeypatch.setattr(appface.mimetypes, "guess_extension", lambda mime: ".wav")
    backend.request(_Download(tmp_path, "9f0c", mime="audio/wav", player_name=given))
    assert os.path.basename(backend.asked[0][1]) == offered


def test_a_named_download_does_not_ask_the_page(backend, tmp_path):
    download = _Download(tmp_path, "report.md")
    backend.request(download)
    assert download.page().scripts == []


@pytest.mark.parametrize("name", ["n" * 300 + ".txt", "\u00e4" * 200 + ".flac", "x." + "e" * 300])
def test_a_name_the_folder_cannot_hold_is_shortened(backend, tmp_path, monkeypatch, name):
    monkeypatch.setattr(appface.os, "pathconf", lambda path, key: 255, raising=False)
    backend.request(_Download(tmp_path, name))
    offered = os.path.basename(backend.asked[0][1])
    assert len(offered.encode("utf-8")) <= 255 - len(".download")
    assert len(offered.encode("utf-8")) > 200
    if name.endswith((".txt", ".flac")):
        assert offered.endswith(os.path.splitext(name)[1])


def test_a_failed_download_shows_why_without_logging_the_name(backend, tmp_path, caplog):
    download = _Download(tmp_path, "secret chat title.md")
    backend.request(download)
    with caplog.at_level("DEBUG"):
        download.finish("DownloadInterrupted", "FileAccessDenied")
    [box] = backend.boxes
    assert box.shown and box.format == "plain"
    assert "secret chat title.md" in box.text and str(tmp_path) in box.text
    assert "cannot be written" in box.text
    assert "FileAccessDenied" in caplog.text
    assert "secret chat title" not in caplog.text and str(tmp_path) not in caplog.text


def test_a_completed_download_shows_nothing(backend, tmp_path):
    download = _Download(tmp_path, "a.txt")
    backend.request(download)
    download.finish("DownloadCompleted")
    assert backend.boxes == []


def test_an_error_in_the_handler_is_shown_and_logged_without_the_path(backend, tmp_path, caplog):
    def boom(path):
        raise OSError(13, "denied", path)

    backend.chosen = boom
    download = _Download(tmp_path, "secret chat title.md")
    with caplog.at_level("DEBUG"):
        backend.request(download)
    assert download.calls == ["cancel"]
    assert [b.shown for b in backend.boxes] == [True]
    assert "PermissionError" in caplog.text and "13" in caplog.text
    assert "secret chat title" not in caplog.text and str(tmp_path) not in caplog.text


def test_a_download_gone_while_the_dialog_was_open_is_left_alone(backend, tmp_path, caplog):
    download = _Download(tmp_path, "a.txt")

    def deleted():
        raise RuntimeError("wrapped C/C++ object has been deleted")

    def close_window(path):
        download.state = deleted
        return path

    backend.chosen = close_window
    backend.request(download)
    assert download.calls == []
    assert backend.boxes == []


def test_installing_twice_keeps_one_handler(backend):
    handler = backend.qt.BrowserView.on_download_requested
    assert appface._fix_qt_downloads() == ""
    assert backend.qt.BrowserView.on_download_requested is handler


@pytest.mark.parametrize("break_it", [
    lambda qt: setattr(qt, "is_webengine", False),
    lambda qt: delattr(qt, "QFileDialog"),
])
def test_a_backend_that_cannot_be_patched_is_reported(monkeypatch, break_it):
    fake = _Backend()
    break_it(fake.qt)
    monkeypatch.setitem(sys.modules, "webview.platforms", SimpleNamespace(qt=fake.qt))
    monkeypatch.setitem(sys.modules, "webview.platforms.qt", fake.qt)
    assert appface._fix_qt_downloads() != ""


@pytest.mark.parametrize("gui", ["qt", None])
def test_the_app_window_installs_it_before_the_qt_loop_starts(monkeypatch, gui, caplog):
    order = []
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    fake = SimpleNamespace(
        settings={},
        create_window=lambda *a, **k: SimpleNamespace(
            events=SimpleNamespace(
                closing=type("E", (), {"__iadd__": lambda self, h: self})(),
                loaded=SimpleNamespace(wait=lambda timeout=None: True)),
            show=lambda: None),
        start=lambda **kwargs: order.append("start"))
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr(appface, "_window_start_kwargs", lambda: {"gui": gui} if gui else {})
    monkeypatch.setattr(appface, "_fix_qt_clipboard", lambda: "")
    monkeypatch.setattr(appface, "_fix_qt_edit_menu", lambda: "")
    monkeypatch.setattr(appface, "_fix_qt_downloads",
                        lambda: order.append("downloads") or "no handler")
    with caplog.at_level("WARNING"):
        appface.run_native_window("http://127.0.0.1:8642/")
    assert order == (["downloads", "start"] if gui else ["start"])
    assert ("no handler" in caplog.text) is bool(gui)


# ---------------------------------------------------------------- being saved

def test_a_download_counts_as_being_saved_from_accept_to_finished(backend, tmp_path):
    assert appface.saving_files() == ([], 0)
    first, second = _Download(tmp_path, "a.txt"), _Download(tmp_path, "b.txt")
    backend.request(first)
    backend.request(second)
    assert appface.saving_files() == (["a.txt", "b.txt"], 0)
    first.finish("DownloadCompleted")
    assert appface.saving_files() == (["b.txt"], 0)
    second.finish("DownloadInterrupted", "FileFailed")
    assert appface.saving_files() == ([], 1)


def test_a_cancel_from_another_thread_removes_the_partial_file(backend, tmp_path):
    download = _Download(tmp_path, "a.txt")
    backend.request(download)
    partial = tmp_path / "a.txt.download"
    partial.write_bytes(b"half")
    done = []
    worker = threading.Thread(target=lambda: done.append(appface.cancel_saving(5.0)))
    worker.start()
    deadline = time.monotonic() + 5
    while not appface._cancel_requested and time.monotonic() < deadline:
        time.sleep(0.01)
    backend.tick()
    assert download.calls == ["accept", "cancel"]
    download.finish("DownloadCancelled")
    assert appface.saving_files()[0] == ["a.txt"]
    backend.tick()
    worker.join(5)
    assert done == [0]
    assert not partial.exists()
    assert appface.saving_files() == ([], 0)
    assert backend.boxes == []


def test_a_cancelled_file_is_counted_while_its_partial_file_is_there(backend, tmp_path, monkeypatch):
    download = _Download(tmp_path, "a.txt")
    backend.request(download)
    partial = tmp_path / "a.txt.download"
    partial.write_bytes(b"half")
    held = [True]
    remove = os.remove
    monkeypatch.setattr(appface.os, "remove",
                        lambda path: None if held[0] else remove(path))
    download.finish("DownloadCancelled")
    backend.tick()
    backend.tick()
    assert appface.saving_files()[0] == ["a.txt"]
    held[0] = False
    backend.tick()
    assert appface.saving_files() == ([], 0)
    assert not partial.exists()


def test_a_cancel_that_does_not_finish_says_how_many_are_left(backend, tmp_path):
    backend.request(_Download(tmp_path, "a.txt"))
    assert appface.cancel_saving(0.1) == 1


# ------------------------------------------------------- the window's question

def _ask(backend):
    went = []
    appface._ask_before_closing("master", lambda: went.append(True))
    return went, backend.boxes[-1]


def _saving(backend, tmp_path, *names):
    downloads = [_Download(tmp_path, n) for n in names]
    for download in downloads:
        backend.request(download)
    return downloads


def test_the_question_names_the_file_and_offers_wait_and_quit_anyway(backend, tmp_path):
    _saving(backend, tmp_path, "clip.wav")
    _, box = _ask(backend)
    assert box.text == "clip.wav is still being saved."
    assert [b.text for b in box.buttons] == ["Wait", "Quit anyway"]
    assert box.escape is box.buttons[0]
    assert box.shown and box.format == "plain"


def test_two_files_are_both_named(backend, tmp_path):
    _saving(backend, tmp_path, "a.png", "b.wav")
    _, box = _ask(backend)
    assert box.text == "a.png and b.wav are still being saved."


def test_waiting_goes_on_once_every_file_is_saved(backend, tmp_path):
    first, second = _saving(backend, tmp_path, "a.png", "b.wav")
    went, box = _ask(backend)
    box.buttons[0].click()
    first.finish("DownloadCompleted")
    backend.tick()
    assert went == []
    second.finish("DownloadCompleted")
    backend.tick()
    assert went == [True]
    assert first.calls == ["accept"] and second.calls == ["accept"]
    backend.tick()
    assert went == [True]


def test_quit_anyway_cancels_every_file_and_then_goes_on(backend, tmp_path):
    first, second = _saving(backend, tmp_path, "a.png", "b.wav")
    went, box = _ask(backend)
    box.buttons[1].click()
    assert first.calls[-1] == second.calls[-1] == "cancel"
    backend.tick()
    assert went == []
    first.finish("DownloadCancelled")
    second.finish("DownloadCancelled")
    backend.tick()
    backend.tick()
    assert went == [True]


def test_a_save_that_fails_keeps_localm_open_and_shows_why(backend, tmp_path):
    first, second = _saving(backend, tmp_path, "a.png", "b.wav")
    went, box = _ask(backend)
    first.finish("DownloadInterrupted", "FileFailed")
    backend.tick()
    assert went == [] and not box.shown
    assert backend.boxes[-1].icon == "warning" and "a.png" in backend.boxes[-1].text
    second.finish("DownloadCompleted")
    backend.tick()
    assert went == []


def test_a_file_saved_before_the_answer_closes_the_question_and_goes_on(backend, tmp_path):
    [download] = _saving(backend, tmp_path, "a.png")
    went, box = _ask(backend)
    download.finish("DownloadCompleted")
    backend.tick()
    assert went == [True] and not box.shown


def test_a_second_close_raises_the_open_question(backend, tmp_path):
    _saving(backend, tmp_path, "a.png")
    _, box = _ask(backend)
    appface._ask_before_closing("master", lambda: None)
    assert len(backend.boxes) == 1 and box.raised == 1


def test_after_wait_the_next_close_shows_the_question_again(backend, tmp_path):
    [download] = _saving(backend, tmp_path, "a.png")
    went, box = _ask(backend)
    box.buttons[0].click()
    box.hide()  # a QMessageBox closes itself on any of its buttons
    appface._ask_before_closing("master", lambda: went.append(True))
    assert box.shown and len(backend.boxes) == 1
    box.buttons[1].click()
    assert download.calls[-1] == "cancel"
    download.finish("DownloadCancelled")
    backend.tick()
    backend.tick()
    assert went == [True]


def test_a_control_outside_the_page_asks_in_the_window(backend, tmp_path):
    [download] = _saving(backend, tmp_path, "a.png")
    went = []
    assert appface.quit_when_saved(lambda: went.append(True)) is True
    assert backend.boxes == []
    backend.tick()
    [box] = backend.boxes
    assert box.shown and box.text == "a.png is still being saved."
    download.finish("DownloadCompleted")
    backend.tick()
    assert went == [True]


def test_a_control_outside_the_page_acts_at_once_with_nothing_being_saved():
    assert appface.quit_when_saved(lambda: pytest.fail("must not run")) is False


def test_the_newest_way_to_quit_is_the_one_that_runs(backend, tmp_path):
    [download] = _saving(backend, tmp_path, "a.png")
    went = []
    appface._ask_before_closing("master", lambda: went.append("close"))
    appface._ask_before_closing("master", lambda: went.append("restart"))
    download.finish("DownloadCompleted")
    backend.tick()
    assert went == ["restart"]


def test_a_file_saved_before_the_question_is_shown_goes_on_at_once(backend):
    went = []
    appface._ask_before_closing("master", lambda: went.append(True))
    assert went == [True] and backend.boxes == []


@pytest.mark.parametrize("state, ran", [("DownloadCompleted", [True]), ("DownloadInterrupted", [])])
def test_a_quit_asked_as_the_last_save_ends_is_not_lost(backend, tmp_path, state, ran):
    [download] = _saving(backend, tmp_path, "a.png")
    went = []
    assert appface.quit_when_saved(lambda: went.append(True)) is True
    download.finish(state, "FileFailed" if state == "DownloadInterrupted" else "NoReason")
    assert went == ran and appface._question_wanted == []


def test_an_interrupted_download_qt_does_not_finish_counts_as_failed(backend, tmp_path):
    [download] = _saving(backend, tmp_path, "a.png")
    download.isFinished = lambda: False
    download._state, download._reason = "DownloadInterrupted", "FileNoSpace"
    backend.tick()
    backend.tick()
    assert appface.saving_files() == ([], 1)
    assert download.calls == ["accept", "cancel"]
    assert [b.icon for b in backend.boxes] == ["warning"]


def test_a_download_destroyed_while_being_saved_is_forgotten(backend, tmp_path):
    [download] = _saving(backend, tmp_path, "a.png")

    def deleted():
        raise RuntimeError("wrapped C/C++ object has been deleted")

    download.state = deleted
    backend.tick()
    assert appface.saving_files() == ([], 1)
    backend.tick()
    assert appface.saving_files() == ([], 1)


# ----------------------------------------------------------- the close itself

def _closing_handler(monkeypatch, config, **kwargs):
    handlers = []

    class _Event:
        def __iadd__(self, handler):
            handlers.append(handler)
            return self

    window = SimpleNamespace(
        uid="master", hidden=0, destroyed=0,
        events=SimpleNamespace(closing=_Event(),
                               loaded=SimpleNamespace(wait=lambda timeout=None: True)),
        show=lambda: None)
    window.hide = lambda: setattr(window, "hidden", window.hidden + 1)
    window.destroy = lambda: setattr(window, "destroyed", window.destroyed + 1)
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    monkeypatch.setitem(sys.modules, "webview", SimpleNamespace(
        settings={}, create_window=lambda *a, **k: window, start=lambda **k: None))
    monkeypatch.setattr(appface, "_window_start_kwargs", lambda: {})
    monkeypatch.setattr("localm.config.load_config", lambda: dict(config))
    appface.run_native_window("http://127.0.0.1:8642/", **kwargs)
    [handler] = handlers
    return handler, window


@pytest.fixture
def asked(monkeypatch):
    questions = []
    monkeypatch.setattr(appface, "_ask_before_closing",
                        lambda uid, proceed: questions.append(proceed))
    return questions


@pytest.mark.parametrize("hide_on_close", [True, False])
def test_a_real_close_while_saving_is_refused_and_asks(monkeypatch, asked, hide_on_close):
    quit_called = threading.Event()
    handler, window = _closing_handler(
        monkeypatch, {"desktop_window_quit_on_close": True},
        hide_on_close=hide_on_close, on_quit=quit_called.set)
    appface._saving["x"] = "a.png"
    assert handler() is False
    assert len(asked) == 1 and not quit_called.wait(0.2)
    appface._saving.clear()
    asked[0]()
    assert window.destroyed == 1
    assert quit_called.wait(2) is hide_on_close
    assert handler() is True


def test_closing_to_the_tray_while_saving_asks_nothing(monkeypatch, asked):
    handler, window = _closing_handler(monkeypatch, {"desktop_window_quit_on_close": False})
    appface._saving["x"] = "a.png"
    assert handler() is False
    assert window.hidden == 1 and asked == []


def test_a_real_close_with_nothing_being_saved_asks_nothing(monkeypatch, asked):
    handler, _ = _closing_handler(monkeypatch, {"desktop_window_quit_on_close": True})
    assert handler() is True
    assert asked == []


def test_the_stopped_server_closes_the_window_without_asking(monkeypatch, asked):
    handler, _ = _closing_handler(monkeypatch, {"desktop_window_quit_on_close": True})
    appface._saving["x"] = "a.png"
    appface._native_window_may_really_close.set()
    try:
        assert handler() is True
    finally:
        appface._native_window_may_really_close.clear()
    assert asked == []


# --------------------------------------- the files Chromium collects data in

def _collected(folder, tag):
    path = folder / (".org.chromium.Chromium." + tag)
    path.write_bytes(b"data")
    return str(path)


@pytest.fixture
def held(monkeypatch, tmp_path):
    """The files this process holds open in the download folder tmp_path."""
    paths = []
    monkeypatch.setattr(appface, "_open_temp_files",
                        lambda folders: set(paths) if str(tmp_path) in folders else set())
    return paths


def _cancel_all(backend):
    done = []
    worker = threading.Thread(target=lambda: done.append(appface.cancel_saving(5.0)))
    worker.start()
    deadline = time.monotonic() + 5
    while not appface._cancel_requested and time.monotonic() < deadline:
        time.sleep(0.01)
    backend.tick()
    for download in list(appface._saving):
        download.finish("DownloadCancelled")
    backend.tick()
    worker.join(5)
    assert done == [0]


def test_a_cancel_removes_each_downloads_own_file(backend, tmp_path, held):
    held.append(_collected(tmp_path, "first"))
    backend.request(_Download(tmp_path, "a.txt"))
    held.append(_collected(tmp_path, "second"))
    backend.request(_Download(tmp_path, "b.txt"))
    assert [sorted(files) for _, files in appface._temp_files.values()] == [[held[0]], [held[1]]]
    _cancel_all(backend)
    assert not any(os.path.exists(path) for path in held)


def test_a_file_in_the_temporary_folder_is_looked_for_too(backend, tmp_path, monkeypatch):
    looked = []
    monkeypatch.setattr(appface, "_open_temp_files",
                        lambda folders: looked.append(folders) or set())
    monkeypatch.setenv("TMPDIR", str(tmp_path / "temporary"))
    backend.request(_Download(tmp_path, "a.txt"))
    assert looked[0] == (str(tmp_path), str(tmp_path / "temporary"))


def test_a_file_that_appears_while_the_dialog_is_open_is_noted(backend, tmp_path, held):
    def answer(path):
        held.append(_collected(tmp_path, "late"))

    backend.chosen = answer
    backend.request(_Download(tmp_path, "a.txt"))
    assert [files for _, files in appface._temp_files.values()] == [set(held)]


def test_a_file_first_held_at_the_cancel_is_removed(backend, tmp_path, held):
    backend.request(_Download(tmp_path, "a.txt"))
    held.append(_collected(tmp_path, "later"))
    _cancel_all(backend)
    assert not os.path.exists(held[0])


def test_quit_anyway_removes_a_file_first_held_then(backend, tmp_path, held):
    _saving(backend, tmp_path, "a.txt")
    held.append(_collected(tmp_path, "later"))
    _, box = _ask(backend)
    [quit_anyway] = [b for b in box.buttons if b.text == "Quit anyway"]
    quit_anyway.click()
    assert not os.path.exists(held[0])


def test_a_download_with_its_file_takes_no_second_one(backend, tmp_path, held):
    held.append(_collected(tmp_path, "own"))
    backend.request(_Download(tmp_path, "a.txt"))
    held.append(_collected(tmp_path, "anothers"))
    _cancel_all(backend)
    assert (tmp_path / ".org.chromium.Chromium.anothers").exists()


def test_an_interrupted_download_leaves_no_collected_file(backend, tmp_path, held):
    held.append(_collected(tmp_path, "x"))
    download = _Download(tmp_path, "a.txt")
    backend.request(download)
    download.finish("DownloadInterrupted", "FileFailed")
    assert not os.path.exists(held[0]) and appface._temp_files == {}


def test_a_destroyed_download_leaves_no_collected_file(backend, tmp_path, held):
    held.append(_collected(tmp_path, "x"))
    [download] = _saving(backend, tmp_path, "a.png")

    def deleted():
        raise RuntimeError("wrapped C/C++ object has been deleted")

    download.state = deleted
    backend.tick()
    assert not os.path.exists(held[0]) and appface._temp_files == {}


def test_a_saved_download_keeps_no_record(backend, tmp_path, held):
    held.append(_collected(tmp_path, "x"))
    download = _Download(tmp_path, "a.txt")
    backend.request(download)
    download.finish("DownloadCompleted")
    assert appface._temp_files == {}
    assert os.path.exists(held[0])


def test_a_refused_save_dialog_keeps_no_record(backend, tmp_path, held):
    held.append(_collected(tmp_path, "x"))
    backend.chosen = ""
    backend.request(_Download(tmp_path, "a.txt"))
    assert appface._temp_files == {}


def test_the_end_of_the_window_loop_removes_what_is_left(monkeypatch, tmp_path):
    path = _collected(tmp_path, "left")
    appface._temp_files["x"] = ((str(tmp_path),), {path})
    _closing_handler(monkeypatch, {"desktop_window_quit_on_close": True})
    assert not os.path.exists(path) and appface._temp_files == {}


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc/self/fd")
def test_only_chromium_files_this_process_holds_open_are_found(tmp_path):
    real = tmp_path / "Downloads"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    mine = _collected(real, "mine")
    _collected(real, "someone-elses")
    (real / "notes.txt").write_bytes(b"x")
    second = tmp_path / "second"
    second.mkdir()
    there = _collected(second, "there")
    elsewhere = _collected(tmp_path, "elsewhere")
    with open(mine, "rb"), open(real / "notes.txt", "rb"), open(there, "rb"), open(elsewhere, "rb"):
        assert appface._open_temp_files((str(link), str(second))) == {
            os.path.realpath(mine), os.path.realpath(there)}
    assert appface._open_temp_files((str(real),)) == set()

