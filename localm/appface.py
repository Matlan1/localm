# SPDX-License-Identifier: AGPL-3.0-or-later
"""The "running app" control surface: a small set of actions - Open, Copy
address, View logs, Restart, Stop - presented natively per OS so the localm
server reads as a real background app instead of a python.exe console.

Now: a Windows tray icon via the Win32 API through ctypes, with no dependency.
Later: a small styled Tk control window on Linux (bundled stdlib Tk).

Everything here is best-effort and fully guarded: the control surface is a
convenience layered on the server, so a failure to show it must NEVER stop the
server from running.
"""

from __future__ import annotations

import atexit
import gc
import importlib
import inspect
import json
import mimetypes
import ntpath
import os
import sys
import threading
import time
import unicodedata
import webbrowser
from pathlib import Path
from typing import Any, Callable, Optional

from localm import procs
from localm.debuglog import logger


def icon_path() -> Optional[str]:
    """The bundled LocaLM .ico, or None if missing."""
    p = Path(__file__).resolve().parents[1] / "assets" / "localm.ico"
    return str(p) if p.is_file() else None


def copy_to_clipboard(text: str) -> bool:
    """Put *text* on the clipboard with no dependency (Win32 clipboard via
    ctypes). Best-effort; returns True on success."""
    if sys.platform == "win32":
        try:
            import ctypes

            CF_UNICODETEXT = 13
            GMEM_MOVEABLE = 0x0002
            k32 = ctypes.windll.kernel32
            u32 = ctypes.windll.user32
            data = text.encode("utf-16-le") + b"\x00\x00"
            k32.GlobalAlloc.restype = ctypes.c_void_p
            k32.GlobalLock.restype = ctypes.c_void_p
            k32.GlobalLock.argtypes = [ctypes.c_void_p]
            k32.GlobalUnlock.argtypes = [ctypes.c_void_p]
            handle = k32.GlobalAlloc(GMEM_MOVEABLE, len(data))
            ptr = k32.GlobalLock(handle)
            ctypes.memmove(ptr, data, len(data))
            k32.GlobalUnlock(handle)
            if u32.OpenClipboard(None):
                u32.EmptyClipboard()
                u32.SetClipboardData(CF_UNICODETEXT, ctypes.c_void_p(handle))
                u32.CloseClipboard()
                return True
        except Exception:
            pass
    return False


def _native_window_allowed_by_preference() -> bool:
    """Has the user explicitly turned the app window off (config key
    desktop_window_mode == "browser")? A config dict missing the key falls
    back to config.py's OWN default for it rather than a second copy of that
    value here, so the two can never disagree. Defaults to True (allowed) on
    any read failure, so a config problem never silently disables a feature
    the user did not ask to disable - the same posture run_native_window's own
    desktop_window_quit_on_close read uses. Never raises."""
    try:
        from localm.config import DEFAULT_CONFIG, load_config
        fallback = DEFAULT_CONFIG.get("desktop_window_mode", "auto")
        return load_config().get("desktop_window_mode", fallback) != "browser"
    except Exception:
        logger.debug("appface: reading desktop_window_mode failed, "
                     "defaulting to allowed", exc_info=True)
        return True


def native_window_available() -> bool:
    """Cheap, side-effect-free probe: is the optional ``localm[desktop]``
    extra (pywebview) installed AND has the user not turned it off via the
    desktop_window_mode setting?

    Used ONLY to decide, before anything else starts, whether the caller
    should hand this process's actual main thread to the native window loop
    instead of the server - see run_native_window's docstring for why that
    matters. The real question of whether a window actually opens and loads
    is answered by run_native_window's own return value, not this. Never
    raises.
    """
    if "pytest" in sys.modules:
        return False
    try:
        import webview  # noqa: F401
    except ImportError:
        return False
    return _native_window_allowed_by_preference()


# The single active native window, if any. Module state because the tray's
# "Open" and the server's shutdown call in from other threads, and pywebview
# supports only one window loop per process.
_native_window = None
_native_window_may_really_close = threading.Event()
# Held while run_native_window() checks server_stopped and publishes
# _native_window, and while close_native_window() reads it.
_native_window_lock = threading.Lock()

_COINIT_APARTMENTTHREADED = 0x2


def _com_init():
    """Establish an STA COM apartment on the calling thread. Returns the
    ole32 handle to pass to _com_uninit, or None if unavailable or the call
    failed. Best-effort: guarded so a failure here never blocks the caller."""
    import ctypes
    try:
        ole32 = ctypes.windll.ole32
        ole32.CoInitializeEx.restype = ctypes.c_long
        hr = ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED)
        if hr < 0:
            logger.debug("appface: CoInitializeEx returned 0x%08X; "
                         "continuing without it", hr & 0xFFFFFFFF)
            return None
        return ole32
    except Exception:
        logger.debug("appface: CoInitializeEx failed", exc_info=True)
        return None


def _com_uninit(ole32) -> None:
    if ole32 is None:
        return
    try:
        ole32.CoUninitialize()
    except Exception:
        pass


def _enable_clipboard_bindings(win) -> str:
    """Turn on the WebView2 keyboard shortcuts and right-click menu that
    carry copy, paste and select-all.

    Returns "" when there is nothing to do or it was done, and a short reason
    only when it was attempted and failed. Off Windows there is nothing to do:
    the macOS backend leaves these alone, and the Linux one disables the
    context menu but keeps the keyboard shortcuts.

    pywebview ties AreBrowserAcceleratorKeysEnabled and
    AreDefaultContextMenusEnabled to its own debug flag, which also turns
    devtools on, so they are set here instead of by asking for debug.
    CoreWebView2 may only be touched from the UI thread, so the write is
    marshalled onto it. See test_appface_clipboard_bindings.py."""
    if sys.platform != "win32":
        return ""
    try:
        import webview.platforms.winforms as wf
        from System import Action
    except Exception as e:
        return f"winforms backend unavailable: {e}"
    try:
        form = wf.BrowserView.instances[win.uid]
        widget = (getattr(form.browser, "webview", None)
                  or getattr(form.browser, "web_view", None))
    except Exception as e:
        return f"browser not reachable: {e}"
    if widget is None:
        return "no webview widget"
    outcome = {}

    def _apply():
        try:
            s = widget.CoreWebView2.Settings
            s.AreBrowserAcceleratorKeysEnabled = True
            s.AreDefaultContextMenusEnabled = True
            outcome["ok"] = True
        except Exception as e:
            outcome["err"] = f"{type(e).__name__}: {e}"

    try:
        form.Invoke(Action(_apply))
    except Exception as e:
        return f"could not reach the UI thread: {e}"
    if outcome.get("ok"):
        return ""
    return outcome.get("err", "the settings were not applied")


def _confine_qt_profile(path: str) -> None:
    """Make every web engine profile pywebview's Qt backend creates keep its
    storage and its HTTP cache inside *path*, where it would otherwise put the
    cache in the user's cache folder. Raises when the backend does not expose
    the profile class it is expected to."""
    qt: Any = importlib.import_module("webview.platforms.qt")
    base = qt.QWebEngineProfile
    if getattr(base, "_localm_confined_to", None) == path:
        return

    class _ConfinedProfile(base):
        _localm_confined_to = path

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.setCachePath(os.path.join(path, "cache"))

        def setPersistentStoragePath(self, _requested):
            super().setPersistentStoragePath(path)

    qt.QWebEngineProfile = _ConfinedProfile


_QT_PERMISSION_MARK = "_localm_permission_handler"
_QT_MEDIA_FEATURES = frozenset(
    {"MediaAudioCapture", "MediaVideoCapture", "MediaAudioVideoCapture"})


def _qt_origin(url: Any) -> tuple:
    """(scheme, host, port) of a QUrl."""
    return (url.scheme(), url.host(), url.port())


def _qt_permission_granted(feature_name: str, origin: tuple, page_origin: tuple) -> bool:
    """Whether the app window grants *feature_name* to the page at *origin*:
    microphone, camera and clipboard access, only to the window's own origin
    *page_origin*; every other request, and every other origin, is denied."""
    if origin != page_origin:
        return False
    return feature_name in _QT_MEDIA_FEATURES or feature_name == "ClipboardReadWrite"


def _fix_qt_clipboard() -> str:
    """Make pywebview's Qt backend answer every feature-permission request.

    Its handler passes bare ints to setFeaturePermission, which PyQt6 rejects
    with a TypeError inside the slot, so the first navigator.clipboard call
    never settles. Replaces BrowserView.WebPage.onFeaturePermissionRequested by
    a handler answering with PermissionPolicy members and granting only what
    _qt_permission_granted allows. Idempotent. Returns "" when the handler is
    in place and a short reason when it could not be installed; never raises.
    Call before webview.start(), on the thread that imports the Qt backend."""
    try:
        qt: Any = importlib.import_module("webview.platforms.qt")
        if not getattr(qt, "is_webengine", False):
            return "the Qt backend is not QtWebEngine"
        page_cls = qt.BrowserView.WebPage
        if getattr(page_cls, _QT_PERMISSION_MARK, False):
            return ""
        policy = qt.QWebPage.PermissionPolicy
        granted = policy.PermissionGrantedByUser
        denied = policy.PermissionDeniedByUser
    except Exception as e:
        return f"{type(e).__name__}: {e}"

    def _on_permission(self, url, feature):
        name = getattr(feature, "name", None) or str(feature).rsplit(".", 1)[-1]
        allowed = _qt_permission_granted(name, _qt_origin(url), _qt_origin(self.url()))
        self.setFeaturePermission(url, feature, granted if allowed else denied)

    page_cls.onFeaturePermissionRequested = _on_permission
    setattr(page_cls, _QT_PERMISSION_MARK, True)
    return ""


_QT_MENU_MARK = "_localm_edit_menu"
_QT_EDIT_ACTIONS = ("Undo", "Redo", "Cut", "Copy", "Paste", "SelectAll",
                    "CopyLinkToClipboard", "CopyImageToClipboard",
                    "CopyImageUrlToClipboard")


def _fix_qt_edit_menu() -> str:
    """Give the Qt app window a right-click menu with the editing actions.

    pywebview's Qt backend switches the context menu off unless its debug flag
    is set, and that flag also opens devtools. Replaces the window class's
    contextMenuEvent and setContextMenuPolicy so a right click shows only the
    standard menu's Undo, Redo, Cut, Copy, Paste, Select all, Copy link address
    and Copy image entries that apply where it was clicked, plus Select all.
    Idempotent. Returns "" when the menu is in place and a short reason when
    it could not be installed; never raises. Call before webview.start(), on
    the thread that imports the Qt backend."""
    try:
        qt: Any = importlib.import_module("webview.platforms.qt")
        if not getattr(qt, "is_webengine", False):
            return "the Qt backend is not QtWebEngine"
        view_cls = qt.BrowserView.WebView
        if getattr(view_cls, _QT_MENU_MARK, False):
            return ""
        base = qt.QWebView
        web_action = qt.QWebPage.WebAction
        wanted = [getattr(web_action, name) for name in _QT_EDIT_ACTIONS]
        default_policy = qt.QtCore.Qt.ContextMenuPolicy.DefaultContextMenu
    except Exception as e:
        return f"{type(e).__name__}: {e}"

    def _keep_default_policy(self, policy):
        base.setContextMenuPolicy(self, default_policy)

    def _edit_menu(self, event):
        page = self.page()
        allowed = [page.action(action) for action in wanted]
        menu = self.createStandardContextMenu()
        for entry in list(menu.actions()):
            if entry.isSeparator() or entry not in allowed:
                menu.removeAction(entry)
        select_all = page.action(web_action.SelectAll)
        if select_all not in menu.actions():
            menu.addAction(select_all)
        self._localm_edit_menu = menu
        menu.popup(event.globalPos())

    view_cls.setContextMenuPolicy = _keep_default_policy
    view_cls.contextMenuEvent = _edit_menu
    setattr(view_cls, _QT_MENU_MARK, True)
    return ""


#: Per platform: pywebview's backend module, and the line of its source that
#: takes Ctrl+C.
_WINDOW_INTERRUPT = {
    "win32": ("webview.platforms.winforms", "signal.signal(signal.SIGINT, _sigint_handler)"),
    "darwin": ("webview.platforms.cocoa", "AppHelper.installMachInterrupt()"),
    "linux": ("webview.platforms.qt", "signal.signal(signal.SIGINT, _sigint_handler)"),
}


def route_window_interrupt(handler: Callable) -> str:
    """Make pywebview's backend install *handler* for Ctrl+C (macOS: nothing)
    instead of closing the window. Returns "", or why nothing was changed; never
    raises. Call before webview.start(), on the thread that imports it."""
    try:
        name, line = _WINDOW_INTERRUPT.get(sys.platform, _WINDOW_INTERRUPT["linux"])
        backend: Any = importlib.import_module(name)
        if line not in inspect.getsource(backend):
            return "its Ctrl+C code has changed"
        if sys.platform == "darwin":
            if not callable(backend.AppHelper.installMachInterrupt):
                return "its Ctrl+C code has changed"
            backend.AppHelper.installMachInterrupt = lambda: None
        else:
            if not callable(backend._sigint_handler):
                return "its Ctrl+C code has changed"
            backend._sigint_handler = handler
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return ""


_QT_DOWNLOAD_MARK = "_localm_downloads"
#: What Chromium appends to a file's name while it is writing it.
_QT_PARTIAL_SUFFIX = ".download"
#: How long the download handler waits for the page to name a player's file.
_QT_PAGE_ANSWER_MS = 2000
#: How the name of a file Chromium collects a download's data in begins. It is
#: made apart from the file the user chose, in the download folder, or in the
#: system temporary folder where there is no download folder.
_QT_TEMP_PREFIX = ".org.chromium.Chromium."


# The files the app window is writing: download request -> file name, the
# requests asked to be cancelled, and how many writes have failed so far.
# Written on the Qt thread, read from any thread, always under _saving_lock.
_saving: dict = {}
_cancel_requested: set = set()
_save_failures = 0
# What to run once nothing is being saved, asked for off the Qt thread; the Qt
# thread takes it and shows the question.
_question_wanted: list = []
_saving_lock = threading.Lock()
# download request -> (the folders Chromium may collect its data in, the files
# noted there). Qt thread only, and the thread that ran the window once its loop
# has ended.
_temp_files: dict = {}
#: How often the Qt thread looks at a cancel request and at an open question.
_QT_WATCH_MS = 200


def saving_files() -> tuple[list[str], int]:
    """The names of the files the app window is writing right now, and how many
    writes have failed since this process started. Both are empty and unchanging
    without an app window."""
    with _saving_lock:
        return list(_saving.values()), _save_failures


def saving_sentence(names: list, count: Optional[int] = None) -> str:
    """"... is still being saved." for the files *names*; *count* is how many
    there are when the names are not given (default: one per name)."""
    count = len(names) if count is None else count
    if count == 1:
        return f"{names[0] if names else 'A file'} is still being saved."
    if names:
        return f"{', '.join(names[:-1])} and {names[-1]} are still being saved."
    return f"{count} files are still being saved."


def cancel_saving(timeout: float = 5.0) -> int:
    """Cancel every file the app window is writing and wait up to *timeout*
    seconds for the partial files to be gone. Returns how many are still being
    written. Must not be called on the Qt thread, which does the cancelling."""
    with _saving_lock:
        _cancel_requested.update(_saving)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and saving_files()[0]:
        time.sleep(0.05)
    return len(saving_files()[0])


def quit_when_saved(proceed: Callable[[], None]) -> bool:
    """For a quit control that is not in the app window's page: when files are
    being written, ask in the app window and run *proceed* once nothing is being
    written any more, and return True. False, with nothing done, when no file is
    being written. *proceed* runs on the Qt thread. Callable from any thread."""
    with _saving_lock:
        if not _saving:
            return False
        _question_wanted.append(proceed)
    return True


def _saving_done(download: Any, failed: bool) -> None:
    global _save_failures
    with _saving_lock:
        if _saving.pop(download, None) is not None and failed:
            _save_failures += 1
        _cancel_requested.discard(download)
    _temp_files.pop(download, None)


def _open_temp_files(folders: tuple) -> set:
    """The Chromium download files in *folders* that this process holds open.
    Empty where ``/proc/self/fd`` cannot be read."""
    found: set = set()
    try:
        handles = os.listdir("/proc/self/fd")
    except OSError:
        return found
    real = {os.path.realpath(folder) for folder in folders}
    for handle in handles:
        try:
            path = os.readlink(os.path.join("/proc/self/fd", handle))
        except OSError:
            # The handle was closed after it was listed.
            continue
        head, tail = os.path.split(path)
        if head in real and tail.startswith(_QT_TEMP_PREFIX) and os.path.exists(path):
            found.add(path)
    return found


def _note_temp_files(download: Any, folders: tuple) -> None:
    """Remember as *download*'s the Chromium files in *folders* that are open now
    and are no other download's. A download that already has one gets no more."""
    _, files = _temp_files.setdefault(download, (folders, set()))
    if not files:
        known: set = set().union(*(taken for _, taken in _temp_files.values()))
        files.update(_open_temp_files(folders) - known)


def _remove_temp_files(download: Any) -> None:
    """Remove the files noted as *download*'s and forget them."""
    for path in _temp_files.pop(download, ((), ()))[1]:
        _remove_partial(path)


def _settle_wanted_question(window: Any, failed: bool) -> None:
    """Once nothing is being saved, run what a quit control left waiting; drop
    it instead when the last save *failed*. Qt thread only."""
    with _saving_lock:
        if _saving or not _question_wanted:
            return
        proceed = _question_wanted.pop()
        _question_wanted.clear()
    if not failed:
        _ask_before_closing(window.uid, proceed)


def _qt_cancel(download: Any) -> None:
    """Cancel *download* from the Qt thread and remove the file its data was
    collected in; forget a download that no longer exists."""
    if download in _temp_files:
        _note_temp_files(download, _temp_files[download][0])
        _remove_temp_files(download)
    try:
        download.cancel()
    except RuntimeError:
        _saving_done(download, False)


def _safe_file_name(value: Any) -> str:
    """*value* as a bare file name: the last component of a string, without
    control characters or text direction overrides. "" when nothing usable is
    left."""
    if not isinstance(value, str):
        return ""
    name = value.replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(c for c in name
                   if unicodedata.category(c) != "Cc"
                   and not ("\u202a" <= c <= "\u202e" or "\u2066" <= c <= "\u2069")).strip()
    return "" if name in (".", "..") else name


def _fit_file_name(folder: str, name: str) -> str:
    """*name*, shortened so that *folder*'s file system can also hold the file
    Chromium writes first (``<name>.download``). The extension is kept."""
    try:
        longest = os.pathconf(folder, "PC_NAME_MAX")  # type: ignore[attr-defined]
    except (AttributeError, OSError, ValueError):
        longest = 255
    limit = longest - len(_QT_PARTIAL_SUFFIX)
    if len(name.encode("utf-8", "replace")) <= limit:
        return name
    stem, ext = os.path.splitext(name)
    if len(ext.encode("utf-8", "replace")) >= limit:
        stem, ext = name, ""
    room = limit - len(ext.encode("utf-8", "replace"))
    return stem.encode("utf-8", "replace")[:room].decode("utf-8", "ignore") + ext


def _qt_player_name(qt: Any, page: Any, url: str) -> str:
    """The ``data-download-name`` of the audio or video element on *page* that
    plays *url*, cleaned by _safe_file_name; "" when there is none or the page
    does not answer in time. Runs a nested Qt event loop while it waits."""
    loop = qt.QtCore.QEventLoop()
    answers: list = []

    def answered(value):
        answers.append(value)
        loop.quit()

    page.runJavaScript(
        "(Array.from(document.querySelectorAll('audio,video'))"
        f".find((m) => m.src === {json.dumps(url)})?.dataset.downloadName) || ''",
        answered)
    qt.QtCore.QTimer.singleShot(_QT_PAGE_ANSWER_MS, loop.quit)
    if not answers:
        loop.exec()
    return _safe_file_name(answers[0]) if answers else ""


def _qt_suggested_name(qt: Any, download: Any) -> str:
    """The file name to offer for *download*. A blob download the page gave no
    name (the built-in audio and video controls) takes the player's
    ``data-download-name``, or else gets the extension of its type."""
    name = download.downloadFileName()
    url = download.url()
    if url.scheme() != "blob":
        return name
    blob_id = url.path().rsplit("/", 1)[-1]
    if os.path.splitext(name)[0] != blob_id:
        return name
    named = _qt_player_name(qt, download.page(), url.toString())
    return named or blob_id + (mimetypes.guess_extension(download.mimeType()) or "")


def _qt_download_message(qt: Any, window: Any, text: str) -> None:
    """Show *text* in a warning box over *window*, without blocking."""
    box = qt.QMessageBox(qt.QMessageBox.Icon.Warning, window.windowTitle(), text,
                         parent=window)
    box.setTextFormat(qt.QtCore.Qt.TextFormat.PlainText)
    box.show()


def _qt_save_download(qt: Any, window: Any, download: Any) -> None:
    """Ask where to save *download* and start writing it there, or cancel it.
    A download that then fails is shown in a warning box."""
    folder = download.downloadDirectory()
    collected_in = (folder, os.environ.get("TMPDIR") or "/tmp")
    _note_temp_files(download, collected_in)
    name = _qt_suggested_name(qt, download)
    if not os.path.isdir(folder):
        folder = os.path.expanduser("~")
    path, _ = qt.QFileDialog.getSaveFileName(
        window, window.localization["global.saveFile"],
        os.path.join(folder, _fit_file_name(folder, name)))
    # The dialog runs its own event loop, in which the download can be destroyed.
    try:
        download.state()
    except RuntimeError:
        logger.debug("appface: a download was gone when its save dialog closed")
        _temp_files.pop(download, None)
        return
    if not path:
        _temp_files.pop(download, None)
        download.cancel()
        return
    _note_temp_files(download, collected_in)
    folder, name = os.path.split(path)
    timer = qt.QtCore.QTimer(window)
    cancelled = threading.Event()

    def finished():
        state = download.state().name
        # Qt does not finish a request it could still resume.
        if not (download.isFinished() or state == "DownloadInterrupted"):
            return
        with _saving_lock:
            if download not in _saving:
                return
        if state == "DownloadCancelled":
            # Chromium removes the partial file after it reports the cancel, so
            # the file stays counted until a later look finds it gone.
            partial = os.path.join(folder, name + _QT_PARTIAL_SUFFIX)
            if not cancelled.is_set():
                cancelled.set()
                return
            _remove_partial(partial)
            if os.path.exists(partial):
                return
        timer.stop()
        if state == "DownloadInterrupted":
            _remove_temp_files(download)
        _saving_done(download, state == "DownloadInterrupted")
        _settle_wanted_question(window, state == "DownloadInterrupted")
        if not download.isFinished():
            _qt_cancel(download)
        if state == "DownloadInterrupted":
            logger.warning("appface: a download could not be saved (%s)",
                           download.interruptReason().name)
            _qt_download_message(qt, window, f"Could not save {name}\nin {folder}\n\n"
                                 f"{download.interruptReasonString()}")

    def watch():
        try:
            download.state()
        except RuntimeError:
            # Destroyed before it finished: it counts as a save that failed.
            timer.stop()
            logger.warning("appface: a download was destroyed while it was being saved")
            _remove_temp_files(download)
            _saving_done(download, not cancelled.is_set())
            _settle_wanted_question(window, not cancelled.is_set())
            return
        finished()
        with _saving_lock:
            wanted = download in _cancel_requested
            proceed = _question_wanted.pop() if _question_wanted else None
            _question_wanted.clear()
        if proceed is not None:
            _ask_before_closing(window.uid, proceed)
        if wanted:
            _qt_cancel(download)

    download.setDownloadDirectory(folder)
    download.setDownloadFileName(name)
    download.isFinishedChanged.connect(finished)
    with _saving_lock:
        _saving[download] = name
    timer.timeout.connect(watch)
    timer.start(_QT_WATCH_MS)
    download.accept()


def _remove_partial(path: str) -> None:
    """Remove a file of a cancelled download, when it is still there."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning("appface: a cancelled download's partial file could not be "
                       "removed (%s, errno %s)", type(e).__name__, e.errno)


def _fix_qt_downloads() -> str:
    """Make pywebview's Qt backend save downloads.

    Its handler calls ``setPath``, which PyQt6's download request does not
    have, so every download is dropped. Replaces
    BrowserView.on_download_requested by one that offers the file's name in a
    save dialog, writes it where the user chose and shows why a write failed.
    Idempotent. Returns "" when the handler is in place and a short reason when
    it could not be installed; never raises. Call before webview.start(), on
    the thread that imports the Qt backend."""
    try:
        qt: Any = importlib.import_module("webview.platforms.qt")
        if not getattr(qt, "is_webengine", False):
            return "the Qt backend is not QtWebEngine"
        view_cls = qt.BrowserView
        if getattr(view_cls, _QT_DOWNLOAD_MARK, False):
            return ""
        for needed in (view_cls.on_download_requested, qt.QFileDialog,
                       qt.QMessageBox, qt.QtCore):
            if needed is None:
                raise AttributeError("the Qt backend lacks a download part")
    except Exception as e:
        return f"{type(e).__name__}: {e}"

    def _on_download(self, download):
        try:
            _qt_save_download(qt, self, download)
        except Exception as e:
            # Logs the exception type and errno only.
            logger.warning("appface: a download could not be saved (%s, errno %s)",
                           type(e).__name__, getattr(e, "errno", None))
            try:
                if download.state().name == "DownloadRequested":
                    _temp_files.pop(download, None)
                    download.cancel()
                _qt_download_message(qt, self, "Could not save the file.")
            except Exception as again:
                logger.warning("appface: the download failure could not be shown (%s)",
                               type(again).__name__)

    view_cls.on_download_requested = _on_download
    setattr(view_cls, _QT_DOWNLOAD_MARK, True)
    return ""


# The open "still being saved" question of the app window: [box, timer, proceed],
# or None.
_close_question: Optional[list] = None


def _ask_before_closing(window_uid: str, proceed: Callable[[], None]) -> None:
    """Ask in the app window *window_uid* whether to wait for the files being
    written or to quit anyway, without blocking the window. *proceed* runs once
    nothing is being written any more: after the saves completed (Wait, or no
    answer) or after they were cancelled (Quit anyway), or at once when nothing
    is being written now. A save that fails closes the question and *proceed*
    does not run. One question at a time: asking again while it is open, or after
    Wait, shows the same question and the newest *proceed* replaces the earlier
    one. Call on the Qt thread."""
    global _close_question
    if _close_question is not None:
        _close_question[2] = proceed
        _close_question[0].show()
        _close_question[0].raise_()
        return
    names, failed_before = saving_files()
    if not names:
        proceed()
        return
    qt: Any = importlib.import_module("webview.platforms.qt")
    window = qt.BrowserView.instances[window_uid]
    box = qt.QMessageBox(qt.QMessageBox.Icon.Question, window.windowTitle(),
                         saving_sentence(names), parent=window)
    box.setTextFormat(qt.QtCore.Qt.TextFormat.PlainText)
    wait = box.addButton("Wait", qt.QMessageBox.ButtonRole.AcceptRole)
    quit_anyway = box.addButton("Quit anyway", qt.QMessageBox.ButtonRole.DestructiveRole)
    box.setEscapeButton(wait)

    def cancel_all():
        with _saving_lock:
            downloads = list(_saving)
        for download in downloads:
            _qt_cancel(download)

    quit_anyway.clicked.connect(cancel_all)
    timer = qt.QtCore.QTimer(window)

    def look():
        global _close_question
        names_left, failed = saving_files()
        if names_left and failed == failed_before:
            return
        timer.stop()
        box.hide()
        asked, _close_question = _close_question, None
        if failed == failed_before and asked is not None:
            asked[2]()

    timer.timeout.connect(look)
    _close_question = [box, timer, proceed]
    box.show()
    timer.start(_QT_WATCH_MS)


def _is_network_path(path: str) -> bool:
    """Whether *path* is on a network location (a UNC path or a mapped network
    drive). Windows only; False elsewhere or when the drive type is unknown."""
    if sys.platform != "win32":
        return False
    if path.startswith("\\\\"):
        return True
    drive = ntpath.splitdrive(path)[0]
    if not drive:
        return False
    try:
        import ctypes
        return ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == 4
    except (AttributeError, OSError):
        return False


def _window_profile_dir() -> Optional[str]:
    """The folder inside the data folder where the app window keeps its login
    cookie, page storage and web cache, created when missing. None, with a
    logged warning, when the window cannot keep a profile there: the data folder
    cannot hold the folder, it is on a network drive (WebView2 does not support
    a profile there), or the Qt backend's cache cannot be moved into it. The
    caller then runs the window private. Never raises."""
    try:
        from localm.config import home_dir
        path = home_dir() / "app-window"
        if _is_network_path(str(path)):
            raise OSError(f"{path} is on a network drive")
        path.mkdir(parents=True, exist_ok=True)
        if not os.access(path, os.W_OK):
            raise PermissionError(f"{path} is not writable")
        if sys.platform.startswith("linux"):
            _confine_qt_profile(str(path))
        return str(path)
    except Exception:
        logger.warning("appface: could not set up the app window profile folder "
                       "app-window in the data folder; the window keeps no login "
                       "or page data after it closes", exc_info=True)
        return None


def _allow_window_downloads(webview) -> Optional[str]:
    """Turn on file downloads in the app window, so an ``<a download>`` click
    (chat export, saving an image or a coder result) opens a save dialog.
    pywebview cancels every download otherwise.

    Returns None on success, or a one-line description of why the setting could
    not be applied (a pywebview without the setting). Never raises."""
    try:
        webview.settings["ALLOW_DOWNLOADS"] = True
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return None


def _window_start_kwargs() -> dict:
    """The webview.start() arguments that decide where the app window keeps its
    profile: a folder in the data folder on Windows and Linux, private mode when
    that folder cannot be used. pywebview's macOS backend has no storage path
    option, so there the window keeps pywebview's own default store."""
    kwargs = {"icon": icon_path(), "private_mode": False}
    if sys.platform != "darwin":
        profile = _window_profile_dir()
        if profile is None:
            kwargs["private_mode"] = True
        else:
            kwargs["storage_path"] = profile
    if sys.platform.startswith("linux"):
        kwargs["gui"] = "qt"
    return kwargs


def _freeze_heap_for_exit() -> None:
    """With pythonnet loaded (Windows), collect garbage once and then take every
    object out of later collections. pythonnet's exit step runs dozens of full
    collections. Call only as the process ends."""
    if "pythonnet" in sys.modules:
        gc.collect()
        gc.freeze()


def run_native_window(url: str, name: str = "LocaLM", *,
                      hide_on_close: bool = True,
                      on_quit: Optional[Callable] = None,
                      server_stopped: Optional[threading.Event] = None) -> bool:
    """Open *url* in a native OS webview window, BLOCKING the calling thread
    for the lifetime of the app.

    MUST be called from the process's actual main thread: pywebview raises
    ``WebViewException`` unconditionally otherwise
    (``if threading.current_thread().name != 'MainThread'`` in
    webview/__init__.py, with no override flag). A caller that wants this AND has
    something else already occupying the main thread (the server, in gui/cli.py's
    fresh-launch path) must move that something else to its own background thread
    first.

    *hide_on_close* (default True - the fresh-launch, this-process-owns-the-
    server case): the window's own close button HIDES it instead of destroying
    it, matching this module's _StatusWindow/_WinTray behaviour, so a later
    show_native_window() (the tray/status "Open" action) can bring the SAME
    window back rather than needing a second webview.start() call, which has no
    free main thread to run on (the caller of show_native_window is the tray/Tk
    thread, never the main thread). The user's own "quit when the app window is
    closed" preference (config key desktop_window_quit_on_close, off by default)
    overrides this per close: when on, the window closes for real and *on_quit*
    (if given - the same action the tray's Stop button triggers) is invoked. Pass
    False for a window that owns no server of its own to keep alive (gui/cli.py's
    attach-to-an-already-running-instance path); it then closes normally on its
    own close button, with no hiding, no setting lookup and no on_quit. This
    function returns only once the window is genuinely destroyed - via
    close_native_window() (normally the server's own shutdown path, once it has
    genuinely stopped), the user's own close with the quit preference on, or
    hide_on_close=False's plain close - or the window fails to load at all.

    *server_stopped*, when given, is set by the caller once the server the
    window fronts has stopped or has begun to stop (the window's quit action),
    before it calls close_native_window(). When it is already set before the
    window's loop starts, no window is shown and True is returned at once, so
    the caller opens no browser tab for a stopped server either.

    Returns True only once the window actually LOADED the page, via pywebview's
    ``window.events.loaded`` (read through its .wait(timeout)). A helper thread
    waits for it for as long as the window loop runs, while the calling thread
    is busy inside the blocking webview.start() call; when the page loads, it
    enables the copy and paste shortcuts and brings the window to the
    foreground (not a window the user has closed to the tray). The event is
    read once more when the window loop returns, so a page that loaded as the
    loop ended still counts. Returns False whenever a real, loaded window
    cannot be confirmed (extra absent, WebView2/WebKitGTK missing or broken,
    window never loaded) so the caller can fall back to webbrowser.open. NEVER
    raises.
    """
    global _native_window
    if "pytest" in sys.modules:
        return False
    if not _native_window_allowed_by_preference():
        # desktop_window_mode="browser". Also covers the attach-to-a-running-
        # instance call site, which never calls native_window_available().
        return False
    try:
        import webview
    except ImportError:
        # Extra not installed - the expected, common case, not a failure.
        return False
    if server_stopped is not None and server_stopped.is_set():
        return True
    try:
        window = webview.create_window(name, url, width=1280, height=860,
                                       min_size=(760, 500), text_select=True)
    except Exception:
        logger.debug("appface: native window creation failed", exc_info=True)
        return False
    if window is None:
        return False

    hidden_by_user = threading.Event()
    _native_window_may_really_close.clear()

    def _quit_and_close():
        _native_window_may_really_close.set()
        if hide_on_close and on_quit is not None:
            # Off the closing-event's own thread, so the close is not blocked.
            threading.Thread(target=on_quit, daemon=True).start()
        window.destroy()

    def _on_closing():
        # False vetoes the close (args.Cancel = True), matching the
        # WM_DELETE_WINDOW override used elsewhere in this module.
        if _native_window_may_really_close.is_set():
            return True
        if hide_on_close:
            try:
                from localm.config import load_config
                quit_on_close = bool(
                    load_config().get("desktop_window_quit_on_close", False))
            except Exception:
                logger.debug("appface: reading desktop_window_quit_on_close "
                             "failed, defaulting to hide", exc_info=True)
                quit_on_close = False
            if not quit_on_close:
                hidden_by_user.set()
                window.hide()
                return False
        if saving_files()[0]:
            try:
                _ask_before_closing(window.uid, _quit_and_close)
                return False
            except Exception as e:
                logger.warning("appface: could not ask about the file being saved "
                               "(%s); closing", type(e).__name__)
        if hide_on_close and on_quit is not None:
            # Off the closing-event's own thread, so the close is not blocked.
            threading.Thread(target=on_quit, daemon=True).start()
        return True   # allow the real close

    window.events.closing += _on_closing

    loaded = {"v": False}
    loop_ended = threading.Event()

    def _watch_loaded():
        # window.show() also calls .Activate(); a plain WinForms .Show() on first
        # creation does not reliably take OS foreground focus for a window created
        # by a background-launched process. window.on_top is NOT toggled here: the
        # winforms backend sets TopMost with no thread marshaling, and calling it
        # from this background thread hangs the process.
        while not loop_ended.is_set():
            if not window.events.loaded.wait(timeout=1.0):
                continue
            loaded["v"] = True
            problem = _enable_clipboard_bindings(window)
            if problem:
                logger.warning("appface: copy and paste shortcuts could not be "
                               "enabled in the app window (%s); use the GUI's "
                               "own copy buttons", problem)
            if not hidden_by_user.is_set():
                try:
                    window.show()
                except Exception:
                    logger.debug("appface: native window foreground-activate "
                                 "failed (non-fatal)", exc_info=True)
            return

    threading.Thread(target=_watch_loaded, name="localm-webview-confirm",
                     daemon=True).start()
    start_kwargs = _window_start_kwargs()
    if start_kwargs.get("gui") == "qt":
        permission_problem = _fix_qt_clipboard()
        if permission_problem:
            logger.warning("appface: the app window's permission requests are not "
                           "answered (%s); the copy buttons may not work in it",
                           permission_problem)
        menu_problem = _fix_qt_edit_menu()
        if menu_problem:
            logger.warning("appface: the app window has no right-click menu (%s); "
                           "Ctrl+C, Ctrl+V and Ctrl+A still work in it", menu_problem)
        saving_problem = _fix_qt_downloads()
        if saving_problem:
            logger.warning("appface: the app window cannot save downloads (%s); "
                           "the Export button and other file saves will do "
                           "nothing in it", saving_problem)
    download_problem = _allow_window_downloads(webview)
    if download_problem:
        logger.warning("appface: downloads could not be enabled in the app "
                       "window (%s); the Export button and other file saves "
                       "will do nothing in it", download_problem)
    try:
        # One step under the lock close_native_window() reads under: either the
        # stop is seen here and no window is published, or the window is
        # published and a later close_native_window() destroys it. See
        # test_a_stop_racing_the_window_publish_neither_hangs_nor_stalls.
        with _native_window_lock:
            if server_stopped is not None and server_stopped.is_set():
                return True
            _native_window = window
        try:
            # Blocks until the window is destroyed. gui="qt" on Linux: pywebview
            # tries GTK first, and this project never installs the GTK extra, so
            # qt is the backend the `desktop` extra actually provides there.
            # Windows and macOS keep pywebview's default.
            webview.start(**start_kwargs)
        except Exception:
            logger.debug("appface: native window loop failed", exc_info=True)
            return False
        finally:
            _native_window = None
            # Registered after pythonnet's own exit step, so it runs first.
            atexit.register(_freeze_heap_for_exit)
            for download in list(_temp_files):
                _remove_temp_files(download)
        # Re-reads the event for a page that loaded since the helper last looked.
        return loaded["v"] or bool(window.events.loaded.wait(timeout=0))
    finally:
        loop_ended.set()


def show_native_window() -> bool:
    """Thread-safe: re-show (and foreground-activate) the currently open
    native window, for the tray/status "Open" action. Returns False - the
    caller should fall back to webbrowser.open - when no native window is
    active this run (this platform/launch used a browser tab instead, or the
    window failed to load in the first place). NEVER raises."""
    window = _native_window
    if window is None:
        return False
    try:
        window.show()
        return True
    except Exception:
        logger.debug("appface: show_native_window failed", exc_info=True)
        return False


def close_native_window() -> None:
    """Thread-safe: let the native window ACTUALLY close now (not just
    hide), so run_native_window's blocking webview.start() call finally
    returns and the process can exit. Call this once the server has
    genuinely stopped - never merely because the window was hidden. A no-op
    when no native window is active. NEVER raises."""
    with _native_window_lock:
        window = _native_window
    if window is None:
        return
    _native_window_may_really_close.set()
    try:
        window.destroy()
    except Exception:
        logger.debug("appface: close_native_window failed", exc_info=True)


def open_logs(logfile) -> None:
    """Open the server logfile in the OS default viewer (best-effort)."""
    try:
        if not logfile:
            return
        if sys.platform == "win32":
            import os
            procs.open_for_user(os.startfile, str(logfile))   # Windows-only (guarded above)
        else:
            procs.open_for_user(webbrowser.open, "file://" + str(logfile))
    except Exception:
        pass


class AppFace:
    """Handle for a running control surface; .close() tears it down. The base is a
    no-op used off Windows (until the Linux Tk window lands)."""

    def close(self) -> None:  # pragma: no cover - trivial
        pass


# Dark palette shared with the web GUI + launcher, so the window matches the app.
_BG = "#0f1115"
_BG_RAISED = "#161a21"
_BG_INPUT = "#1c212b"
_BORDER = "#262c38"
_TEXT = "#d7dde7"
_TEXT_DIM = "#8b94a5"
_ACCENT = "#4f9cf9"
_GREEN = "#3fb68b"
_RED = "#e25d5d"


class _StatusWindow(AppFace):
    """A small styled Tk status/control window (bundled stdlib Tk, no dependency).

    It shows ACCURATE startup progress ("Starting..." -> "Running") and, once
    ready, minimizes to the tray on Windows (hide_on_ready) or stays as a
    console-like status window with a live log tail on Linux. On an error it stays
    and shows the message in red instead of vanishing. Runs its own Tk mainloop in
    a dedicated thread; other threads update it through a queue polled via after().
    Fully guarded - a window failure must never take down the server.
    """

    def __init__(self, *, name, url, logfile=None, get_log_lines=None,
                 on_restart=None, on_stop=None, hide_on_ready=False):
        import queue as _queue
        self.name = name
        self.url = url
        self.logfile = logfile
        self.get_log_lines = get_log_lines
        self.on_restart = on_restart
        self.on_stop = on_stop
        self.hide_on_ready = hide_on_ready
        self._q = _queue.Queue()
        self._up = threading.Event()
        self._ok = False
        self._root = None
        self._thread = None
        self._autoscroll_on = True   # plain bool, NOT a tk.Variable (see _run)

    def start(self) -> bool:
        self._thread = threading.Thread(target=self._run, name="localm-status",
                                        daemon=True)
        self._thread.start()
        self._up.wait(timeout=4.0)
        return self._ok

    # thread-safe API (called from the server / preload threads)
    def set_status(self, text):
        self._q.put(("status", text))

    def set_ready(self):
        self._q.put(("ready", None))

    def set_error(self, text):
        self._q.put(("error", text))

    def show(self):
        """Re-show the window (from the tray). Thread-safe."""
        self._q.put(("show", None))

    def close(self):
        self._q.put(("close", None))

    # actions (run in the Tk thread)
    def _open(self):
        try:
            # Re-show the existing native window rather than opening a browser
            # tab; a second webview.start() has no free main thread. Falls back to
            # the browser when this run has no native window.
            if not show_native_window():
                procs.open_for_user(webbrowser.open, self.url)
        except Exception:
            pass

    def _copy(self):
        copy_to_clipboard(self.url)

    def _logs(self):
        try:
            lf = Path(self.logfile) if self.logfile else None
            if lf is not None and self.get_log_lines is not None:
                lines = self.get_log_lines() or []
                lf.parent.mkdir(parents=True, exist_ok=True)
                body = "\n".join(lines) if lines else "(no activity logged yet)"
                lf.write_text(f"LocaLM server log  -  {self.url}\n" + ("=" * 48)
                              + "\n" + body + "\n", encoding="utf-8")
            open_logs(lf)
        except Exception:
            pass

    def _restart(self):
        if self.on_restart:
            threading.Thread(target=self.on_restart, daemon=True).start()

    def _stop(self):
        if self.on_stop:
            threading.Thread(target=self.on_stop, daemon=True).start()

    def _toggle_autoscroll(self):
        self._autoscroll_on = not self._autoscroll_on
        try:
            self._as_btn.configure(
                text=f"autoscroll: {'on' if self._autoscroll_on else 'off'}")
        except Exception:
            pass

    def _run(self):
        try:
            import tkinter as tk
            root = tk.Tk()
        except Exception:
            # No Tk / no display: signal "up" so start() returns, as a no-op window.
            self._up.set()
            return
        self._root = root
        try:
            root.title(self.name)
            root.configure(bg=_BG)
            root.geometry("640x480")
            root.minsize(520, 380)
            if sys.platform == "win32":
                ip = icon_path()
                if ip:
                    try:
                        root.iconbitmap(ip)
                    except Exception:
                        pass

            header = tk.Frame(root, bg=_BG)
            header.pack(fill="x", padx=16, pady=(14, 4))
            tk.Label(header, text="LocaL", bg=_BG, fg=_TEXT, padx=0, bd=0,
                     font=("Segoe UI", 18, "bold")).pack(side="left")
            tk.Label(header, text="M", bg=_BG, fg=_ACCENT, padx=0, bd=0,
                     font=("Segoe UI", 18, "bold")).pack(side="left")

            self._status_lbl = tk.Label(root, text="Starting LocaLM...", bg=_BG,
                                        fg=_TEXT_DIM, anchor="w", justify="left",
                                        font=("Segoe UI", 11))
            self._status_lbl.pack(fill="x", padx=16)
            # Wrap the status text to the live label width rather than truncating.
            # wraplength follows resizes and does not change the packed width.
            self._status_lbl.bind(
                "<Configure>",
                lambda e: self._status_lbl.configure(
                    wraplength=max(200, e.width - 8)))
            self._addr_lbl = tk.Label(root, text="", bg=_BG, fg=_ACCENT, anchor="w",
                                      font=("Consolas", 10))
            self._addr_lbl.pack(fill="x", padx=16, pady=(2, 8))

            btns = tk.Frame(root, bg=_BG)
            btns.pack(fill="x", padx=16, pady=(0, 6))
            for label, cmd in (("Open", self._open), ("Copy", self._copy),
                               ("View logs", self._logs), ("Restart", self._restart),
                               ("Stop", self._stop)):
                tk.Button(btns, text=label, command=cmd, bd=0, bg=_BG_INPUT,
                          fg=_TEXT, activebackground=_BORDER, activeforeground=_TEXT,
                          padx=10, pady=4, font=("Segoe UI", 9)).pack(side="left",
                                                                      padx=(0, 6))

            wrap = tk.Frame(root, bg=_BORDER)
            wrap.pack(fill="both", expand=True, padx=16, pady=(2, 6))
            # wrap="word": long log lines break onto new lines and stay visible at
            # any window size. With wrap="none" the autoscroll also scrolls
            # horizontally to each line's tail.
            self._log = tk.Text(wrap, bg="#0b0d11", fg=_TEXT_DIM, bd=0,
                                font=("Consolas", 9), wrap="word", height=9,
                                state="disabled")
            self._log.pack(fill="both", expand=True, padx=1, pady=1)

            foot = tk.Frame(root, bg=_BG)
            foot.pack(fill="x", padx=16, pady=(0, 10))
            # A plain toggle button, not a tk.Variable: a Tk Variable held on the
            # instance is finalized by GC in the wrong thread at process exit.
            self._as_btn = tk.Button(foot, text="autoscroll: on",
                                     command=self._toggle_autoscroll, bd=0, bg=_BG,
                                     fg=_TEXT_DIM, activebackground=_BG,
                                     activeforeground=_TEXT, font=("Segoe UI", 8))
            self._as_btn.pack(side="left")

            # Closing the window never stops the server: hide to tray on Windows,
            # iconify (minimize) on Linux. Stop is the deliberate quit.
            root.protocol("WM_DELETE_WINDOW", self._on_x)
            self._ok = True
            self._up.set()
            root.after(150, self._poll)
            root.mainloop()
        except Exception:
            # The control window is layered on the server and must never stop it,
            # but the failure is logged rather than discarded.
            logger.debug("appface: control window failed to start", exc_info=True)
            self._up.set()

    def _on_x(self):
        try:
            if sys.platform == "win32":
                self._root.withdraw()
            else:
                self._root.iconify()
        except Exception:
            pass

    def _poll(self):
        root = self._root
        if root is None:
            return
        import queue as _queue
        try:
            while True:
                try:
                    kind, val = self._q.get_nowait()
                except _queue.Empty:
                    break
                if kind == "status":
                    self._status_lbl.configure(text=val, fg=_TEXT_DIM)
                elif kind == "ready":
                    self._status_lbl.configure(text="Running", fg=_GREEN)
                    self._addr_lbl.configure(text=self.url)
                    if self.hide_on_ready:
                        root.withdraw()   # Windows: minimize to the tray
                elif kind == "error":
                    self._status_lbl.configure(text=val, fg=_RED)
                    try:
                        root.deiconify(); root.lift()
                    except Exception:
                        pass
                elif kind == "show":
                    try:
                        root.deiconify(); root.lift(); root.focus_force()
                    except Exception:
                        pass
                elif kind == "close":
                    try:
                        root.destroy()
                    except Exception:
                        pass
                    finally:
                        # Drop every Tk reference so nothing is finalized by GC in
                        # the wrong thread at process exit.
                        self._root = self._log = self._status_lbl = None
                        self._addr_lbl = self._as_btn = None
                    return
            if self.get_log_lines is not None and self._log is not None:
                lines = self.get_log_lines() or []
                self._log.configure(state="normal")
                self._log.delete("1.0", "end")
                self._log.insert("1.0", "\n".join(lines[-250:]))
                self._log.configure(state="disabled")
                if self._autoscroll_on:
                    self._log.see("end")
        except Exception:
            pass
        if self._root is not None:
            self._root.after(300, self._poll)


class _AppFaceHandle(AppFace):
    """Composite control surface: a status window (all platforms) plus a tray
    (Windows). set_status/set_ready/set_error drive the window; close() tears both
    down. All methods are guarded no-ops when a piece is absent."""

    def __init__(self, window, tray):
        self._window = window
        self._tray = tray

    def set_status(self, text):
        if self._window is not None:
            self._window.set_status(text)

    def set_ready(self):
        if self._window is not None:
            self._window.set_ready()

    def set_error(self, text):
        if self._window is not None:
            self._window.set_error(text)

    def close(self):
        for part in (self._tray, self._window):
            try:
                if part is not None:
                    part.close()
            except Exception:
                pass


def start_app_face(*, name: str = "LocaLM", url: str, logfile=None,
                   get_log_lines: Optional[Callable] = None,
                   on_restart: Optional[Callable] = None,
                   on_stop: Optional[Callable] = None,
                   show_window: bool = True) -> Optional[AppFace]:
    """Start the control surface for the running server: a styled status window
    (accurate startup progress; on Windows it hides to the tray when ready, on
    Linux it stays as a console-like status window), plus a native tray on Windows.

    Returns a handle with .close() + set_status/set_ready/set_error, or None if
    nothing could be shown. NEVER raises - a control-surface failure must not take
    down the server. *get_log_lines* feeds the live log tail and "View logs".
    With *show_window* False the status window is not created (the tray still is).
    """
    # Never spin up real UI (tray icon / Tk window) inside the test suite.
    if "pytest" in sys.modules:
        return None
    try:
        # Window FIRST, so the tray can re-open it (double-click / "Show LocaLM").
        window = _StatusWindow(name=name, url=url, logfile=logfile,
                               get_log_lines=get_log_lines, on_restart=on_restart,
                               on_stop=on_stop, hide_on_ready=False)
        win_ok = window.start() if show_window else False
        tray = None
        tray_ok = False
        if sys.platform == "win32":
            tray = _WinTray(name=name, url=url, logfile=logfile,
                            get_log_lines=get_log_lines, on_restart=on_restart,
                            on_stop=on_stop,
                            on_show=(window.show if win_ok else None))
            tray_ok = tray.start()
        # Hide to the tray on ready only when the tray is there to bring it back;
        # otherwise it stays visible.
        if win_ok and tray_ok:
            window.hide_on_ready = True
        if not win_ok and not tray_ok:
            return None
        return _AppFaceHandle(window if win_ok else None, tray if tray_ok else None)
    except Exception:
        # Best-effort: no control surface just means the server runs headless. Log
        # the failure so a missing tray/window is diagnosable, not silent.
        logger.debug("appface: control surface unavailable (start failed)",
                     exc_info=True)
        return None


# --------------------------------------------------------------------------- #
#  Windows tray icon (Win32 via ctypes, no dependency)                         #
# --------------------------------------------------------------------------- #

class _WinTray(AppFace):
    # menu command ids
    _ID_OPEN = 1001
    _ID_COPY = 1002
    _ID_LOGS = 1003
    _ID_RESTART = 1004
    _ID_STOP = 1005
    _ID_SHOW = 1006

    def __init__(self, *, name, url, logfile, on_restart, on_stop, get_log_lines=None,
                 on_show=None):
        self.name = name
        self.url = url
        self.logfile = logfile
        self.get_log_lines = get_log_lines
        self.on_restart = on_restart
        self.on_stop = on_stop
        self.on_show = on_show
        self._hwnd = None
        self._nid = None
        self._wndproc_ref = None   # keep the WINFUNCTYPE alive (Windows holds a raw ptr)
        self._ready = threading.Event()
        self._ok = False
        self._thread = None

    # ---- public ----
    def start(self) -> bool:
        self._thread = threading.Thread(target=self._run, name="localm-tray",
                                        daemon=True)
        self._thread.start()
        # Wait briefly for the icon to register so start_app_face can report success.
        self._ready.wait(timeout=3.0)
        return self._ok

    def close(self) -> None:
        try:
            import ctypes
            if self._hwnd:
                WM_CLOSE = 0x0010
                ctypes.windll.user32.PostMessageW(self._hwnd, WM_CLOSE, 0, 0)
        except Exception:
            pass

    # ---- actions ----
    def _open(self):
        try:
            # Re-show the existing native window rather than opening a browser
            # tab; a second webview.start() has no free main thread. Falls back to
            # the browser when this run has no native window.
            if not show_native_window():
                procs.open_for_user(webbrowser.open, self.url)
        except Exception:
            pass

    def _copy(self):
        copy_to_clipboard(self.url)

    def _logs(self):
        # Refresh the readable log from the current activity buffer (INFO+, no
        # chat content), then open it. Best-effort; never raises into the menu.
        try:
            lf = Path(self.logfile) if self.logfile else None
            if lf is not None and self.get_log_lines is not None:
                lines = self.get_log_lines() or []
                lf.parent.mkdir(parents=True, exist_ok=True)
                header = f"LocaLM server log  -  {self.url}\n" + ("=" * 48) + "\n"
                body = "\n".join(lines) if lines else "(no activity logged yet)"
                lf.write_text(header + body + "\n", encoding="utf-8")
            open_logs(lf)
        except Exception:
            pass

    def _restart(self):
        if self.on_restart:
            # Run off the message-loop thread so the menu closes first.
            threading.Thread(target=self.on_restart, daemon=True).start()

    def _stop(self):
        if self.on_stop:
            threading.Thread(target=self.on_stop, daemon=True).start()

    def _show(self):
        if self.on_show:
            self.on_show()

    def _dispatch(self, cmd_id: int):
        {
            self._ID_OPEN: self._open,
            self._ID_COPY: self._copy,
            self._ID_LOGS: self._logs,
            self._ID_RESTART: self._restart,
            self._ID_STOP: self._stop,
            self._ID_SHOW: self._show,
        }.get(cmd_id, lambda: None)()

    # ---- the Win32 plumbing (its own thread owns the window + message loop) ----
    def _run(self):
        import ctypes

        user32 = ctypes.windll.user32
        shell32 = ctypes.windll.shell32
        kernel32 = ctypes.windll.kernel32
        # TrackPopupMenu's internal message pump can trigger outgoing COM
        # calls (UI Automation/accessibility notifications for the popup),
        # and a thread with no COM apartment established raises
        # RPC_E_CANTCALLOUT_ININPUTSYNCCALL when that happens. STA (not MTA)
        # because this thread runs a real GetMessage/DispatchMessage loop.
        # Shared with run_native_window's identical need - see _com_init.
        ole32 = _com_init()
        try:
            self._run_message_loop(user32, shell32, kernel32)
        finally:
            _com_uninit(ole32)

    def _run_message_loop(self, user32, shell32, kernel32):
        from ctypes import wintypes
        import ctypes

        LRESULT = ctypes.c_ssize_t
        WM_APP = 0x8000
        WM_TRAY = WM_APP + 1
        WM_COMMAND = 0x0111
        WM_RBUTTONUP = 0x0205
        WM_LBUTTONDBLCLK = 0x0203
        WM_CONTEXTMENU = 0x007B
        WM_DESTROY = 0x0002
        WM_CLOSE = 0x0010
        NIM_ADD, NIM_DELETE = 0, 2
        NIF_MESSAGE, NIF_ICON, NIF_TIP = 0x01, 0x02, 0x04
        IMAGE_ICON = 1
        LR_LOADFROMFILE, LR_DEFAULTSIZE = 0x0010, 0x0040
        MF_STRING, MF_SEPARATOR = 0x0000, 0x0800
        TPM_RIGHTBUTTON = 0x0002

        class NOTIFYICONDATAW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("hWnd", wintypes.HWND),
                ("uID", wintypes.UINT),
                ("uFlags", wintypes.UINT),
                ("uCallbackMessage", wintypes.UINT),
                ("hIcon", wintypes.HICON),
                ("szTip", wintypes.WCHAR * 128),
            ]

        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT,
                                     wintypes.WPARAM, wintypes.LPARAM)

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [
                ("style", wintypes.UINT),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HANDLE),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
            ]

        # Correct 64-bit prototypes so pointers are not truncated.
        user32.DefWindowProcW.restype = LRESULT
        user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT,
                                          wintypes.WPARAM, wintypes.LPARAM]
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
        user32.LoadImageW.restype = wintypes.HANDLE
        user32.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR,
                                      wintypes.UINT, ctypes.c_int, ctypes.c_int,
                                      wintypes.UINT]
        shell32.Shell_NotifyIconW.restype = wintypes.BOOL

        def wndproc(hwnd, msg, wparam, lparam):
            if msg == WM_TRAY:
                if lparam in (WM_RBUTTONUP, WM_CONTEXTMENU):
                    self._show_menu(hwnd, user32, MF_STRING, MF_SEPARATOR,
                                    TPM_RIGHTBUTTON)
                elif lparam == WM_LBUTTONDBLCLK:
                    self._show()   # double-click brings the dashboard window back
                return 0
            if msg == WM_COMMAND:
                self._dispatch(int(wparam) & 0xFFFF)
                return 0
            if msg == WM_CLOSE:
                user32.DestroyWindow(hwnd)
                return 0
            if msg == WM_DESTROY:
                if self._nid is not None:
                    shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(self._nid))
                user32.PostQuitMessage(0)
                return 0
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._wndproc_ref = WNDPROC(wndproc)
        hinst = kernel32.GetModuleHandleW(None)
        cls = WNDCLASSW()
        cls.lpfnWndProc = self._wndproc_ref
        cls.hInstance = hinst
        cls.lpszClassName = "LocaLMTrayWindow"
        atom = user32.RegisterClassW(ctypes.byref(cls))
        if not atom:
            # Class may already exist from a prior run in-process; proceed anyway.
            pass

        hwnd = user32.CreateWindowExW(0, "LocaLMTrayWindow", self.name, 0,
                                      0, 0, 0, 0, None, None, hinst, None)
        if not hwnd:
            # CreateWindowExW returned NULL - no tray this run. Not fatal (the
            # server runs fine without a tray icon), but log so it is not silent.
            logger.debug("appface: tray window not created (CreateWindowExW "
                         "returned NULL); no tray icon this run")
            self._ready.set()
            return
        self._hwnd = hwnd

        hicon = 0
        ipath = icon_path()
        if ipath:
            hicon = user32.LoadImageW(None, ipath, IMAGE_ICON, 0, 0,
                                      LR_LOADFROMFILE | LR_DEFAULTSIZE)

        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = hwnd
        nid.uID = 1
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP
        nid.uCallbackMessage = WM_TRAY
        nid.hIcon = hicon
        nid.szTip = f"{self.name} - {self.url}"[:127]
        self._nid = nid
        self._ok = bool(shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(nid)))
        if not self._ok:
            # The window exists but the shell rejected the notify-icon add; log so
            # a missing tray icon is diagnosable rather than a silent no-op.
            logger.debug("appface: Shell_NotifyIconW(NIM_ADD) failed; tray icon "
                         "not shown this run")
        self._ready.set()

        # Message loop (owns this thread until WM_CLOSE / WM_DESTROY).
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def _show_menu(self, hwnd, user32, MF_STRING, MF_SEPARATOR, TPM_RIGHTBUTTON):
        import ctypes
        from ctypes import wintypes

        hmenu = user32.CreatePopupMenu()
        user32.AppendMenuW(hmenu, MF_STRING, self._ID_SHOW, "Show LocaLM")
        user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
        user32.AppendMenuW(hmenu, MF_STRING, self._ID_OPEN, "Open LocaLM")
        user32.AppendMenuW(hmenu, MF_STRING, self._ID_COPY, "Copy address")
        user32.AppendMenuW(hmenu, MF_STRING, self._ID_LOGS, "View logs")
        user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
        user32.AppendMenuW(hmenu, MF_STRING, self._ID_RESTART, "Restart")
        user32.AppendMenuW(hmenu, MF_STRING, self._ID_STOP, "Stop LocaLM")
        pt = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        # Required so the menu dismisses correctly when clicking elsewhere.
        user32.SetForegroundWindow(hwnd)
        user32.TrackPopupMenu(hmenu, TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, None)
        user32.PostMessageW(hwnd, 0x0000, 0, 0)  # WM_NULL: flush per Win32 docs
        user32.DestroyMenu(hmenu)
