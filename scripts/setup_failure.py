#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Why a setup step failed: keep the step's own output, name the cause, say what to do.

setup.bat and setup.sh run their uv steps through ``run``; installer/gui.py
imports :func:`classify`, :func:`describe` and :func:`record`. Standard library
only, so it works before localm is installed.

    setup_failure.py probe
    setup_failure.py run --log FILE --step NAME [--again] [--yes] [--no-offer] [--quiet] -- COMMAND ...

``run`` shows the command's output as it would appear without this script and
exits 0 when the command succeeded. When the log already exists or
$LOCALM_SETUP_REPAIR is set (setup is resuming or repairing), a `uv pip install`
or `uv sync` also gets `--reinstall-package` for every package in ./.venv whose
files are not all there (see :func:`repair_args`). On a failure it appends the output to the
log, prints what went wrong, and exits with what the caller should do next:
EXIT_AUTO, EXIT_ASK_YES, EXIT_ASK_NO, EXIT_STOP or EXIT_CERT.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

EXIT_AUTO = 10      # try once more without asking
EXIT_ASK_YES = 11   # ask "Try again?", Enter means yes
EXIT_ASK_NO = 12    # ask "Try again?", Enter means no
EXIT_STOP = 13      # the person stopped it
EXIT_CERT = 14      # try once with uv's own certificate list

STOP_CODES = (130, -2, 0xC000013A, 0xC000013A - (1 << 32))
NOT_RECORDED = "This step's output could not be recorded."
SCROLLED = "The beginning had scrolled off the screen."
MAX_KEPT = 200_000

_ACTIONS = {
    "stop": EXIT_STOP,
    "cert_unknown_issuer": EXIT_CERT,
    "download_broke": EXIT_AUTO,
    "server_no_answer": EXIT_AUTO,
    "offline": EXIT_ASK_YES,
    "server_not_found": EXIT_ASK_YES,
    "server_unreachable": EXIT_ASK_YES,
    "server_error": EXIT_ASK_YES,
    "file_in_use": EXIT_ASK_YES,
    "no_space": EXIT_ASK_YES,
    "no_permission": EXIT_ASK_YES,
}

_ERRNOS = {
    "win32": {"not_found": (11001, 11004), "refused": (10061,), "reset": (10053, 10054),
              "space": (112, 39), "in_use": (32, 5), "denied": (5,), "read_only": ()},
    "linux": {"not_found": (), "refused": (111,), "reset": (104,), "space": (28,),
              "in_use": (), "denied": (13,), "read_only": (30,)},
    "darwin": {"not_found": (), "refused": (61,), "reset": (54,), "space": (28,),
               "in_use": (), "denied": (13,), "read_only": (30,)},
}

# A title sequence's end marker is optional here, so a search never backs up over it.
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*\x07?|\x1b[@-_]")
_UV_HEADS = ("error: ", "  cause: ", "hint: ")


def _system(platform: str | None = None) -> str:
    platform = platform or sys.platform
    if platform.startswith("win"):
        return "win32"
    return "darwin" if platform == "darwin" else "linux"


def clean_text(raw: str) -> str:
    """*raw* terminal output as plain lines: colour and cursor codes removed, a
    redrawn line reduced to its last drawing, other control characters dropped."""
    lines = []
    for line in _ANSI.sub("", raw).split("\n"):
        line = line.rstrip("\r").rsplit("\r", 1)[-1]
        lines.append("".join(c for c in line if c == "\t" or ord(c) >= 32).rstrip())
    return "\n".join(lines).strip("\n")


def uv_lines(text: str) -> list:
    """uv's own error, cause and hint lines in *text*, each with its indented
    continuation lines joined on. Build backend output is not among them."""
    found: list = []
    open_line = False
    for line in text.splitlines():
        if line.startswith(_UV_HEADS):
            found.append(line.strip())
            open_line = True
        elif open_line and line.startswith("   ") and line.strip():
            found[-1] += " " + line.strip()
        else:
            open_line = False
    return found


def join_uv_lines(text: str) -> str:
    """*text* with every line uv broke put back together: a line starting with
    "error: ", "  cause: " or "hint: " takes on the indented lines that follow
    it."""
    lines: list = []
    open_line = False
    for line in text.splitlines():
        if line.startswith(_UV_HEADS):
            lines.append(line.rstrip())
            open_line = True
        elif open_line and line.startswith("   ") and line.strip():
            lines[-1] += " " + line.strip()
        else:
            lines.append(line)
            open_line = False
    return "\n".join(lines)


def _extended(path: Path) -> str:
    """*path* in the form Windows accepts past 260 characters."""
    text = os.path.abspath(path)
    if sys.platform != "win32" or text.startswith("\\\\?\\"):
        return text
    if text.startswith("\\\\"):
        return "\\\\?\\UNC\\" + text[2:]
    return "\\\\?\\" + text


def _state(info: Path) -> str:
    """The state of the installed package described by *info* (a .dist-info
    folder): "no-metadata", also when METADATA names no package and version;
    "no-record" when RECORD is absent, empty, zero bytes or no text, so uv cannot
    uninstall by it; "partial" when a file RECORD lists is
    missing or emptied; else "whole", also when a file cannot be read now."""
    try:
        with open(_extended(info / "METADATA"), encoding="utf-8", errors="replace") as metadata:
            head = metadata.read(4096).splitlines()
        if not all(any(re.match(rf"{key}:\s*\S", line) for line in head) for key in ("Name", "Version")):
            return "no-metadata"
    except FileNotFoundError:
        return "no-metadata"
    except OSError:
        pass  # cannot be read now: RECORD decides
    try:
        with open(_extended(info / "RECORD"), encoding="utf-8") as record:
            text = record.read()
        if not text.strip() or "\0" in text:
            return "no-record"
        rows = list(csv.reader(text.splitlines()))
    except FileNotFoundError:
        return "no-record"
    except (UnicodeError, csv.Error):
        return "no-record"
    except OSError:
        return "whole"
    for row in rows:
        if not row or not row[0] or row[0].endswith(".pyc"):
            continue
        try:
            size = os.stat(_extended(info.parent / row[0])).st_size
        except FileNotFoundError:
            return "partial"
        except (OSError, ValueError):
            continue
        if size == 0 and len(row) > 2 and row[2] not in ("", "0"):
            return "partial"
    return "whole"


def _package_name(info: Path) -> tuple:
    """``(name, version)`` from a .dist-info folder's name, the name as uv takes it."""
    name, _dash, version = info.name[:-len(".dist-info")].rpartition("-")
    return name.lower().replace("_", "-"), version


def _constraint_names(command: list) -> set:
    """The package names the ``-c`` constraints files of *command* pin."""
    names: set = set()
    for flag, value in zip(command, command[1:], strict=False):
        if flag != "-c":
            continue
        try:
            text = Path(value).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        names.update(_first(r"^\s*([A-Za-z0-9._-]+)", line).lower().replace("_", "-")
                     for line in text.splitlines() if line.strip())
    return names


#: What setup says before :func:`forget_args`, with the names of the packages after it.
FETCHED_AGAIN = "Files of these packages are missing or damaged, so they are downloaded again: "


def forget_args(repair: list) -> list:
    """What uv is run with to take the packages of *repair* (:func:`repair_args`) out of its
    store, where a file of the environment that was changed in place is the same file."""
    return ["cache", "clean", *(arg.partition("=")[2] for arg in repair)]


def repair_args(command: list, root: Path) -> list:
    """``--reinstall-package=NAME`` for each package in *root*/.venv that is only
    partly there, when *command* is ``uv pip install`` or ``uv sync``; else [].
    uv counts such a package as installed and would leave it so. A RECORD that says
    nothing is deleted, as uv refuses to replace a package with one. A leftover
    .dist-info folder (no METADATA, or no RECORD beside a whole copy of the same
    package) is removed first, and not named beside a whole copy. In an install constrained with ``-c``, the pinned packages,
    rocm packages and local builds (``+`` versions) are left out: their index is
    not named by that command."""
    if command[1:2] != ["sync"] and command[1:3] != ["pip", "install"]:
        return []
    pinned = _constraint_names(command)
    args = []
    for site in [root / ".venv" / "Lib" / "site-packages",
                 *sorted(root.glob(".venv/lib/python3*/site-packages"))]:
        found = [(info, *_package_name(info), _state(info))
                 for info in sorted(site.glob("*.dist-info"))]
        whole = {name for _info, name, _version, state in found if state == "whole"}
        for info, name, version, state in found:
            if not name or state == "whole":
                continue
            if pinned and (name in pinned or name.startswith("rocm") or "+" in version):
                continue
            if state == "no-metadata" or (state == "no-record" and name in whole):
                shutil.rmtree(_extended(info), ignore_errors=True)
                if name in whole and not os.path.exists(_extended(info)):
                    continue
            elif state == "no-record" and os.path.exists(_extended(info / "RECORD")):
                os.unlink(_extended(info / "RECORD"))
            args.append(f"--reinstall-package={name}")
    return args


def classify(text: str, code: int, platform: str | None = None) -> str:
    """The cause id of a failed uv command from its output *text* and exit
    *code* on *platform* (default: this one). Returns "unknown" when nothing
    in uv's own lines names a cause."""
    if code in STOP_CODES:
        return "stop"
    system = _system(platform)
    numbers = _ERRNOS[system]
    blob = "\n".join(uv_lines(text))

    def has(*needles: str) -> bool:
        return any(needle in blob for needle in needles)

    def errno(kind: str) -> bool:
        return any(f"(os error {n})" in blob for n in numbers[kind])

    if (any("build" in name for name in re.findall(r"Call to `([^`]*)` failed", blob))
            or has("Build failures usually indicate")):
        return "build"
    if has("invalid peer certificate: UnknownIssuer"):
        return "cert_unknown_issuer"
    if has("invalid peer certificate"):
        return "cert"
    if has("network was disabled"):
        return "offline"
    if has("dns error") or errno("not_found"):
        return "server_not_found"
    if has("client error (Connect)") or errno("refused"):
        return "server_unreachable"
    if has("operation timed out") and has("Failed to fetch"):
        return "server_no_answer"
    if has("end of file before message length", "error decoding response body",
           "network timeout", "operation timed out") or errno("reset"):
        return "download_broke"
    if has("HTTP status client error (404"):
        return "file_missing"
    if has("HTTP status server error"):
        return "server_error"
    if has("401 Unauthorized", "403 Forbidden"):
        return "access_refused"
    if errno("in_use") and re.search(r"(?i)failed to (remove (file|directory)|persist)", blob):
        return "file_in_use"
    # Windows answers "access is denied" for a rename onto a file in use.
    if system == "win32" and errno("denied") and "failed to rename file" in blob:
        return "file_in_use"
    if errno("space"):
        return "no_space"
    if errno("read_only"):
        return "read_only"
    if errno("denied") and (system != "win32" or re.search(r"(?i)failed to (create|open)", blob)):
        return "no_permission"
    # A damaged file met while resolving is not a missing version.
    if has("No solution found when resolving") and not has("has an invalid package format",
                                                          "Failed to read from zip file"):
        return "no_version"
    if has("No interpreter found", "Failed to inspect Python interpreter",
           "No virtual environment or system Python installation found"):
        return "python"
    return "unknown"


def action(cause: str, again: bool = False) -> int:
    """What the caller does after *cause*; *again* is True when this command has
    already had its one try without asking."""
    code = _ACTIONS.get(cause, EXIT_ASK_NO)
    if again and code == EXIT_AUTO:
        return EXIT_ASK_YES
    if again and code == EXIT_CERT:
        return EXIT_ASK_NO
    return code


def _first(pattern: str, text: str) -> str:
    match = re.search(pattern, text)
    return match.group(1) if match else ""


def _package(blob: str) -> str:
    name = (_first(r"Failed to (?:build|download and build|download) `([^`]+)`", blob)
            or _first(r"there is no version of ([A-Za-z0-9._-]+)", blob)
            or _first(r"Because ([A-Za-z0-9._-]+) was not found", blob)
            or _first(r"(?:you require|depends on) (?!Python(?![\w.-]))([A-Za-z0-9][A-Za-z0-9._-]*)", blob))
    return re.split(r" @ |==", name)[0].strip().rstrip(".")


def _renamed_onto(blob: str) -> str:
    """The destination in "rename file from X to Y: ...", or ""."""
    at = blob.find("rename file from ")
    to = blob.find(" to ", at + 1) if at >= 0 else -1
    end = blob.find(": ", to + 4) if to >= 0 else -1
    return blob[to + 4:end] if end >= 0 else ""


def _error_path(blob: str) -> str:
    path = (_renamed_onto(blob)
            or _first(r"(?:remove (?:file|directory)|persist temporary file to|copy to|create directory|"
                   r"open file|write to file) `([^`]+)`", blob)
            or _first(r'at path "([^"]+)"', blob))
    return path[4:] if path.startswith("\\\\?\\") else path


def _holders(path: str) -> list:
    """Names of the programs that hold *path* (for a folder, any file under it),
    asked from the Windows Restart Manager. [] when it cannot tell."""
    if sys.platform != "win32" or not path:
        return []
    import ctypes
    from ctypes import wintypes as w

    class Unique(ctypes.Structure):
        _fields_ = [("pid", w.DWORD), ("start", w.FILETIME)]

    class Info(ctypes.Structure):
        _fields_ = [("process", Unique), ("app", w.WCHAR * 256), ("service", w.WCHAR * 64),
                    ("kind", ctypes.c_int), ("status", w.ULONG), ("session", w.DWORD),
                    ("restartable", w.BOOL)]

    try:
        target = Path(path)
        if target.is_dir():
            files = [str(p) for _n, p in zip(range(500), (p for p in target.rglob("*") if p.is_file()),
                                          strict=False)]
        else:
            files = [str(target)]
        if not files:
            return []
        rm = ctypes.WinDLL("rstrtmgr")
        session = w.DWORD()
        key = ctypes.create_unicode_buffer(33)
        if rm.RmStartSession(ctypes.byref(session), 0, key):
            return []
        try:
            array = (w.LPCWSTR * len(files))(*files)
            if rm.RmRegisterResources(session, len(files), array, 0, None, 0, None):
                return []
            needed, count, reason = w.UINT(0), w.UINT(0), w.DWORD(0)
            result = rm.RmGetList(session, ctypes.byref(needed), ctypes.byref(count), None,
                                  ctypes.byref(reason))
            if result != 234:  # ERROR_MORE_DATA: there are holders to list
                return []
            count = w.UINT(needed.value + 4)
            infos = (Info * count.value)()
            if rm.RmGetList(session, ctypes.byref(needed), ctypes.byref(count), infos,
                            ctypes.byref(reason)):
                return []
            return [info.app for info in infos[:count.value] if info.app]
        finally:
            rm.RmEndSession(session)
    except (OSError, ValueError):
        return []


def describe(cause: str, text: str, *, again: bool = False, yes: bool = False,
             offer: bool = True, platform: str | None = None) -> str:
    """What the person reads for *cause*. *again*: the one try without asking has
    been used. *yes*: no questions are asked. *offer*: setup itself offers the
    report next. Returns "" for "stop"."""
    system = _system(platform)
    lines = uv_lines(text)
    blob = "\n".join(lines)
    url = _first(r"(https?://[^\s`)\"']+)", blob)
    host = (urlsplit(url).hostname if url else "") or "the server"
    status = _first(r"\((\d{3}) [A-Za-z]", blob) or _first(r"(\d{3}) (?:Forbidden|Unauthorized)", blob)
    path = _error_path(blob)
    name = re.split(r"[\\/]", path.rstrip("\\/"))[-1] if path else "a file"
    folder = os.path.dirname(path) if path else "The folder"
    drive = (f"drive {path[:2]}" if system == "win32" and re.match(r"[A-Za-z]:", path)
             else "the disk")
    script = "report-issue.bat" if system == "win32" else "report-issue.sh"
    # A step that offers the report says it itself under --yes, so nothing is asked here.
    send = ("please send the report that setup offers next, it helps us fix this." if offer and not yes
            else "" if offer
            else f"please send a report with {script}, it helps us fix this.")
    go_on = "then run setup again." if yes else "then press Enter to go on."
    package = _package(blob) or "A package"

    def capital(sentence: str) -> str:
        return sentence[:1].upper() + sentence[1:]

    if cause == "stop":
        return ""
    if cause == "build":
        fix = "fix that and run setup again." if yes else "fix that and answer y."
        return (f"{package} could not be built. If the lines above mention a full disk or a lost "
                f"connection, {fix}" + (f" If not, {send}" if send else ""))
    if cause == "cert_unknown_issuer" and not again:
        why = (" (possibly a freshly-installed Windows that has not cached the real certificate yet)"
               if system == "win32" else "")
        return ("[i] Your system's certificate store did not verify a required download" + why
                + ". Falling back to uv's own verified certificate bundle ...")
    if cause in ("cert", "cert_unknown_issuer"):
        return "The server's certificate was refused. Check this computer's clock and your proxy."
    if cause == "offline":
        return f"uv is set to work offline. Turn that off, {go_on}"
    if cause == "server_not_found":
        return f"Setup cannot find {host}. Check your internet connection, VPN or proxy, {go_on}"
    if cause == "server_unreachable":
        return f"Setup cannot reach {host}. Check your internet connection, VPN or proxy, {go_on}"
    if cause == "server_no_answer":
        return f"{host} did not answer." if again else f"{host} did not answer. Trying once more."
    if cause == "download_broke":
        return ("The download broke off again." if again
                else "The download broke off. Trying once more; finished packages are kept.")
    if cause == "file_missing":
        return f"{host} does not have a file it should have."
    if cause == "server_error":
        return f"{capital(host)} has a problem ({status or 'server error'}). Try again in a while."
    if cause == "access_refused":
        return (f"{capital(host)} refused access ({status or 'not allowed'}). Check your package index "
                "or proxy settings.")
    if cause == "file_in_use":
        holders = _holders(path)
        return f"{holders[0] if holders else 'A program'} is holding {name}. Close it, {go_on}"
    if cause == "no_space":
        return f"No space left on {drive}. Free some space, {go_on}"
    if cause == "read_only":
        return f"{folder} is read-only."
    if cause == "no_permission":
        return f"Setup may not write to {folder}. Give yourself write access, {go_on}"
    if cause == "no_version":
        server = capital(host) if url else "The package server"
        return f"{server} has no version of {_package(blob) or 'a package'} for this system. {capital(send)}".rstrip()
    if cause == "python":
        why = next((line for line in lines if "nterpreter" in line or "Python" in line), "")
        return f"Python could not be used: {why.split(': ', 1)[-1]}".rstrip()
    shown = lines[-5:] or [line for line in text.splitlines() if line.strip()][-5:]
    if not shown:
        return "Setup does not recognise this error."
    return "Setup does not recognise this error. This is the error:\n" + "\n".join(
        "      " + line for line in shown)


def record(log: Path, step: str, code: int, cause: str, text: str) -> bool:
    """Append one failed step to *log*, lines uv broke joined again. Returns False
    when the file cannot be written."""
    text = join_uv_lines(text)
    entry = (f"=== setup step: {step}\n"
             f"when: {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}\n"
             f"exit code: {code}\n"
             f"cause: {cause}\n\n"
             f"{text[-MAX_KEPT:] if text else NOT_RECORDED}\n\n")
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8", errors="replace", newline="\n") as out:
            out.write(entry)
        return True
    except OSError:
        return False


class _Console:
    """The Windows console's screen buffer behind stderr."""

    def __init__(self) -> None:
        """Raises OSError when stderr is not a console."""
        import ctypes
        from ctypes import wintypes as w

        class Info(ctypes.Structure):
            _fields_ = [("size", w._COORD), ("cursor", w._COORD), ("attributes", w.WORD),
                        ("window", w.SMALL_RECT), ("maximum", w._COORD)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetStdHandle.restype = w.HANDLE
        kernel.GetConsoleScreenBufferInfo.argtypes = [w.HANDLE, ctypes.POINTER(Info)]
        kernel.ReadConsoleOutputCharacterW.argtypes = [w.HANDLE, w.LPWSTR, w.DWORD, w._COORD,
                                                       ctypes.POINTER(w.DWORD)]
        self._ctypes, self._w, self._kernel, self._info = ctypes, w, kernel, Info
        self._handle = kernel.GetStdHandle(w.DWORD(-12 & 0xFFFFFFFF))
        self.rows()

    def rows(self) -> list:
        """The buffer's rows from its top to the cursor, each as ``(text,
        goes_on)``; *goes_on* is True for a row filled to the right edge."""
        ctypes, w = self._ctypes, self._w
        info = self._info()
        if not self._kernel.GetConsoleScreenBufferInfo(self._handle, ctypes.byref(info)):
            raise OSError(ctypes.get_last_error(), "not a console")
        width = info.size.X
        rows: list = []
        buffer = ctypes.create_unicode_buffer(width + 1)
        count = w.DWORD()
        for y in range(info.cursor.Y + 1):
            self._kernel.ReadConsoleOutputCharacterW(self._handle, buffer, width, w._COORD(0, y),
                                                     ctypes.byref(count))
            row = buffer.value[:count.value].rstrip()
            rows.append((row, len(row) == width))
        return rows


def join_rows(rows: list) -> str:
    """The text of console *rows* from :meth:`_Console.rows`, wrapped rows joined."""
    text = "".join(row + ("" if goes_on else "\n") for row, goes_on in rows)
    return text.strip("\n")


def since(before: list, after: list) -> tuple:
    """``(rows, scrolled)``: the rows of *after* that were not yet on screen in
    *before*, found by the last two filled rows of *before*. *scrolled* is True
    when those rows are gone and all of *after* is returned."""
    filled = [row for row, _goes_on in before if row][-2:]
    if not filled:
        return after, False
    seen = [(i, row) for i, (row, _goes_on) in enumerate(after) if row]
    for at in range(len(seen) - len(filled), -1, -1):
        if [row for _i, row in seen[at:at + len(filled)]] == filled:
            return after[seen[at + len(filled) - 1][0] + 1:], False
    return after, True


def _pass_on(chunk: bytes) -> None:
    """Write *chunk* to stderr. A terminal that is gone is ignored, so the
    command's output keeps being read until it ends."""
    try:
        sys.stderr.buffer.write(chunk)
        sys.stderr.buffer.flush()
    except OSError:
        pass  # nothing is left to show it on; the record below still gets it


def _run_tee(command: list) -> tuple:
    """Run *command* with stderr read through a pipe and passed on as it comes."""
    process = subprocess.Popen(command, stderr=subprocess.PIPE)
    kept = bytearray()
    while True:
        chunk = process.stderr.read1(65536)
        if not chunk:
            break
        _pass_on(chunk)
        kept = (kept + chunk)[-4 * MAX_KEPT:]
    return process.wait(), clean_text(kept.decode("utf-8", "replace"))


def _open_terminal() -> tuple:
    """A new pseudo-terminal ``(master, slave)`` that leaves line ends as written.
    Raises OSError when none can be made."""
    import termios

    master, slave = os.openpty()
    try:
        attributes = termios.tcgetattr(slave)
        attributes[1] &= ~termios.OPOST
        termios.tcsetattr(slave, termios.TCSANOW, attributes)
    except termios.error as error:
        os.close(master)
        os.close(slave)
        raise OSError(str(error)) from error
    return master, slave


def _run_pty(command: list, master: int, slave: int) -> tuple:
    """Run *command* with only its stderr on the pseudo-terminal from
    :func:`_open_terminal`, passed on as it comes. Closes both ends."""
    import fcntl
    import select
    import termios

    def resize(*_ignored) -> None:
        try:
            fcntl.ioctl(master, termios.TIOCSWINSZ, fcntl.ioctl(2, termios.TIOCGWINSZ, b"\0" * 8))
        except OSError:
            pass  # the command keeps its earlier width; harmless, see test_relay_under_a_terminal

    resize()
    previous = signal.signal(signal.SIGWINCH, resize)
    kept = bytearray()
    try:
        process = subprocess.Popen(command, stderr=slave)
        os.close(slave)
        slave = -1
        while True:
            done = process.poll() is not None
            if not select.select([master], [], [], 0 if done else 0.1)[0]:
                if done:
                    break
                continue
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            _pass_on(chunk)
            kept = (kept + chunk)[-4 * MAX_KEPT:]
        return process.wait(), clean_text(kept.decode("utf-8", "replace"))
    finally:
        signal.signal(signal.SIGWINCH, previous)
        os.close(master)
        if slave >= 0:
            os.close(slave)


def _run_quiet(command: list) -> tuple:
    """Run *command* showing nothing; when it fails, show what it wrote."""
    done = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if done.returncode != 0:
        _pass_on(done.stderr)
    return done.returncode, clean_text(done.stderr.decode("utf-8", "replace"))


def run_recorded(command: list, quiet: bool = False) -> tuple:
    """``(exit code, text, scrolled)`` of *command*, shown as it would be without
    this script, or with *quiet* shown only when it fails. *text* is its output when it failed and could be read, else "".
    On a Windows console the command writes to the console itself and the text is
    read back from the screen; *scrolled* is True when its beginning was gone."""
    previous = signal.signal(signal.SIGINT, lambda *_ignored: None)
    try:
        if quiet:
            return (*_run_quiet(command), False)
        if sys.platform == "win32":
            try:
                console = _Console()
                before = console.rows()
            except OSError:
                return (*_run_tee(command), False)
            code = subprocess.call(command)
            if code == 0:
                return 0, "", False
            try:
                rows, scrolled = since(before, console.rows())
            except OSError:
                return code, "", False
            return code, join_rows(rows), scrolled
        if os.isatty(2):
            try:
                ends = _open_terminal()
            except OSError:
                return subprocess.call(command), "", False
            return (*_run_pty(command, *ends), False)
        return (*_run_tee(command), False)
    finally:
        signal.signal(signal.SIGINT, previous)


def _run(args: argparse.Namespace, command: list) -> int:
    program = shutil.which(command[0]) or command[0]
    repair: list = []
    if os.environ.get("LOCALM_SETUP_REPAIR") or os.path.isfile(args.log):
        repair = repair_args(command, Path.cwd())
        command = [*command, *repair]
    try:
        if repair:
            print("  " + FETCHED_AGAIN + ", ".join(forget_args(repair)[2:]), flush=True)
            run_recorded([program, *forget_args(repair)], quiet=True)
        code, text, scrolled = run_recorded([program, *command[1:]], args.quiet)
    except OSError as error:
        code, text, scrolled = 127, f"error: {command[0]} could not be started: {error.strerror}", False
        print(text, file=sys.stderr)
    if code == 0:
        return 0
    cause = classify(text, code)
    if cause == "stop":
        return EXIT_STOP
    if cause == "cert_unknown_issuer" and os.environ.get("UV_SYSTEM_CERTS", "false") == "false":
        args.again = True   # uv already uses its own certificate list
    kept = f"{SCROLLED}\n{text}" if scrolled and text else text
    written = record(Path(args.log), args.step, code, cause, kept)
    print()
    for line in describe(cause, text, again=args.again, yes=args.yes, offer=not args.no_offer).splitlines():
        print("  " + line)
    if not written or not text:
        print("  " + NOT_RECORDED)
    sys.stdout.flush()
    return action(cause, args.again)


def main(argv: list | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    command: list = []
    if "--" in argv:
        at = argv.index("--")
        argv, command = argv[:at], argv[at + 1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("probe", "run", "packages"))
    parser.add_argument("--site", default="")
    parser.add_argument("--log", default="")
    parser.add_argument("--step", default="")
    for flag in ("--again", "--yes", "--no-offer", "--quiet"):
        parser.add_argument(flag, action="store_true")
    args = parser.parse_args(argv)
    if args.what == "probe":
        return 0
    if args.what == "packages":
        for info in sorted(Path(args.site).glob("*.dist-info")):
            print(info.name, *_package_name(info), _state(info), sep="\t")
        return 0
    if not command:
        parser.error("run needs a command after --")
    return _run(args, command)


if __name__ == "__main__":
    raise SystemExit(main())
