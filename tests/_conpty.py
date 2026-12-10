# SPDX-License-Identifier: AGPL-3.0-or-later
"""Drive a console program in a Windows pseudo console (ConPTY), the console a
terminal such as Windows Terminal gives it, where a ``\\x03`` sent as input is a
real Ctrl+C: the console raises CTRL_C_EVENT in every process attached to it.

Run as a script in its own process, so the Ctrl+C setting it enables for the
child is never changed in the caller:

    python tests/_conpty.py <steps.json> -- <command line...>

steps.json is a list of ``{"wait": "text", "timeout": 60}`` (wait until the
screen text holds *text*; on a timeout the remaining steps are skipped),
``{"send": "text"}`` and ``{"sleep": seconds}``. Prints one JSON object:
``{"text": <screen text, escape sequences removed>, "exit": <exit code or null
when it was still running and was ended>, "timed_out": <the text waited for, or
null>}``. Windows only.
"""

from __future__ import annotations

import ctypes
import json
import re
import subprocess
import sys
import threading
import time
from ctypes import wintypes

# Cursor-forward by n columns, which the pseudo console writes for a run of n spaces.
_CUF = re.compile(r"\x1b\[(\d*)C")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[()][0-9A-Za-z]|\x1b[=>]")


class _COORD(ctypes.Structure):
    _fields_ = [("X", wintypes.SHORT), ("Y", wintypes.SHORT)]


class _STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR),
                ("lpDesktop", wintypes.LPWSTR), ("lpTitle", wintypes.LPWSTR),
                ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
                ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD),
                ("dwXCountChars", wintypes.DWORD), ("dwYCountChars", wintypes.DWORD),
                ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD),
                ("lpReserved2", ctypes.c_void_p), ("hStdInput", wintypes.HANDLE),
                ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE)]


class _STARTUPINFOEXW(ctypes.Structure):
    _fields_ = [("StartupInfo", _STARTUPINFOW), ("lpAttributeList", ctypes.c_void_p)]


class _PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]


_PSEUDOCONSOLE_ATTR = 0x00020016
_EXTENDED_STARTUPINFO_PRESENT = 0x00080000
_STARTF_USESTDHANDLES = 0x100


def _run(steps: list, cmdline: str) -> dict:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreatePseudoConsole.argtypes = [_COORD, wintypes.HANDLE, wintypes.HANDLE,
                                        wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    k32.CreatePseudoConsole.restype = ctypes.c_long
    k32.ClosePseudoConsole.argtypes = [wintypes.HANDLE]
    k32.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t)]
    k32.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]

    in_r, in_w = wintypes.HANDLE(), wintypes.HANDLE()
    out_r, out_w = wintypes.HANDLE(), wintypes.HANDLE()
    if not (k32.CreatePipe(ctypes.byref(in_r), ctypes.byref(in_w), None, 0)
            and k32.CreatePipe(ctypes.byref(out_r), ctypes.byref(out_w), None, 0)):
        raise OSError(ctypes.get_last_error(), "CreatePipe")
    hpc = wintypes.HANDLE()
    hr = k32.CreatePseudoConsole(_COORD(160, 60), in_r, out_w, 0, ctypes.byref(hpc))
    if hr != 0:
        raise OSError(hr, "CreatePseudoConsole")
    k32.CloseHandle(in_r)
    k32.CloseHandle(out_w)

    size = ctypes.c_size_t()
    k32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
    attrs = ctypes.create_string_buffer(size.value)
    if not (k32.InitializeProcThreadAttributeList(attrs, 1, 0, ctypes.byref(size))
            and k32.UpdateProcThreadAttribute(attrs, 0, _PSEUDOCONSOLE_ATTR, hpc,
                                              ctypes.sizeof(wintypes.HANDLE), None, None)):
        raise OSError(ctypes.get_last_error(), "proc thread attribute")
    si = _STARTUPINFOEXW()
    si.StartupInfo.cb = ctypes.sizeof(_STARTUPINFOEXW)
    # Null standard handles: the child uses the pseudo console's, not this
    # process's own (redirected) ones.
    si.StartupInfo.dwFlags = _STARTF_USESTDHANDLES
    si.lpAttributeList = ctypes.cast(attrs, ctypes.c_void_p)
    pi = _PROCESS_INFORMATION()
    # The child inherits this process's "ignore Ctrl+C" flag; clear it so the
    # child handles Ctrl+C the way it does in a terminal.
    k32.SetConsoleCtrlHandler(None, False)
    if not k32.CreateProcessW(None, ctypes.create_unicode_buffer(cmdline), None, None,
                              False, _EXTENDED_STARTUPINFO_PRESENT, None, None,
                              ctypes.byref(si), ctypes.byref(pi)):
        raise OSError(ctypes.get_last_error(), "CreateProcessW")

    raw = bytearray()
    lock = threading.Lock()

    def reader():
        buf = ctypes.create_string_buffer(65536)
        n = wintypes.DWORD()
        while k32.ReadFile(out_r, buf, 65536, ctypes.byref(n), None) and n.value:
            with lock:
                raw.extend(buf.raw[:n.value])

    threading.Thread(target=reader, daemon=True).start()

    def text() -> str:
        with lock:
            s = _CUF.sub(lambda m: " " * int(m.group(1) or 1), raw.decode("utf-8", "replace"))
            return _ANSI.sub("", s)

    timed_out = None
    for st in steps:
        if "wait" in st:
            end = time.monotonic() + st.get("timeout", 60)
            while st["wait"] not in text() and time.monotonic() < end:
                time.sleep(0.1)
            if st["wait"] not in text():
                timed_out = st["wait"]
                break
            time.sleep(0.4)
        elif "send" in st:
            data = st["send"].encode("utf-8")
            n = wintypes.DWORD()
            k32.WriteFile(in_w, data, len(data), ctypes.byref(n), None)
        elif "sleep" in st:
            time.sleep(st["sleep"])

    still = k32.WaitForSingleObject(pi.hProcess, 10000) != 0
    code = wintypes.DWORD()
    k32.GetExitCodeProcess(pi.hProcess, ctypes.byref(code))
    if still:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pi.dwProcessId)],
                       capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    time.sleep(0.5)
    k32.ClosePseudoConsole(hpc)
    time.sleep(0.3)
    return {"text": text(), "exit": None if still else code.value, "timed_out": timed_out}


def drive(steps: list, argv: list, timeout: float = 300, env: dict | None = None) -> dict:
    """Run *argv* in a pseudo console through *steps* in a separate Python
    process and return its result object (see the module docstring). *env*
    is the environment of that process and of *argv* (None: this one's)."""
    import os
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                     encoding="utf-8") as f:
        json.dump(steps, f)
    try:
        out = subprocess.run([sys.executable, __file__, f.name, "--", *argv],
                             capture_output=True, timeout=timeout, env=env,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    finally:
        os.unlink(f.name)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.decode("utf-8", "replace"))
    return json.loads(out.stdout.decode("utf-8"))


if __name__ == "__main__":
    sep = sys.argv.index("--")
    with open(sys.argv[1], encoding="utf-8") as fh:
        result = _run(json.load(fh), subprocess.list2cmdline(sys.argv[sep + 1:]))
    sys.stdout.write(json.dumps(result))
