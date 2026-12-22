# SPDX-License-Identifier: AGPL-3.0-or-later
"""A program in a terminal of its own that a test can close, with no window.

Windows: a pseudoconsole, which is what a terminal tab is; closing it sends the
console close event a closed terminal window sends. Elsewhere: a pseudo-terminal
whose closing hangs up the program's session.
"""

import os
import select
import subprocess
import sys
import threading


def _drain(fd, stop=None):
    """Read *fd* on a thread until it ends, or until the event *stop* is set.
    With *stop*, no read is waiting on *fd* once the thread has ended."""
    def read():
        try:
            while stop is None or not stop.is_set():
                if stop is not None and not select.select([fd], [], [], 0.05)[0]:
                    continue
                if not os.read(fd, 4096):
                    break
        except OSError:
            pass
    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    return thread


if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class _COORD(ctypes.Structure):
        _fields_ = [("X", wintypes.SHORT), ("Y", wintypes.SHORT)]

    class _STARTUPINFO(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR),
                    ("lpDesktop", wintypes.LPWSTR), ("lpTitle", wintypes.LPWSTR),
                    ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
                    ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD),
                    ("dwXCountChars", wintypes.DWORD), ("dwYCountChars", wintypes.DWORD),
                    ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                    ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD),
                    ("lpReserved2", ctypes.c_void_p), ("hStdInput", wintypes.HANDLE),
                    ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE)]

    class _STARTUPINFOEX(ctypes.Structure):
        _fields_ = [("StartupInfo", _STARTUPINFO), ("lpAttributeList", ctypes.c_void_p)]

    class _PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                    ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]

    def _check(ok):
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    class Terminal:
        def __init__(self, argv):
            k32 = self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = wintypes.HANDLE
            k32.CreatePipe.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                       wintypes.DWORD]
            k32.CloseHandle.argtypes = [handle]
            k32.CreatePseudoConsole.argtypes = [_COORD, handle, handle, wintypes.DWORD,
                                                ctypes.c_void_p]
            k32.CreatePseudoConsole.restype = ctypes.c_long
            k32.ClosePseudoConsole.argtypes = [ctypes.c_void_p]
            k32.InitializeProcThreadAttributeList.argtypes = [
                ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
            k32.UpdateProcThreadAttribute.argtypes = [
                ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p,
                ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
            k32.CreateProcessW.argtypes = [
                wintypes.LPCWSTR, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                wintypes.BOOL, wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR,
                ctypes.c_void_p, ctypes.c_void_p]
            k32.WaitForSingleObject.argtypes = [handle, wintypes.DWORD]
            k32.TerminateProcess.argtypes = [handle, wintypes.UINT]
            in_read, in_write, out_read, out_write = (handle() for _ in range(4))
            _check(k32.CreatePipe(ctypes.byref(in_read), ctypes.byref(in_write), None, 0))
            _check(k32.CreatePipe(ctypes.byref(out_read), ctypes.byref(out_write), None, 0))
            self._console = ctypes.c_void_p()
            status = k32.CreatePseudoConsole(_COORD(80, 25), in_read, out_write, 0,
                                             ctypes.byref(self._console))
            assert status == 0, f"CreatePseudoConsole failed: {status:#x}"
            k32.CloseHandle(in_read)
            k32.CloseHandle(out_write)
            self._input = in_write
            _drain(msvcrt.open_osfhandle(out_read.value, os.O_RDONLY))
            size = ctypes.c_size_t()
            k32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
            attributes = ctypes.create_string_buffer(size.value)
            _check(k32.InitializeProcThreadAttributeList(attributes, 1, 0, ctypes.byref(size)))
            _check(k32.UpdateProcThreadAttribute(
                attributes, 0, 0x00020016, self._console, ctypes.sizeof(ctypes.c_void_p),
                None, None))
            startup = _STARTUPINFOEX()
            startup.StartupInfo.cb = ctypes.sizeof(startup)
            startup.StartupInfo.dwFlags = 0x100    # std handles: the pseudoconsole's
            startup.lpAttributeList = ctypes.cast(attributes, ctypes.c_void_p)
            self._process = _PROCESS_INFORMATION()
            line = ctypes.create_unicode_buffer(subprocess.list2cmdline(argv))
            _check(k32.CreateProcessW(None, line, None, None, False, 0x00080000, None, None,
                                      ctypes.byref(startup), ctypes.byref(self._process)))

        def close(self):
            """Close the terminal."""
            if self._console:
                console, self._console = self._console, None
                self._k32.ClosePseudoConsole(console)
                self._k32.CloseHandle(self._input)

        def ended(self, seconds):
            """Whether the program in the terminal has ended within *seconds*."""
            return self._k32.WaitForSingleObject(self._process.hProcess,
                                                 int(seconds * 1000)) == 0

        def kill(self):
            if not self.ended(0):
                self._k32.TerminateProcess(self._process.hProcess, 1)
            self.close()

else:
    import fcntl
    import termios

    class Terminal:
        def __init__(self, argv):
            self._master, slave = os.openpty()
            self._proc = subprocess.Popen(
                argv, stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
                preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0))
            os.close(slave)
            self._stop = threading.Event()
            self._reader = _drain(self._master, self._stop)

        def close(self):
            """Close the terminal."""
            if self._master is not None:
                master, self._master = self._master, None
                # A read in progress would keep the terminal open.
                self._stop.set()
                self._reader.join(5)
                os.close(master)

        def ended(self, seconds):
            """Whether the program in the terminal has ended within *seconds*."""
            try:
                self._proc.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                return False
            return True

        def kill(self):
            self._proc.kill()
            self._proc.wait(timeout=10)
            self.close()
