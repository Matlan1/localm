# SPDX-License-Identifier: AGPL-3.0-or-later
"""Windows command lines: one a person typed, started as typed, and one a program
wrote, split the way the programs it names split it."""
from __future__ import annotations

import re
import sys
from typing import Optional

# A word wrapped in single quotes, standing on its own.
_SINGLE_QUOTED_WORD = re.compile(r"""(?<!\S)'([^'"]*)'(?!\S)""")
_DOUBLE_QUOTED = re.compile(r'("[^"]*")')
_FIRST_WORD = re.compile(r'\s*(?:"([^"]*)"|(\S+))')


def windows_line(command: str) -> str:
    """*command*, a line a person typed, as it is handed to Windows: unchanged,
    except that a word wrapped in single quotes, outside double quotes, is
    wrapped in double quotes."""
    parts = _DOUBLE_QUOTED.split(command)
    parts[::2] = [_SINGLE_QUOTED_WORD.sub(r'"\1"', part) for part in parts[::2]]
    return "".join(parts)


def first_word(line: str) -> str:
    """The program *line* starts with, without its double quotes, "" for an
    empty line."""
    found = _FIRST_WORD.match(line)
    return (found.group(1) or found.group(2) or "") if found else ""


def is_batch(program: str) -> bool:
    """True when *program* is a Windows batch file by its name."""
    return program.lower().endswith((".bat", ".cmd"))


def split_windows_rules(line: str) -> Optional[list]:
    """*line* split into arguments by ``CommandLineToArgvW``; None when it fails or
    on any other platform than Windows. An empty line splits into the running
    program's path."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    shell32.CommandLineToArgvW.restype = ctypes.POINTER(wintypes.LPWSTR)
    shell32.CommandLineToArgvW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    count = ctypes.c_int(0)
    argv = shell32.CommandLineToArgvW(line, ctypes.byref(count))
    if not argv:
        return None
    try:
        return [argv[i] for i in range(count.value)]
    finally:
        kernel32.LocalFree(ctypes.cast(argv, wintypes.HLOCAL))
