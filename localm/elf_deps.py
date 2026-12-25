# SPDX-License-Identifier: AGPL-3.0-or-later
"""Minimal ELF64 little-endian ``DT_NEEDED`` reader, stdlib only, and the version of the
C++ library a file names.

Lets a caller ask "what shared libraries does this .so declare it needs"
without shelling out to ``readelf``/``objdump``/``ldd`` - none of which is
guaranteed present on every Linux distribution localm runs on."""

from __future__ import annotations

import ctypes
import json
import mmap
import re
import struct
import sys
from pathlib import Path
from typing import Optional

_ELF64_LSB = b"\x7fELF\x02\x01"
_SHT_DYNAMIC = 6
_DT_NULL = 0
_DT_NEEDED = 1

#: Debian's C++ library beside the engine, under a name no file asks for, and the newest
#: GLIBCXX version it has.
LIBSTDCXX, LIBSTDCXX_HAS = "libstdc++.so.6.0.30", (3, 4, 30)
#: The record ``setup_llama.older_glibc`` leaves beside the libraries it adapted.
ADAPTED = ".localm-adapted"
#: What ``std::ios_base::Init`` wrote; the C++ library may read it until the program ends.
_streams: list = []
_SYSTEM_FOLDERS = ("/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib")


def glibcxx(path: Path) -> tuple:
    """The newest GLIBCXX version the file at *path* names to the loader, as a tuple: for
    libstdc++ the newest it has, for another library the newest it needs. In a file without a
    dynamic section the newest anywhere in it. () for none, or a file that cannot be read."""
    try:
        with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            _, _, start, size = _dynamic_tables(data) or (0, 0, 0, len(data))
            text = data[start:start + size]
    except (OSError, ValueError):
        return ()
    found = re.findall(rb"GLIBCXX_(\d+(?:\.\d+)+)", text)
    return max((tuple(map(int, v.split(b"."))) for v in found), default=())


def system_glibcxx() -> tuple:
    """:func:`glibcxx` of the system's libstdc++, () when it is not in the usual folders."""
    return next((v for d in _SYSTEM_FOLDERS if (v := glibcxx(Path(d) / "libstdc++.so.6"))), ())


def open_cxx_library(folder: Path) -> None:
    """Make this process ready for the C++ libraries in *folder*; to be called before one of
    them is opened. Loads the C++ library setup put there while the system's was read and is
    older. Sets up std::cout and its like, once, when the record of the adapted files says that
    a library takes them to be. A C++ library that cannot be loaded is left to the opening of
    the engine, which fails with its name."""
    ours = folder / LIBSTDCXX
    try:
        if ours.is_file() and () < system_glibcxx() < LIBSTDCXX_HAS:
            ctypes.CDLL(str(ours), mode=ctypes.RTLD_GLOBAL)
        needed = json.loads((folder / ADAPTED).read_text(encoding="utf-8"))["streams"]
        if needed is True and not _streams:
            library = ctypes.CDLL("libstdc++.so.6", mode=ctypes.RTLD_GLOBAL)
            _streams.append(ctypes.create_string_buffer(64))
            library._ZNSt8ios_base4InitC1Ev(_streams[0])
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return


def open_libraries(folder: Path, folders: list) -> list[str]:
    """On Linux, open those libraries of *folders* that the ones in *folder* need and the
    system itself does not find: a program looks for the libraries of another one only in
    places known when it was started, or among the open ones. Returns what could not be
    opened. Does nothing on another system."""
    if not sys.platform.startswith("linux"):
        return []
    failed = []
    for name in dict.fromkeys(n for p in sorted(folder.glob("*.so*")) for n in needed_libraries(p)):
        path = next((d / name for d in folders if (d / name).is_file()), None)
        if path is None or (folder / name).exists():
            continue
        try:
            ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            try:
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
            except OSError as e:
                failed.append(str(e))
    return failed


def _dynamic_tables(data: bytes | mmap.mmap) -> Optional[tuple]:
    """``(offset, size, offset, size)`` of the dynamic section of the 64-bit little-endian ELF
    file *data* and of the string table it links to; None for any other file."""
    if len(data) < 64 or data[:6] != _ELF64_LSB:
        return None
    start, = struct.unpack_from("<Q", data, 0x28)
    size, count = struct.unpack_from("<HH", data, 0x3A)
    sections = (struct.unpack_from("<IIQQQQI", data, start + i * size) for i in range(count))
    try:
        dynamic = next(s for s in sections if s[1] == _SHT_DYNAMIC)
        strings = struct.unpack_from("<IIQQQQI", data, start + dynamic[6] * size)
        return (*dynamic[4:6], *strings[4:6])
    except (struct.error, OverflowError, StopIteration):
        return None


def needed_libraries(path: Path) -> list[str]:
    """The ``DT_NEEDED`` sonames a 64-bit little-endian ELF shared object at
    *path* declares, in file order.

    Returns ``[]`` for anything that is not shaped like one - a truncated
    file, a 32-bit or big-endian ELF (this project ships neither), or a
    non-ELF file entirely - rather than raising, so a caller scanning a
    directory of mixed files needs no filter of its own. The one thing this
    does NOT do is resolve whether a needed name is actually satisfied
    anywhere; that is a separate question for the caller.

    Uses each ``SHT_DYNAMIC`` section's own ``sh_link`` to find its string
    table, per the ELF spec, rather than guessing which ``SHT_STRTAB``
    section is ``.dynstr`` - a binary that also carries an unstripped
    ``.strtab`` symbol-name table would make that guess wrong."""
    try:
        with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return _needed(data)
    except (OSError, ValueError):
        return []


def _needed(data) -> list[str]:
    """The ``DT_NEEDED`` names of the ELF file *data*, [] for any other file."""
    tables = _dynamic_tables(data)
    if tables is None:
        return []
    d_off, d_size, strtab_off, strtab_size = tables
    entry_size = 16  # Elf64_Dyn: Sxword d_tag; union { Xword d_val; Addr d_ptr; }
    needed_offsets = []
    pos = d_off
    end = d_off + d_size
    while pos + entry_size <= end and pos + entry_size <= len(data):
        d_tag, d_val = struct.unpack_from("<qQ", data, pos)
        if d_tag == _DT_NULL:
            break
        if d_tag == _DT_NEEDED:
            needed_offsets.append(d_val)
        pos += entry_size

    names = []
    for rel in needed_offsets:
        start = strtab_off + rel
        if start >= strtab_off + strtab_size or start >= len(data):
            continue
        term = data.find(b"\x00", start, min(strtab_off + strtab_size, len(data)))
        if term == -1:
            continue
        names.append(data[start:term].decode("utf-8", "replace"))
    return names
