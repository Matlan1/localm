# SPDX-License-Identifier: AGPL-3.0-or-later
"""Makes the libraries of a Linux build load on a system with an older glibc.

The builds take a few functions under the names glibc 2.38 gave them. Older systems have the
same functions under older names: :func:`adapt` writes those into the library, in place and
with the same size. Nothing that computes is changed. A library that asks for anything else
newer raises :class:`Unknown`."""

from __future__ import annotations

import hashlib
import json
import mmap
import re
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from localm import elf_deps
from localm.setup_llama.download import ArtifactError
from localm.setup_llama.pins import _CUDA_LINUX_GLIBC_ADAPTED

RECORD = elf_deps.ADAPTED

_C99 = "GLIBC_2.7"


def _older(base: str, c99: str) -> dict:
    """Name in the library -> the older name and its version. Both ends of the last pair end
    the program."""
    return {**{f"__isoc23_{n}": (n, base) for n in ("strtol", "strtoll", "strtoul", "strtoull")},
            **{f"__isoc23_{n}": (f"__isoc99_{n}", c99) for n in ("sscanf", "fscanf")},
            "fmod": ("fmod", base), "__cxa_call_terminate": ("_ZSt9terminatev", "GLIBCXX_3.4")}


#: ELF machine number (x86-64, ARM64) -> its older names.
_OLDER = {62: _older("GLIBC_2.2.5", _C99), 183: _older("GLIBC_2.17", "GLIBC_2.17")}
#: Asks for a C++ library that sets up std::cout and its like by itself. Nothing calls it. A
#: library that also uses one of these streams needs ``elf_deps.set_up_streams`` before it is
#: opened with an older C++ library.
_STREAMS_SET_UP, _STREAMS_SET_UP_IN = "_ZSt21ios_base_library_initv", "GLIBCXX_3.4"
_STREAM = re.compile(r"_ZSt[345]w?(?:cout|cerr|clog|cin)")
_NEWEST = {"GLIBCXX": elf_deps.LIBSTDCXX_HAS, "CXXABI": (1, 3, 13)}
_VERSION = re.compile(rb"(GLIBC|GLIBCXX|CXXABI)_(\d+(?:\.\d+)+)")
#: The libraries localm opens. The others belong to llama.cpp's own programs.
OPENED = re.compile(r"lib(?:ggml[\w.-]*|llama|mtmd|stable-diffusion)\.so[\d.]*")

_SECTION, _SYMBOL, _RELOCATION = "IIQQQQIIQQ", 24, 24
_DYNSYM, _RELA, _VERNEED, _VERSYM = 11, 4, 0x6FFFFFFE, 0x6FFFFFFF


class Unknown(ArtifactError):
    """A library that cannot be adapted."""


def _too_new(version: str, glibc: tuple) -> bool:
    """Whether a system with *glibc* lacks *version*."""
    known = _VERSION.fullmatch(version.encode())
    if not known:
        return version.startswith("GLIBC_ABI_")
    kind, number = known[1].decode(), tuple(map(int, known[2].split(b".")))
    return number > (glibc if kind == "GLIBC" else _NEWEST[kind])


def _elf_hash(name: str) -> int:
    h = 0
    for c in name.encode():
        h = (h << 4) + c
        high = h & 0xF0000000
        h = (h ^ (high >> 24)) & ~high & 0xFFFFFFFF
    return h


class _Library:
    """The tables of the library in *data*, a buffer that can be written."""

    def __init__(self, data):
        self.data = data
        older = _OLDER.get(self.read("H", 18)[0]) if data[:6] == b"\x7fELF\x02\x01" else None
        if older is None:
            raise Unknown("it is no library for x86-64 or ARM64")
        self.older = older
        at, = self.read("Q", 40)
        size, count = self.read("HH", 58)
        self.sections = [self.read(_SECTION, at + i * size) for i in range(count)]
        self.symbols, needs, self.ids = map(self.section, (_DYNSYM, _VERNEED, _VERSYM))
        self.needs: dict[int, SimpleNamespace] = {}     # what it asks of other libraries
        if self.symbols and needs and self.ids:
            self.names, self.texts = (self.sections[s[6]] for s in (self.symbols, needs))
            self._read_needs(needs[4])

    def read(self, form: str, at: int) -> tuple:
        return struct.unpack_from("<" + form, self.data, at)

    def write(self, form: str, at: int, *values: int) -> None:
        struct.pack_into("<" + form, self.data, at, *values)

    def section(self, kind: int) -> tuple:
        return next((s for s in self.sections if s[1] == kind), ())

    def text(self, table: tuple, offset: int) -> str:
        at = table[4] + offset
        end = self.data.find(b"\0", at)
        if end < 0:
            raise ValueError("a text without an end")
        return self.data[at:end].decode()

    def _read_needs(self, at: int) -> None:
        while True:
            _, count, library, first, following = self.read("HHIII", at)
            entry = at + first
            for _ in range(count):
                _, _, number, version, step = self.read("IHHII", entry)
                self.needs[number] = SimpleNamespace(
                    library=self.text(self.texts, library), entry=entry,
                    version=self.text(self.texts, version), text=version)
                entry += step
            if not following:
                return
            at += following

    def imports(self):
        """``(index, place, name, number of its version)`` of every name the library knows."""
        for i in range(self.symbols[5] // _SYMBOL):
            place = self.symbols[4] + i * _SYMBOL
            yield (i, place, self.text(self.names, self.read("I", place)[0]),
                   self.read("H", self.ids[4] + 2 * i)[0] & 0x7FFF)

    def used(self) -> set:
        """The indexes of the names that code or data of the library refers to."""
        return {self.read("Q", s[4] + i * _RELOCATION + 8)[0] >> 32 for s in self.sections
                if s[1] == _RELA and self.sections[s[6]] is self.symbols
                for i in range(s[5] // _RELOCATION)}

    def rename(self, place: int, name: str, older: str) -> None:
        at, = self.read("I", place)
        if len(older) == len(name):
            start = self.names[4] + at
            self.data[start:start + len(name)] = older.encode()
        elif name.endswith(older):
            self.write("I", place, at + len(name) - len(older))
        else:                                  # the library has the older name already
            start, size = self.names[4:6]
            there = self.data.find(b"\0" + older.encode() + b"\0", start, start + size)
            if there < 0:
                raise Unknown(f"it does not know {older}")
            self.write("I", place, there + 1 - start)

    def ask_for(self, number: int, wanted: dict) -> None:
        """Make version *number* the one its functions are *wanted* in (``{version: [index of a
        function]}``). With two, those of the second go to an entry the library already has."""
        need = self.needs[number]
        kept = _C99 if _C99 in wanted else next(iter(wanted))
        for version, functions in wanted.items():
            if version == kept:
                continue
            other = next((k for k, n in self.needs.items()
                          if (n.library, n.version) == (need.library, version)), None)
            if other is None:
                raise Unknown(f"{need.library} is not asked for {version}")
            for i in functions:
                self.write("H", self.ids[4] + 2 * i, other)
        need.version = kept

    def write_needs(self, changed: list) -> None:
        """Write the version of each *changed* need. Where the library has no text for it, it
        takes the place of the text that is not needed any more; that text goes in any case."""
        start, end = self.texts[4], self.texts[4] + self.texts[5]
        for old in {n.text for n in changed}:
            new = "".join({n.version for n in changed if n.text == old and
                           self.data.find(b"\0" + n.version.encode() + b"\0", start, end) < 0})
            size = len(self.text(self.texts, old))
            if len(new) > size:
                raise Unknown("there is no room for a version text")
            self.data[start + old:start + old + size] = new.encode().ljust(size, b"\0")
        for n in changed:
            at = self.data.find(b"\0" + n.version.encode() + b"\0", start, end) + 1 - start
            self.write("I", n.entry, _elf_hash(n.version))
            self.write("I", n.entry + 8, at)


#: The oldest glibc a library is adapted to.
OLDEST = _CUDA_LINUX_GLIBC_ADAPTED


def adapt(data, glibc: tuple = _CUDA_LINUX_GLIBC_ADAPTED,
          also: Optional[dict] = None) -> tuple[Optional[list], bool]:
    """Give the library in *data*, a buffer that can be written, the older names for what a
    system with *glibc* lacks. Returns the
    functions renamed and whether the library takes the C++ streams to be set up; *also* adds
    ``{name: (older name, version)}`` pairs for this library; None in place
    of the list when it needs nothing and is as it was. Raises :class:`Unknown`, with *data* as
    far as it got."""
    try:
        lib = _Library(data)
        lib.older = {**lib.older, **(also or {})}
        new = {number for number, n in lib.needs.items() if _too_new(n.version, glibc)}
        if not new:
            return None, False
        used, imports = lib.used(), list(lib.imports())
        wanted: dict = {number: {} for number in new}
        renamed, streams = [], False
        for i, place, name, number in imports:
            if number not in new:
                continue
            if name in lib.older:
                older, version = lib.older[name]
                lib.rename(place, name, older)
                renamed.append(name)
            elif name == _STREAMS_SET_UP and i not in used:
                version = _STREAMS_SET_UP_IN
                streams = any(_STREAM.fullmatch(other) for _, _, other, _ in imports)
            else:
                raise Unknown(f"it needs {name} of {lib.needs[number].version}")
            wanted[number].setdefault(version, []).append(i)
        for number in new:
            if not wanted[number]:
                raise Unknown(f"it needs {lib.needs[number].version}")
            lib.ask_for(number, wanted[number])
        lib.write_needs([lib.needs[number] for number in new])
        left = next((v[0].decode() for v in _VERSION.finditer(
            lib.data, lib.texts[4], lib.texts[4] + lib.texts[5]) if _too_new(v[0].decode(), glibc)), None)
    except (struct.error, OverflowError, ValueError, IndexError) as e:
        raise Unknown(f"it cannot be read ({e})") from e
    if left:
        raise Unknown(f"it still names {left}")
    return renamed, streams


def adapt_folder(folder: Path, system: str) -> list:
    """:func:`adapt` every library in *folder* for a Linux with glibc *system*, and record the
    sha256 of each changed file before and after in :data:`RECORD` (none changed: no record), with "streams": whether
    one that localm opens takes the C++ streams to be set up. Returns the functions
    renamed. Raises :class:`Unknown`, naming the file; the folder is then to be thrown away."""
    files, functions, streams = {}, set(), False
    glibc = max(_CUDA_LINUX_GLIBC_ADAPTED, tuple(map(int, system.split(".")[:2])))
    for path in sorted(p for p in folder.iterdir()
                       if p.is_file() and not p.is_symlink() and ".so" in p.name):
        with path.open("rb") as file:
            if file.read(4) != b"\x7fELF":
                continue
        opened = bool(OPENED.fullmatch(path.name))
        try:
            with path.open("r+b") as file, mmap.mmap(file.fileno(), 0) as data:
                before = hashlib.sha256(data).hexdigest()
                renamed, sets_up = adapt(data, glibc)
                after = hashlib.sha256(data).hexdigest()
            other = [n for n in elf_deps.needed_libraries(path) if opened
                     and re.match(r"lib(?:llama|mtmd)\b", n) and not OPENED.fullmatch(n)]
            if other:
                raise Unknown(f"it opens {other[0]}")
        except Unknown as e:
            raise Unknown(f"{path.name} of the engine cannot be adapted to this Linux (glibc "
                          f"{system}): {e}") from e
        if renamed is None:
            continue
        files[path.name] = [before, after]
        functions.update(renamed)
        streams |= sets_up and opened
    if files:
        (folder / RECORD).write_text(json.dumps(
            {"glibc": system, "functions": sorted(functions), "streams": streams, "files": files}, indent=1),
            encoding="utf-8")
    return sorted(functions)


def adapted_for(folder) -> str:
    """The glibc version the engine in *folder* was adapted for, "" when it was not."""
    try:
        return str(json.loads((Path(folder) / RECORD).read_text(encoding="utf-8"))["glibc"])
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return ""
