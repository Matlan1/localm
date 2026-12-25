# SPDX-License-Identifier: AGPL-3.0-or-later
"""Makes the libraries of a Linux x64 CUDA build load on a system with an older glibc.

The builds take a few functions under the names glibc 2.38 gave them. Older systems have the
same functions under older names: :func:`adapt` writes those into the library, in place and
with the same size. Nothing that computes is changed. A library that asks for anything else
newer raises :class:`Unknown`."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from pathlib import Path

from localm import elf_deps
from localm.setup_llama.download import ArtifactError
from localm.setup_llama.pins import _CUDA_LINUX_GLIBC_ADAPTED

RECORD = ".localm-adapted"

_BASE, _C99 = "GLIBC_2.2.5", "GLIBC_2.7"
#: Name in the library -> the older name and its version.
_OLDER = {**{f"__isoc23_{n}": (n, _BASE) for n in ("strtol", "strtoll", "strtoul", "strtoull")},
          **{f"__isoc23_{n}": (f"__isoc99_{n}", _C99) for n in ("sscanf", "fscanf")},
          "fmod": ("fmod", _BASE)}
#: Asks for a C++ library that sets up std::cout and its like by itself. Nothing calls it. A
#: library that also uses one of these streams ends with a crash on an older C++ library.
_STREAMS_SET_UP, _STREAMS_SET_UP_IN = "_ZSt21ios_base_library_initv", "GLIBCXX_3.4"
_STREAM = re.compile(r"_ZSt[345]w?(?:cout|cerr|clog|cin)")
_NEWEST = {"GLIBC": _CUDA_LINUX_GLIBC_ADAPTED, "GLIBCXX": elf_deps.LIBSTDCXX_HAS,
           "CXXABI": (1, 3, 13)}
_VERSION = re.compile(rb"(?:GLIBC|GLIBCXX|CXXABI)_\d+(?:\.\d+)+")
#: The libraries localm opens. The others belong to llama.cpp's own programs.
OPENED = re.compile(r"lib(?:ggml[\w.-]*|llama|mtmd)\.so[\d.]*")

_SECTION, _SYMBOL, _RELOCATION = "IIQQQQIIQQ", 24, 24
_DYNSYM, _RELA, _VERNEED, _VERSYM = 11, 4, 0x6FFFFFFE, 0x6FFFFFFF


class Unknown(ArtifactError):
    """A library that cannot be adapted."""


def _too_new(version: str) -> bool:
    family, _, number = version.partition("_")
    return family in _NEWEST and tuple(map(int, number.split("."))) > _NEWEST[family]


def _elf_hash(name: str) -> int:
    h = 0
    for c in name.encode():
        h = (h << 4) + c
        high = h & 0xF0000000
        h = (h ^ (high >> 24)) & ~high & 0xFFFFFFFF
    return h


class _Need:
    """One version a library asks of another: an entry of its version table."""

    def __init__(self, library: str, version: str, entry: int, text: int):
        self.library, self.version, self.entry, self.text = library, version, entry, text


class _Library:
    def __init__(self, data: bytes):
        self.data = bytearray(data)
        if data[:6] != b"\x7fELF\x02\x01" or self.read("H", 18)[0] != 62:
            raise Unknown("it is no library for x86-64")
        at, = self.read("Q", 40)
        size, count = self.read("HH", 58)
        self.sections = [self.read(_SECTION, at + i * size) for i in range(count)]
        self.symbols, needs, self.ids = map(self.section, (_DYNSYM, _VERNEED, _VERSYM))
        self.needs: dict[int, _Need] = {}
        if self.symbols and needs and self.ids:
            self.names, self.texts = (self.sections[s[6]] for s in (self.symbols, needs))
            self._read_needs(needs[4])

    def read(self, form: str, at: int) -> tuple:
        return struct.unpack_from("<" + form, self.data, at)

    def write(self, form: str, at: int, *values: int) -> None:
        struct.pack_into("<" + form, self.data, at, *values)

    def section(self, kind: int):
        return next((s for s in self.sections if s[1] == kind), None)

    def text(self, table: tuple, offset: int) -> str:
        at = table[4] + offset
        return self.data[at:self.data.index(b"\0", at)].decode()

    def _read_needs(self, at: int) -> None:
        while True:
            _, count, library, first, following = self.read("HHIII", at)
            entry = at + first
            for _ in range(count):
                _, _, number, version, step = self.read("IHHII", entry)
                self.needs[number] = _Need(self.text(self.texts, library),
                                           self.text(self.texts, version), entry, version)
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
        else:                                  # the older name is the end of the newer one
            self.write("I", place, at + len(name) - len(older))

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
            mine = [n for n in changed if n.text == old]
            if any(n.text == old for n in self.needs.values() if n not in changed):
                raise Unknown("a version text is used twice")
            new = {n.version for n in mine
                   if self.data.find(b"\0" + n.version.encode() + b"\0", start, end) < 0}
            size = len(self.text(self.texts, old))
            if len(new) > 1 or any(len(v) > size for v in new):
                raise Unknown("there is no room for a version text")
            self.data[start + old:start + old + size] = "".join(new).encode().ljust(size, b"\0")
        for n in changed:
            at = self.data.find(b"\0" + n.version.encode() + b"\0", start, end) + 1 - start
            self.write("I", n.entry, _elf_hash(n.version))
            self.write("I", n.entry + 8, at)


def adapt(data: bytes, opened: bool = True) -> tuple[bytes, list]:
    """*data*, a library, with the older names, and the functions renamed; *data* itself and []
    when it needs none. *opened*: localm opens it (:data:`OPENED`). Raises :class:`Unknown`."""
    try:
        lib = _Library(data)
        new = {number for number, n in lib.needs.items() if _too_new(n.version)}
        if not new:
            return data, []
        used, imports = lib.used(), list(lib.imports())
        wanted: dict = {number: {} for number in new}
        renamed = []
        for i, place, name, number in imports:
            if number not in new:
                continue
            if name in _OLDER:
                older, version = _OLDER[name]
                lib.rename(place, name, older)
                renamed.append(name)
            elif name == _STREAMS_SET_UP and i not in used and not (
                    opened and any(_STREAM.fullmatch(other) for _, _, other, _ in imports)):
                version = _STREAMS_SET_UP_IN
            else:
                raise Unknown(f"it needs {name} of {lib.needs[number].version}")
            wanted[number].setdefault(version, []).append(i)
        for number in new:
            if not wanted[number]:
                raise Unknown(f"it needs {lib.needs[number].version}")
            lib.ask_for(number, wanted[number])
        lib.write_needs([lib.needs[number] for number in new])
        left = next((v for v in _VERSION.findall(lib.data[lib.texts[4]:lib.texts[4] + lib.texts[5]])
                     if _too_new(v.decode())), None)
    except (struct.error, ValueError, IndexError) as e:
        raise Unknown(f"it cannot be read ({e})") from e
    if left:
        raise Unknown(f"it still names {left.decode()}")
    return bytes(lib.data), renamed


def adapt_folder(folder: Path, system: str) -> list:
    """:func:`adapt` every library in *folder* for a Linux with glibc *system*, and record the
    sha256 of each changed file before and after in :data:`RECORD`. Returns the functions
    renamed. Raises :class:`Unknown`, naming the file; the folder is then to be thrown away."""
    files, functions = {}, set()
    for path in sorted(p for p in folder.iterdir()
                       if p.is_file() and not p.is_symlink() and ".so" in p.name):
        data = path.read_bytes()
        if data[:4] != b"\x7fELF":
            continue
        opened = bool(OPENED.fullmatch(path.name))
        try:
            changed, renamed = adapt(data, opened)
            other = [n for n in elf_deps.needed_libraries(path) if opened
                     and (folder / n).exists() and not OPENED.fullmatch(n)]
            if other:
                raise Unknown(f"it opens {other[0]}")
        except Unknown as e:
            raise Unknown(f"{path.name} of the CUDA build cannot be adapted to this Linux (glibc "
                          f"{system}): {e}") from e
        if changed is data:
            continue
        temporary = path.with_name(path.name + ".new")
        temporary.write_bytes(changed)
        temporary.chmod(path.stat().st_mode)
        os.replace(temporary, path)
        files[path.name] = [hashlib.sha256(d).hexdigest() for d in (data, changed)]
        functions.update(renamed)
    (folder / RECORD).write_text(json.dumps(
        {"glibc": system, "functions": sorted(functions), "files": files}, indent=1),
        encoding="utf-8")
    return sorted(functions)


def adapted_for(folder) -> str:
    """The glibc version the engine in *folder* was adapted for, "" when it was not."""
    try:
        return str(json.loads((Path(folder) / RECORD).read_text(encoding="utf-8"))["glibc"])
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return ""
