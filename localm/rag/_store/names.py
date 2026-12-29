# SPDX-License-Identifier: AGPL-3.0-or-later
"""Under which name a collection has a file whose path is spelled differently on the
disk. Spellings that differ only in upper and lower case are candidates; the file
system says whether they are one file."""

from __future__ import annotations

import os
import unicodedata
from typing import Iterable

from localm.pathsafe import is_unc_or_device_path


def _fold(path: str) -> str:
    return unicodedata.normalize("NFC", path).casefold()


def _is_name(path) -> bool:
    """Whether *path* is one the disk may be asked about: no upload, no share."""
    return (isinstance(path, str) and not path.startswith("upload:")
            and not is_unc_or_device_path(path))


def _groups(names: Iterable[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name in names:
        out.setdefault(_fold(name), []).append(name)
    return out


class Names:
    """The names a collection knows: *files*, documents and removed ones, and
    *folders*, its folder list, each in the order they came in."""

    def __init__(self, files: Iterable[str], folders: Iterable[str]):
        self._files = {f: None for f in files if _is_name(f)}
        self._file_groups = _groups(self._files)
        known = {f: None for f in folders if _is_name(f)}
        for f in self._files:
            above = os.path.dirname(f)
            while above not in known and above != os.path.dirname(above):
                known[above] = None
                above = os.path.dirname(above)
        self._folder_groups = _groups(known)
        self._known: dict[str, str] = {}
        self._same: dict[tuple[str, str], bool] = {}
        self._listed: dict[str, frozenset] = {}

    def folder(self, found: str) -> str:
        """The name of the folder *found*, a resolved path: the first known spelling
        of it, else its own name in the folder above."""
        if found not in self._known:
            above, name = os.path.split(found)
            if not name:
                return found
            self._known[found] = next(
                (k for k in self._folder_groups.get(_fold(found), ())
                 if k == found or self._is_same(k, found)),
                None) or os.path.join(self.folder(above), name)
        return self._known[found]

    def file(self, found: str) -> str:
        """The name of the file *found*, a resolved path: itself when it is known letter
        for letter, else the known spelling of it, else its own name in its folder."""
        if found in self._files:
            return found
        above, name = os.path.split(found)
        own = os.path.join(self.folder(above), name)
        if own in self._files:
            return own
        return next((k for k in self._file_groups.get(_fold(found), ())
                     if self._is_same_file(k, found)), own)

    def doubles(self) -> list[tuple[str, str]]:
        """``(first, second)`` for each two known names of one file."""
        return [(first, second)
                for group in self._file_groups.values() if len(group) > 1
                for n, second in enumerate(group)
                for first in [next((k for k in group[:n] if self._is_same_file(k, second)), None)]
                if first is not None]

    def _is_same(self, a: str, b: str) -> bool:
        """Whether *a* and *b* are one entry of the disk; False when it gives no answer."""
        if (a, b) not in self._same:
            try:
                self._same[a, b] = os.path.samefile(a, b)
            except (OSError, ValueError):
                self._same[a, b] = False
        return self._same[a, b]

    def _is_same_file(self, a: str, b: str) -> bool:
        """``_is_same`` for two files in one folder that does not list both names, as it
        does for two hard links."""
        (above_a, name_a), (above_b, name_b) = os.path.split(a), os.path.split(b)
        if above_a != above_b and not self._is_same(above_a, above_b):
            return False
        return self._is_same(a, b) and (name_a == name_b
                                        or not self._lists_both(above_b, name_a, name_b))

    def _lists_both(self, folder: str, a: str, b: str) -> bool:
        """Whether *folder* has an entry for each of the names; True when it cannot be listed."""
        if folder not in self._listed:
            try:
                self._listed[folder] = frozenset(os.listdir(folder))
            except OSError:
                return True
        return {a, b} <= self._listed[folder]
