# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tools that went missing from a project's ``always_confirm`` during a task. They stay in
force (``demands.project_demands``) until the person agrees or puts them back.

They are kept for the folder whose settings lost them: in the coder's trust store, or, for a
session that writes nothing on its own, in this process only."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import tomllib
from pathlib import Path
from typing import NamedTuple, Optional

from localm.debuglog import logger

from .data_guard import near_path
from .hook_trust import TrustStoreUnreadable, _load_strict, _locked, _write, config_key, keep_trust
from .project_config import _CONFIG_NAME, ProjectConfigUnreadable

_LOCK = threading.Lock()
_HERE: dict[str, tuple[str, ...]] = {}
_LEVELS = 10        # as many folders up as find_project_config looks


class Settings(NamedTuple):
    """The settings file of one folder at one time: its *stamp* and the tools its
    ``always_confirm`` names in their order, None when it cannot be read."""
    stamp: tuple
    names: Optional[tuple[str, ...]]


#: What a folder keeps names for: its own settings lost them, or a new file there took the
#: place of the settings above it.
OWN, OVER = "asks:", "asks-over:"


def _key(folder: Path, kind: str = OWN) -> str:
    return kind + hashlib.sha256(config_key(folder).encode("utf-8", "surrogatepass")).hexdigest()


def _folders(cwd: Path) -> list[Path]:
    here = near_path(cwd).resolve()
    return [here, *here.parents][:_LEVELS]


def _in_force(cwd: Path) -> list[Path]:
    """The folders kept names of which are in force at *cwd*: up to the one whose settings
    are, all of them when there are none."""
    folders = _folders(cwd)
    at = next((i for i, folder in enumerate(folders) if (folder / _CONFIG_NAME).is_file()), len(folders))
    return folders[:at + 1]


def look(cwd: Path, before: Optional[dict[Path, Settings]] = None) -> dict[Path, Settings]:
    """The settings files of *cwd* and the folders above it. One whose stamp is as in
    *before* is not read again."""
    from .demands import listed_tools
    found = {}
    for folder in _folders(cwd):
        path = folder / _CONFIG_NAME
        try:
            stat = path.stat()
        except OSError:
            continue
        stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        old = (before or {}).get(folder)
        if old and old.stamp == stamp:
            found[folder] = old
            continue
        try:
            found[folder] = Settings(stamp, listed_tools(path))
        except (OSError, ProjectConfigUnreadable):
            found[folder] = Settings(stamp, None)
    return found


def with_texts(cwd: Path, now: dict[Path, Settings], texts: dict[Path, str]) -> dict[Path, Settings]:
    """*now* as it is once the settings files among *texts* (by resolved path) hold their new
    text."""
    from .demands import tools_named
    new = {os.path.normcase(path): text for path, text in texts.items()}
    found = {}
    for folder in _folders(cwd):
        text = new.get(os.path.normcase((folder / _CONFIG_NAME).resolve()))
        if text is not None:
            try:
                found[folder] = Settings((), tools_named(_parsed(text)))
            except ValueError:
                found[folder] = Settings((), None)
        elif folder in now:
            found[folder] = now[folder]
    return found


def lost(cwd: Path, before: dict[Path, Settings], now: dict[Path, Settings]) -> dict[tuple[Path, str], list[str]]:
    """The names that were in force at *before* and are not now, by the folder to keep them
    for and what for: the one whose file lost them (``OWN``), or a nearer one whose new file
    takes the place of the settings above it and of what is kept for them (``OVER``)."""
    gone = {}
    for folder, old in before.items():
        listed = now[folder].names if folder in now else ()
        if listed is not None:
            names = [n for n in old.names or () if n not in listed]
            if names:
                gone[folder, OWN] = names
    nearest, was = next(iter(now), None), next(iter(before), None)
    if nearest is not None and nearest not in before and (was is None or was in nearest.parents):
        folders = _folders(cwd)
        above = folders[folders.index(nearest) + 1:(len(folders) if was is None else folders.index(was) + 1)]
        listed = now[nearest].names or ()
        names = [n for n in _joined((before[was].names or ()) if was else (), *_names_of(above).values()) if n not in listed]
        if names:
            gone[nearest, OVER] = names
    return gone


def _stored(entries: dict, key: str) -> tuple[str, ...]:
    entry = entries.get(key)
    names = entry.get("names") if isinstance(entry, dict) else None
    return tuple(n for n in names if isinstance(n, str)) if isinstance(names, list) else ()


def _joined(*parts) -> tuple[str, ...]:
    return tuple(dict.fromkeys(n for part in parts for n in part))


def _names_of(folders) -> dict[Path, tuple[str, ...]]:
    """The names kept for each of *folders* that has some."""
    try:
        entries = _load_strict()
    except TrustStoreUnreadable as e:
        logger.warning("coder: which tools still ask in this project could not be read: %s", e)
        entries = {}
    found = {}
    for folder in folders:
        keys = [_key(folder, OWN), _key(folder, OVER)]
        with _LOCK:
            here = [_HERE.get(key, ()) for key in keys]
        if names := _joined(*(_stored(entries, key) for key in keys), *here):
            found[folder] = names
    return found


def by_folder(cwd: Path) -> dict[Path, tuple[str, ...]]:
    """The names in force at *cwd* that are kept, by the folder they are kept for. A store
    that cannot be read is logged at WARNING and holds none."""
    return _names_of(_in_force(cwd))


def in_force(cwd: Path, then: dict[Path, Settings]) -> tuple[str, ...]:
    """The names that ask at *cwd* once its settings files are as in *then*: those of the
    nearest one and those kept up to it."""
    nearest = next(iter(then), None)
    folders = _folders(cwd)
    upto = folders if nearest is None else folders[:folders.index(nearest) + 1]
    return _joined((then[nearest].names or ()) if nearest else (), *_names_of(upto).values())


def kept(cwd: Path) -> frozenset[str]:
    """The names of :func:`by_folder`."""
    return frozenset(_joined(*by_folder(cwd).values()))


def keep(folder: Path, names, private: bool, kind: str = OWN) -> None:
    """Keep *names* for *folder*, with *private* in this process only. A store that cannot be
    written is logged at WARNING, and they are kept in this process."""
    key = _key(folder, kind)
    if not private:
        try:
            with _locked():
                entries = _load_strict()
                entries[key] = {"names": list(_joined(_stored(entries, key), names))}
                _write(entries)
            return
        except (OSError, TrustStoreUnreadable) as e:
            logger.warning("coder: which tools still ask in this project could not be written: %s", e)
    with _LOCK:
        _HERE[key] = _joined(_HERE.get(key, ()), names)


def release(folder: Path, names, private: bool = False) -> None:
    """Forget *names* for *folder*, with *private* in this process only. Raises OSError or
    TrustStoreUnreadable when the store holds one of them and cannot be changed."""
    keys, names = [_key(folder, OWN), _key(folder, OVER)], frozenset(names)
    if not private and any(names & {*_stored(_load_strict(), key)} for key in keys):
        with _locked():
            entries = _load_strict()
            for key in keys:
                left = [n for n in _stored(entries, key) if n not in names]
                entries.pop(key, None)
                if left:
                    entries[key] = {"names": left}
            _write(entries)
    with _LOCK:
        for key in keys:
            here = tuple(n for n in _HERE.pop(key, ()) if n not in names)
            if here:
                _HERE[key] = here


_ASSIGNED = re.compile(r"""^[ \t]*(?:always_confirm|"always_confirm"|'always_confirm')[ \t]*=""")


def _parsed(text: str) -> dict:
    """The settings *text* as a dict. Raises ValueError when it is not valid or nested too deeply."""
    try:
        return tomllib.loads(text)
    except RecursionError as e:
        raise ValueError("the settings file is nested too deeply") from e


def _with_names(text: str, names) -> str:
    """The settings *text* with *names* added at the end of its ``always_confirm``; everything
    else stays as it is. Raises ValueError when that cannot be done."""
    before = _parsed(text)
    old = before.get("always_confirm", [])
    names = [n for n in names if old != n and n not in (old if isinstance(old, list) else [])]
    want = [*(old if isinstance(old, list) else [old] if isinstance(old, str) else []), *names]
    added = ", ".join(json.dumps(n) for n in names)
    whole = "always_confirm = " + json.dumps(want, ensure_ascii=False)
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines(keepends=True)

    def good(new: str) -> bool:
        try:
            after = _parsed(new)
        except ValueError:
            return False
        return after.pop("always_confirm", None) == want and after == {k: v for k, v in before.items() if k != "always_confirm"}
    if "always_confirm" not in before:
        first = next((i for i, line in enumerate(lines) if line.strip() and not line.lstrip().startswith("#")), len(lines))
        tries = ["".join([*lines[:at], whole + newline, *lines[at:]]) for at in (first, 0)]
    else:
        tries = []
        for at in (i for i, line in enumerate(lines) if _ASSIGNED.match(line)):
            head, rest = "".join(lines[:at]), "".join(lines[at:])
            for i in (i for i, c in enumerate(rest) if c == "]"):
                row = rest.rfind("\n", 0, i) + 1
                if row and not rest[row:i].strip():
                    above = rest[:row].splitlines()[1:]
                    indent = above[-1][:len(above[-1]) - len(above[-1].lstrip())] if above else "  "
                    new = [indent + json.dumps(n) for n in names]
                    tries.append(head + rest[:row] + "".join(f"{line},{newline}" for line in new) + rest[row:])
                    if above:
                        last = rest[:row].rfind(above[-1]) + len(above[-1].split("#", 1)[0].rstrip())
                        tries.append(head + rest[:last] + "," + rest[last:row] + f",{newline}".join(new) + newline + rest[row:])
                tries += [head + rest[:i] + joint + added + rest[i:] for joint in ("", " ", ", ")]
                if len(tries) > 300:
                    break
            line = lines[at]
            value = line.split("#", 1)[0].rstrip()
            tries.append(head + whole + line[len(value):] + "".join(lines[at + 1:]))
    for new in tries:
        if good(new):
            return new
    raise ValueError("always_confirm could not be written into the settings file")


def put_back(cwd: Path, names) -> None:
    """Write those of *names* that are kept at *cwd* into the settings of the folder they are
    kept for, and forget them. For a new file that took the place of the settings above it
    and is gone again, those are written, also when they are gone and names are kept for them. Raises OSError, ValueError or TrustStoreUnreadable;
    the file that failed is then as it was."""
    for folder, kept_here in by_folder(cwd).items():
        back = [n for n in kept_here if n in names]
        if not back:
            continue
        entries = _load_strict()
        config = next((f / _CONFIG_NAME for f in _folders(folder) if (f / _CONFIG_NAME).is_file()
                       or _stored(entries, _key(f)) or _HERE.get(_key(f))), folder / _CONFIG_NAME).resolve()
        there = config.is_file()
        if there and not os.access(config, os.W_OK):
            raise PermissionError(f"{config} is read-only")
        new = _with_names(config.read_bytes().decode("utf-8") if there else "", back)
        config.parent.mkdir(exist_ok=True)
        with keep_trust(cwd):
            _replace(config, new.encode("utf-8"), there)
        release(folder, back)


def _replace(config: Path, data: bytes, there: bool) -> None:
    from localm.config import _replace_atomic
    fd, tmp = tempfile.mkstemp(prefix=config.name + ".", suffix=".tmp", dir=str(config.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        if there:
            shutil.copymode(config, tmp)
        elif os.name == "posix":
            mask = os.umask(0)
            os.umask(mask)
            os.chmod(tmp, 0o666 & ~mask)
        _replace_atomic(Path(tmp), config)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
