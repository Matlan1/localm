# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the files of a git repository say, read before any git starts in it, and
whether they lead git to another computer.

Each settings file is read by git's own reader (``git config --file -``), which is
given the text and opens nothing; the files it includes are followed here. Only the
repository's own settings are looked at, never those of the user or the system."""

from __future__ import annotations

import functools
import os
import re
import subprocess
import sys
import time
from typing import Iterator, NamedTuple, Optional

from localm.debuglog import logger

from .data_guard import local_path, real_local


class FarPath(OSError):
    """A file of the repository leads to another computer; the text says which."""


class Setting(NamedTuple):
    section: str        # in lower case, as is ``key``
    name: str           # the part in quotes, "" without one
    key: str
    value: Optional[str]
    file: str


# Sections and keys whose value git does not open while it only looks at the
# repository or commits: where to push to, and programs (shell_guard judges those).
_NOT_OPENED = frozenset({
    "remote", "url", "branch", "http", "credential", "gui", "guitool", "difftool", "mergetool",
    "merge", "filter", "hook", "pager", "alias", "lfs", "svn-remote", "svn", "safe", "browser", "man", "web",
    "instaweb", "sendemail", "sequence"})
_PROGRAM_KEYS = frozenset({
    ("core", "sshcommand"), ("core", "gitproxy"), ("core", "askpass"), ("core", "editor"), ("core", "pager"),
    ("core", "fsmonitor"), ("core", "alternaterefscommand"), ("core", "hookspath"), ("diff", "command"),
    ("diff", "textconv"), ("diff", "external"), ("diff", "xfuncname"), ("diff", "wordregex"),
    ("gpg", "program"), ("gpg", "defaultkeycommand"), ("submodule", "url")})
_PATH_KEYS = frozenset({("core", "excludesfile"), ("core", "attributesfile"), ("core", "worktree"),
                        ("mailmap", "file"), ("diff", "orderfile")})
# A value that names a share or a device, where the key is not known to hold a path.
_FAR_SHAPE = re.compile(r"[\\/]{2}[^\\/\s]+[\\/]+[^\\/\s]|[\\/]\?\?[\\/]")
_MAX_FILE = 1 << 20
_MAX_FILES = 200        # settings files and object folders looked at for one repository
_LOOK_S = 5.0
_KEEP_S = 60.0
_looked: dict[str, tuple[float, Optional[str]]] = {}


def text_of(path: str, root: str, mapped: bool = False) -> str:
    """The text of the file *path* of the project at *root*, "" when there is none. Raises
    OSError when it is larger than git accepts such a file or not on this machine
    (:func:`data_guard.real_local`)."""
    real = real_local(path, root, mapped)
    if real is None:
        raise FarPath(os.path.basename(path))
    if not os.path.isfile(real):
        return ""
    with open(real, "rb") as fh:
        data = fh.read(_MAX_FILE + 1)
    if len(data) > _MAX_FILE:
        raise OSError(f"{os.path.basename(path)} is too large")
    return data.decode("utf-8", "surrogateescape")


def _git_folder(dot_git: str, root: str, mapped: bool) -> str:
    pointer = text_of(dot_git, root, mapped).rstrip("\r\n").removeprefix("gitdir: ")
    folder = local_path(pointer or dot_git, os.path.dirname(dot_git), root, mapped)
    if folder is None:
        raise FarPath(".git")
    return folder


def git_folders(dot_git: str, root: str, mapped: bool = False) -> tuple[str, str]:
    """The git folder that *dot_git* (a ``.git`` folder or file) of the project at *root*
    stands for and the one its worktrees share, the same for an ordinary project. Raises
    OSError when one is not on this machine; none is opened then."""
    folder = _git_folder(dot_git, root, mapped)
    shared = local_path(text_of(os.path.join(folder, "commondir"), root, mapped).rstrip("\r\n"), folder, root, mapped)
    if shared is None:
        raise FarPath("commondir")
    return folder, shared


@functools.lru_cache(maxsize=512)
def _read(text: str) -> tuple[tuple[str, str, str, Optional[str]], ...]:
    """The settings in *text* as ``(section, name, key, value)``, read by git, which includes
    nothing and gets a folder that is no repository. Raises OSError when git cannot read them."""
    if not text.strip():
        return ()
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    try:
        done = subprocess.run(["git", "config", "--file", "-", "--no-includes", "--list", "-z"],
                              input=text.encode("utf-8", "surrogateescape"), capture_output=True, timeout=10,
                              cwd=os.path.dirname(os.path.abspath(__file__)), env={**env, "GIT_DIR": os.devnull},
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as e:
        raise OSError("git did not answer") from e
    if done.returncode:
        raise OSError("git cannot read these settings")
    found = []
    for entry in done.stdout.decode("utf-8", "surrogateescape").split("\0")[:-1]:
        full, eq, value = entry.partition("\n")
        section, _, rest = full.partition(".")
        name, _, key = rest.rpartition(".")
        found.append((section.lower(), name, key.lower(), value if eq else None))
    return tuple(found)


def written_path(value: str, base: str) -> tuple[str, str]:
    """The path git reads in the setting *value*, and the folder it is relative to."""
    while value.startswith((":(optional)", "%(prefix)/")):
        value = value.removeprefix(":(optional)").removeprefix("%(prefix)/")
    return (value[2:].lstrip("/\\"), os.path.expanduser("~")) if value.startswith("~/") else (value, base)


def _settings_in(path: str, root: str, read: list[str]) -> Iterator[Setting]:
    """The settings of the file *path* and of the files it includes, a conditional include
    whether or not its condition holds. *read* takes every file that is read."""
    read.append(path)
    if len(read) > _MAX_FILES:
        raise FarPath("unreadable (too many settings files)")
    for section, name, key, value in _read(text_of(path, root, mapped=True)):
        yield Setting(section, name, key, value, path)
        if section in ("include", "includeif") and key == "path" and value:
            included = local_path(*written_path(value, os.path.dirname(path)), root, mapped=True)
            if included is None:
                raise FarPath(f"{section}.path")
            yield from _settings_in(included, root, read)


def own_settings(folder: str, common: str, root: str) -> list[Setting]:
    """The settings of the repository with the git folders *folder* and *common*
    (:func:`git_folders`) itself, its includes too. Raises OSError when they cannot be read,
    :class:`FarPath` when one leads to another computer."""
    read: list[str] = []
    return [*_settings_in(os.path.join(common, "config"), root, read),
            *_settings_in(os.path.join(folder, "config.worktree"), root, read)]


def _far_value(setting: Setting, base: str, root: str) -> bool:
    if not setting.value:
        return False
    value, base = written_path(setting.value, base)
    if (setting.section, setting.key) in _PATH_KEYS:
        return local_path(value, base, root, mapped=True) is None
    value = re.sub(r"^\w+://", "", value)
    return bool(_FAR_SHAPE.match(value)) and local_path(value, base, root, mapped=True) is None


def _check_alternates(objects: str, root: str) -> None:
    """Raise :class:`FarPath` when the object folder *objects* or one it borrows from leads to
    another computer, or has an entry in quotes, which git reads in a way of its own."""
    folders = [objects]
    for folder in folders:
        for line in text_of(os.path.join(folder, "info", "alternates"), root, mapped=True).split("\n"):
            line = line.rstrip("\r")
            if not line or line.startswith("#"):
                continue
            other = None if line.startswith('"') else local_path(line, folder, root, mapped=True)
            if other is None or len(folders) > _MAX_FILES:
                raise FarPath("objects/info/alternates")
            if other not in folders:
                folders.append(other)


def _modules(folder: str) -> Iterator[str]:
    """The git folders of submodules kept in the git folder *folder*."""
    for top, _folders, files in os.walk(os.path.join(folder, "modules")):
        if {"head", "commondir"} & {name.lower() for name in files}:
            yield top


def _check(dot_git: str, root: str, look: bool) -> Optional[bool]:
    """Whether git takes *dot_git* for a valid repository, True only when that is certain. None,
    with nothing but its HEAD read, when git goes no further either. Raises :class:`FarPath` when it
    leads to another computer, with *look* also when one of its submodules does."""
    base = os.path.dirname(dot_git)
    if not _may_be_repository(_git_folder(dot_git, root, mapped=True)):
        return None
    folder, common = git_folders(dot_git, root, mapped=True)
    for name in ("HEAD", "index", "objects", "refs", "info"):
        if real_local(os.path.join(folder, name), root, mapped=True) is None:
            raise FarPath(name)
    settings = own_settings(folder, common, root)
    partial = any(s.key in ("promisor", "partialclone") for s in settings)
    for s in settings:
        full = ".".join(filter(None, (s.section, s.name, s.key)))
        if partial and s.section == "remote" and s.key in ("url", "pushurl") and _far_value(s, base, root):
            raise FarPath(full)
        if s.section in _NOT_OPENED or (s.section, s.key) in _PROGRAM_KEYS and not (look and s.key == "hookspath"):
            continue
        if _far_value(s, base, root):
            raise FarPath(full)
    _check_alternates(os.path.join(common, "objects"), root)
    for module in (one for place in {folder, common} for one in _modules(place)) if look else ():
        _check(module, root, False)
    return (re.match(r"ref:[ \t]*refs/|[0-9a-f]{40}", text_of(os.path.join(folder, "HEAD"), root, mapped=True)) is not None
            and all(os.path.isdir(os.path.join(common, name)) for name in ("objects", "refs")))


def _may_be_repository(folder: str) -> bool:
    """Whether *folder* has a HEAD that git accepts, without which it reads nothing else there."""
    head = os.path.join(folder, "HEAD")
    if os.path.islink(head):
        return True
    if not os.path.isfile(head):
        return False
    with open(head, encoding="utf-8", errors="replace") as fh:
        return re.match(r"ref:\s*refs/|[0-9a-fA-F]{40}", fh.read(256)) is not None


def _below(top: str) -> Iterator[str]:
    """Every ``.git`` below the folder *top*, the nearest first, without following links and
    for at most ``_LOOK_S`` seconds."""
    start, folders = time.monotonic(), [top]
    for folder in folders:
        if time.monotonic() - start > _LOOK_S:
            logger.warning("coder: the search for repositories below %s stopped after %.0f s, in %s",
                           top, _LOOK_S, folder)
            return
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.name.lower() == ".git":
                        if folder != top:
                            yield entry.path
                    elif entry.is_dir(follow_symlinks=False) and not entry.is_junction():
                        folders.append(entry.path)
        except OSError:
            continue


def far_setting(cwd: str, look: bool = False) -> Optional[str]:
    """Which file or setting of the repository git uses in *cwd* leads git to another computer,
    or None. The share or mapped drive the project lies on and that of the user's home folder
    are none. *look* also counts what only a look at the work tree opens: the hooks folder and,
    on Windows, the repositories in folders below. Every folder above *cwd* is judged, because
    git goes on to the next one where it finds no valid repository. Settings that cannot be read
    are answered like one that leads away, but not those above a valid repository."""
    folder, seen, valid = os.path.realpath(cwd), False, False
    while True:
        dot_git = os.path.join(folder, ".git")
        try:
            for place in (dot_git,) * os.path.lexists(dot_git) + (folder,):
                found = _check(place, folder, look)
                seen, valid = seen or found is not None, valid or bool(found)
        except FileNotFoundError:       # no git, so none can be started either
            return None
        except FarPath as e:
            return str(e)
        except (OSError, ValueError, RecursionError) as e:
            if not valid:
                return f"unreadable ({e})"
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    if not (look and seen and sys.platform == "win32"):
        return None
    from .shell_guard import _ask_git
    try:
        top = _ask_git(cwd, "rev-parse", "--show-toplevel")
    except OSError as e:
        return f"unreadable ({e})"
    return _far_below(os.path.realpath(top.rstrip("\n"))) if top and top.strip() else None


def _far_below(top: str) -> Optional[str]:
    kept = _looked.get(top)
    if kept is not None and time.monotonic() - kept[0] < _KEEP_S:
        return kept[1]
    found = None
    for dot_git in _below(top):
        try:
            _check(dot_git, top, True)
        except FarPath as e:
            found = f"{os.path.relpath(os.path.dirname(dot_git), top)}: {e}"
            break
        except (OSError, ValueError, RecursionError):
            continue
    _looked[top] = (time.monotonic(), found)
    return found
