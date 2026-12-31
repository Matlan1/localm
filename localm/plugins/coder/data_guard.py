# SPDX-License-Identifier: AGPL-3.0-or-later
"""Coder tool calls that reach localm's own credentials and settings.

:func:`check` names the first protected target a call reaches, or returns None:

* a file in localm's data folder (``config.home_dir()``) that holds a credential,
  the settings or the scheduled jobs: the owner key, the scoped key store, the
  owner key records, the browser session store, ``config.json`` and its
  ``.bak``, the model-source credentials, the running-instance registry (attach
  tokens), the TLS private keys, the coder's hook and MCP server trust store and
  everything under ``jobs/``;
* the data folder itself (listing, reading or archiving it whole);
* a shell command naming one of those paths (also as ``$LOCALM_HOME/...`` and
  in a ``--opt=value`` flag), deleting, moving or changing the permissions of a
  folder that contains one, running ``localm key <sub>`` (any subcommand except
  ``list``), ``localm config <key> <value>`` or ``localm config <credential
  key>``, or running a nested shell (``sh -c``, ``cmd /c``, ``powershell
  -Command``) whose command line does.

:func:`protected_file` answers the same question for one resolved path; the
sweep tools (grep, search_replace) skip such files.

The agent asks about a hit under ``auto_approve`` too, until the person allows
exactly this call for the session, and denies it when no one can be asked; a restricted
session is refused a hit and never asked. A best-effort
lexical check (plus ``os.path.realpath`` for file-tool paths and for the path
operands and redirect targets of a shell command, never for a UNC or device
path), not a
sandbox: other variables, ``eval``, interpreter one-liners and encodings defeat
the shell half.
"""

from __future__ import annotations

import errno
import fnmatch
import ntpath
import os
import re
import stat
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

from localm.models_folder import SECRET_ENTRIES

from . import shell_guard as _sg

_FOLDER_LABEL = "localm's data folder"
_TOO_MANY_LINKS_LABEL = "a path through more links than can be checked"
_FILES = {label: name for name, label in SECRET_ENTRIES}

_TREE_VERBS = _sg._SECRET_DELETERS | _sg._SECRET_DEST_WRITERS | _sg._SECRET_PERM_WRITERS
_PYTHON_NAMES = frozenset({"python", "python3", "py", "pythonw"})
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "ash", "fish", "cmd",
                     "powershell", "pwsh"})
_SHELL_COMMAND_FLAGS = frozenset({"-c", "/c", "/k", "-command"})
_HOME_VARS = ("${localm_home}", "$localm_home", "%localm_home%", "$env:localm_home")
_MAX_NESTING = 3


def _norm(text: str) -> str:
    """Forward slashes, casefolded, no trailing slash, and each segment without
    the trailing dots and spaces and the ``:stream`` suffix Windows ignores."""
    parts = text.replace("\\", "/").casefold().split("/")
    out = []
    for i, seg in enumerate(parts):
        drive = i == 0 and len(seg) == 2 and seg[1] == ":"
        if not drive and seg not in (".", ".."):
            seg = seg.split(":", 1)[0].rstrip(" .")
        out.append(seg)
    return "/".join(out).rstrip("/")


class Targets(list):
    """``(normalised path, label)`` entries; ``folders`` holds the normalised
    forms of the data folder itself."""

    folders: list[str]


def protected_targets(home: Optional[Path] = None) -> Targets:
    """The protected entries under *home* (default ``config.home_dir()``), for
    the path as given and its symlink-resolved form, each in canonical
    absolute form and, when under the user's home directory, also in the shell
    guard's ``<home>/...`` form. Normalised by :func:`_norm`."""
    if home is None:
        from localm.config import home_dir
        home = home_dir()
    bases: list[str] = []
    for form in (os.path.abspath(home), os.path.realpath(home)):
        canon = _sg._canon(form)
        if canon and canon not in bases:
            bases.append(canon)
        try:
            rel = Path(form).relative_to(Path.home())
        except (ValueError, RuntimeError, OSError):
            continue
        sentinel = _sg._HOME + "/" + rel.as_posix() if rel.parts else _sg._HOME
        if sentinel not in bases:
            bases.append(sentinel)
    out = Targets()
    out.folders = [_norm(b) for b in bases]
    for base in bases:
        for name, label in SECRET_ENTRIES:
            out.append((_norm(base.rstrip("/") + "/" + name), label))
    return out


def _match(norm_path: Optional[str], targets: Targets, *, tree: bool) -> Optional[str]:
    """The label of the target *norm_path* equals or lies inside, the data
    folder label when *norm_path* is the data folder itself, or, with *tree*,
    the label of a target lying inside *norm_path*."""
    if not norm_path:
        return None
    p = _norm(norm_path)
    for target, label in targets:
        if p == target or p.startswith(target + "/"):
            return label
    if p in targets.folders:
        return _FOLDER_LABEL
    if tree:
        for target, label in targets:
            if target.startswith(p + "/"):
                return label
    return None


_MAX_LINK_HOPS = 32
# The most links read to tell whether a longer way leads to another computer.
_LONG_WAY_HOPS = 1024


def _is_link(path: str) -> bool:
    isjunction = getattr(os.path, "isjunction", None)
    return os.path.islink(path) or bool(isjunction and isjunction(path))


def _first_link(path: str) -> Optional[tuple[str, int, str]]:
    """The first symlink or junction on the way of *path*, how many parts of *path* stand behind
    it, and *path* with it replaced by its target (read with ``os.readlink``, which does not open
    the target); None when no existing component is a link."""
    parts = Path(path).parts
    if not parts:
        return None
    current = parts[0]
    for i, part in enumerate(parts[1:], start=1):
        current = os.path.join(current, part)
        if not os.path.lexists(current):
            return None
        if _is_link(current):
            target = os.readlink(current)
            if target.startswith("\\\\?\\") and target[5:6] == ":":
                target = target[4:]
            if not os.path.isabs(target):
                target = os.path.join(os.path.dirname(current), target)
            return current, len(parts) - i - 1, os.path.abspath(os.path.join(target, *parts[i + 1:]))
    return None


def _first_link_target(path: str) -> Optional[str]:
    """*path* with its first link replaced by the link's target (:func:`_first_link`), or None."""
    found = _first_link(path)
    return found[2] if found else None


def _local_realpath(path: str) -> Optional[str]:
    """``os.path.realpath`` of *path* when *path* and every link on the way to
    its target are local, else None: a UNC or device path, a mapped network
    drive, a link whose target is one of those, or more than
    :data:`_MAX_LINK_HOPS` links. Never opens a network path."""
    from localm.pathsafe import is_mapped_network_drive, is_unc_or_device_path
    pending = os.path.abspath(path)
    for _ in range(_MAX_LINK_HOPS):
        if is_unc_or_device_path(pending) or is_mapped_network_drive(pending):
            return None
        target = _first_link_target(pending)
        if target is None:
            return os.path.realpath(pending)
        pending = target
    return None


def _is_network_path(path: str) -> bool:
    """True for a UNC or device path or a path on a mapped network drive. No
    file system call is made on *path*."""
    from localm.pathsafe import is_mapped_network_drive, is_unc_or_device_path
    return is_unc_or_device_path(path) or is_mapped_network_drive(path)


def _near_drives(root: str) -> set[str]:
    """The drives and shares, in lower case with ``\\\\``, that a path of the project at *root* may
    lie on although they are on the network: the project's own, with the share behind it when that is
    a mapped drive, and the one of the user's home folder. Empty on a system without drives."""
    from localm.pathsafe import is_mapped_network_drive
    own = share_of(os.path.abspath(root))
    near = {own, share_of(os.path.expanduser("~"))}
    if own and is_mapped_network_drive(own + os.sep):
        near.add(share_of(os.path.realpath(own + os.sep)))
    return {drive.lower() for drive in near} - {""}


def _leads_away(path: str, near: set[str], mapped: bool) -> bool:
    from localm.pathsafe import is_unc_or_device_path
    return ((is_unc_or_device_path(path) if mapped else _is_network_path(path))
            and share_of(path).lower() not in near)


def share_of(path: str) -> str:
    """The drive or network share *path* lies on, a share as ``\\\\server\\share``, "" for none. Only
    the text is read."""
    text = path.replace("/", "\\")
    if text[:8].lower() in ("\\\\?\\unc\\", "\\??\\unc\\"):
        text = "\\\\" + text[8:]
    return ntpath.splitdrive(text)[0].rstrip("\\")


def follow_links(path: str, root: str, allowed: frozenset = frozenset(),
                 mapped: bool = False, hops: int = _MAX_LINK_HOPS) -> tuple[Optional[str], Optional[str]]:
    """``(real, away)`` of *path* for the project at *root*, every link on the way read before
    anything follows it. *real* is where the path ends up, with *away* None. *real* is None when
    a link leads to the network or device path or mapped network drive *away* (a mapped drive is
    followed with *mapped*), and both are None when a link leads back to itself or more than *hops* links are on the
    way. The drives and shares of :func:`_near_drives`, those in *allowed* (lower case) and the one a project folder
    holding *path* lies on itself (:func:`project_path`) are followed."""
    near = _near_drives(root)
    allowed = allowed | _own_shares(path)

    def away(one: str) -> bool:
        return _leads_away(one, near, mapped) and share_of(one).lower() not in allowed

    # The links whose targets are being followed, each with the number of parts behind it.
    inside: list[tuple[str, int]] = []
    for _hop in range(hops):
        if away(path) or away(path := os.path.abspath(path)):
            return None, path
        found = _first_link(path)
        if found is None:
            return path, None
        link, behind, path = found
        while inside and inside[-1][1] > behind:
            inside.pop()
        if any(link == one for one, _behind in inside):
            return None, None
        inside.append((link, behind))
    return None, None


def real_local(path: str, root: str, mapped: bool = False) -> Optional[str]:
    """*path* with every link on the way replaced by its target, each read before
    anything follows it. None when one leads in a circle, to a network or device path or
    to a mapped network drive (allowed with *mapped*), other than those of
    :func:`_near_drives` for the project at *root*."""
    return follow_links(path, root, mapped=mapped)[0]


# For each project root, the shares, in lower case, that its readers follow links to.
_ALLOWED: dict[str, frozenset] = {}

# Each project folder that is itself reached through a link to another computer, with that share.
_OWN: dict[str, str] = {}


def _own_shares(path: str) -> frozenset:
    """The shares, in lower case, that project folders holding *path* lie on through their own link."""
    if not _OWN:
        return frozenset()
    full = os.path.join(os.path.normcase(os.path.abspath(path)), "")
    return frozenset(share for root, share in list(_OWN.items()) if full.startswith(os.path.join(root, "")))


def project_path(folder) -> Path:
    """:func:`near_path` of the project folder the person named. A link to another computer that
    the folder itself is reached through belongs to the project, not to its links."""
    full = os.path.abspath(folder)
    try:
        away = follow_links(full, full)[1]
    except (OSError, ValueError):
        away = None
    if away:
        _OWN[os.path.normcase(full)] = share_of(away).lower()
    return near_path(folder)


def allow_shares(root: str, shares: Iterable[str]) -> None:
    """Let the readers of project files (:func:`near_path`) follow links of the project at *root*
    to the *shares* (:func:`share_of`), and to no others."""
    low = frozenset(share.lower() for share in shares)
    for form in {os.path.normcase(os.path.abspath(root)), os.path.normcase(os.path.realpath(root))}:
        if low:
            _ALLOWED[form] = low
        else:
            _ALLOWED.pop(form, None)


def allowed_shares(path: str) -> frozenset:
    """The shares, in lower case, that *path* may lead to: those allowed for a project it lies
    in, and for a path in a ``.localcoder`` folder above a project those of that project."""
    if not _ALLOWED:
        return frozenset()
    full = os.path.join(os.path.normcase(os.path.abspath(path)), "")
    above = os.path.join(full.partition(os.sep + ".localcoder" + os.sep)[0], "")
    return frozenset(
        share for root, shares in list(_ALLOWED.items())
        if full.startswith(os.path.join(root, ""))
        or above != full and os.path.join(root, "").startswith(above)
        for share in shares)


def far_links(root: str) -> list[tuple[str, str]]:
    """The links of the project at *root* that lead to another computer, as sorted
    ``(name relative to root, where it leads)``. Looked at are the entries of *root*, those of the
    folders directly in it (``.localcoder``, ``src``, ``lib``, ``app`` and every other one that is
    not hidden and that the project map does not skip), and ``.localcoder/config.toml`` in the folders above, as far as
    the search for the project config goes. Only links are read; no other computer is contacted."""
    from .indexer import _SKIP_DIRS
    root = os.path.abspath(root)
    found: dict[str, str] = {}

    def away(path: str) -> bool:
        """Whether *path* is not to be looked into, noting where it leads."""
        try:
            real, target = follow_links(path, root)
        except (OSError, ValueError):
            return True
        share = share_of(target or "")
        if target and share and not share.startswith(("\\\\.\\", "\\\\?\\")):
            found[os.path.relpath(path, root).replace(os.sep, "/")] = target
        return real is None

    def look(folder: str, top: bool) -> None:
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if (entry.is_symlink() or entry.is_junction()) and away(entry.path):
                        continue
                    name = entry.name
                    if (top and (name == ".localcoder" or not name.startswith(".") and name not in _SKIP_DIRS)
                            and os.path.isdir(entry.path)):
                        look(entry.path, False)
        except OSError:
            return

    look(root, True)
    folder = root
    for _ in range(0 if ".localcoder" in found else 10):
        config = os.path.join(folder, ".localcoder", "config.toml")
        if away(config) or os.path.isfile(config) or os.path.dirname(folder) == folder:
            break
        folder = os.path.dirname(folder)
    return sorted(found.items())


def _listed_entry(entry: os.DirEntry, root: str) -> bool:
    """Whether *entry* of a folder of the project at *root* is looked at: not a link that leads
    to another computer."""
    return (not (entry.is_symlink() or entry.is_junction())
            or follow_links(entry.path, root, allowed_shares(entry.path))[0] is not None)


class _NearPath(type(Path())):
    """A path through which nothing reaches another computer by a link, but for the shares
    allowed for it (:func:`allowed_shares`). Where :func:`follow_links` gives no real path for
    it, it reads as not being there: ``stat``, ``open``
    and what is built on them raise FileNotFoundError or answer False, a folder lists
    nothing and ``resolve`` follows nothing. Paths made from it are of this class too.
    ``os.scandir`` and ``os.path`` functions given it follow as they always do."""

    def _near(self) -> None:
        path = str(self)
        if follow_links(path, os.path.dirname(os.path.abspath(path)), allowed_shares(path))[0] is None:
            raise FileNotFoundError(errno.ENOENT, "a link leads to another computer", path)

    def _is_near(self) -> bool:
        try:
            self._near()
        except FileNotFoundError:
            return False
        return True

    def stat(self, *, follow_symlinks: bool = True):
        # Without following, only the folders on the way are followed, not this entry.
        (self if follow_symlinks else self.parent)._near()
        return super().stat(follow_symlinks=follow_symlinks)

    def open(self, *args, **kwargs):
        self._near()
        return super().open(*args, **kwargs)

    def iterdir(self):
        self._near()
        return super().iterdir()

    def glob(self, pattern: str, **kwargs):
        if not self._is_near():
            return
        first, _, rest = str(pattern).replace("\\", "/").partition("/")
        if not rest:
            yield from super().glob(first, **kwargs)
            return
        for folder in super().glob(first, **kwargs):
            if folder.is_dir():
                yield from folder.glob(rest, **kwargs)

    def resolve(self, strict: bool = False):
        return super().resolve(strict) if self._is_near() else self.absolute()


#: Where a person who said no to a project's links gives a yes, on the Coder page and in a terminal.
YES_ON_PAGE = "the yes is given on the hooks card"
YES_IN_TERMINAL = "the yes is given with --trust-hooks"

def far_share(path, root) -> Optional[str]:
    """The share that *path*, of the project at *root*, leads to through a link and may not be opened on;
    ``""`` when the links on the way go on past what can be followed, which is not opened either; None when
    it may be: no link on the way leads to another computer, the share is one the person said yes to, or
    *path* does not lie in *root*. Only links are read."""
    full = os.path.join(str(root), str(path))
    if not os.path.normcase(os.path.abspath(full)).startswith(os.path.join(os.path.normcase(os.path.abspath(root)), "")):
        return None
    try:
        allowed = allowed_shares(full)
        real, away = follow_links(full, str(root), allowed)
        if real is None and away is None:
            # A way of many links is read further, to see whether one of them leads away.
            real, away = follow_links(full, str(root), allowed, hops=_LONG_WAY_HOPS)
    except (OSError, ValueError):
        return None
    if real is None and away is None:
        return ""
    share = share_of(away or "")
    if not share or share.startswith(("\\\\.\\", "\\\\?\\")):
        return None
    return share


def is_far_link(path, root) -> bool:
    """Whether the folder entry *path* is itself a link that :func:`far_share` refuses."""
    return _is_link(str(path)) and far_share(path, root) is not None


def far_note(names: Iterable[str], unfollowed: Iterable[str] = ()) -> str:
    """The lines that say which links were left out: *names* lead to another computer, *unfollowed*
    have more links on the way than are followed. "" for none."""
    out = ""
    for found, one, more in ((names, "it is a link to another computer", "they are links to another computer"),
                             (unfollowed, "too many links lie on the way", "too many links lie on the way")):
        found = sorted(set(found))
        if found:
            shown = ", ".join(found[:10]) + (f" and {len(found) - 10} more" if len(found) > 10 else "")
            out += f"\n[Left out, because {more if len(found) > 1 else one}: {shown}.]"
    return out


# The most parts a pattern of near_glob may have.
_MAX_GLOB_PARTS = 100


def listed_as_folder(link) -> bool:
    """Whether the link at the path *link* stands for a folder, told without following it; True where the
    system does not say. No folder on the way to it may be a link that is not followed."""
    if os.name != "nt":
        return True
    try:
        return bool(os.lstat(link).st_file_attributes & stat.FILE_ATTRIBUTE_DIRECTORY)
    except OSError:
        return True


def near_glob(base, pattern: str, root, refused: set, like_pathlib: bool = False,
              recursive: bool = True, prune: frozenset = frozenset(),
              pruned: Optional[list] = None, group: Callable[[str], object] = lambda path: None) -> list[str]:
    """The paths *pattern* matches below the folder *base*, a relative pattern with ``*``, ``?``, ``[...]``
    and ``**``, looking into no link of the project at *root* that :func:`far_share` refuses; each such link
    is added to *refused*. As ``glob.glob(..., recursive=True)`` matches; with *like_pathlib* as
    ``Path.glob`` does: names starting with a dot count, ``**`` enters no symlinked folder, and a pattern of
    dots alone is a ValueError. Without
    *recursive*, ``**`` matches as ``*`` does. A path is listed once. ``**`` does not
    enter a folder below *base* whose name is in *prune*; its path is added to *pruned*. ``**`` looks into
    each folder once, under its own path before a link to it: what is found there is not listed again under
    the names of links. *group* tells paths apart for that: a folder is looked into once for each of its answers."""
    if os.path.isabs(pattern):
        if like_pathlib:
            raise NotImplementedError("Non-relative patterns are unsupported")
        parts = list(Path(pattern).parts)
        base, pattern = parts[0], os.sep.join(parts[1:])
    parts = re.split(r"[\\/]", str(pattern))
    if len(parts) > _MAX_GLOB_PARTS:
        raise RecursionError(f"a pattern of more than {_MAX_GLOB_PARTS} parts is not walked")
    if like_pathlib and not any(part.strip(".") for part in parts):
        raise ValueError(f"the pattern {pattern!r} names a folder and no files")
    found: list[str] = []
    entered: set[tuple] = set()
    links: list[tuple[str, list[str]]] = []         # local links to folders, for after the folders themselves

    def note(path: str) -> None:
        refused.add(os.path.relpath(path, str(root)).replace(os.sep, "/"))

    def away(path: str) -> bool:
        if not is_far_link(path, root):
            return False
        note(path)
        return True

    def entries(folder: str) -> list[os.DirEntry]:
        try:
            with os.scandir(folder) as listing:
                return list(listing)
        except OSError:
            return []

    def linked_away(entry: os.DirEntry) -> bool:
        return (entry.is_symlink() or entry.is_junction()) and away(entry.path)

    def is_folder(entry: os.DirEntry) -> bool:
        try:
            return entry.is_dir()
        except OSError:
            return False

    def step(folder: str, left: list[str], real: str = "") -> None:
        if not left:
            found.append(folder)
            return
        part, rest = left[0], left[1:]
        if part == "":
            if os.path.isdir(folder):
                step(os.path.join(folder, ""), rest)
        elif part == "**" and recursive:
            if not rest:
                found.append(folder)
            real = real or os.path.realpath(folder)
            if (key := (real, len(left), group(folder))) in entered:
                return
            entered.add(key)
            if rest:
                step(folder, rest)
            for entry in entries(folder):
                if not like_pathlib and entry.name.startswith("."):
                    continue
                if (entry.is_symlink() or entry.is_junction()) and is_far_link(entry.path, root):
                    # A file is named by the part of the pattern that would have matched it.
                    if not rest or listed_as_folder(entry.path):
                        note(entry.path)
                    continue
                if is_folder(entry) and not (like_pathlib and entry.is_symlink()):
                    if entry.name in prune:
                        if pruned is not None:
                            pruned.append(entry.path)
                    elif entry.is_symlink() or entry.is_junction():
                        links.append((entry.path, left))
                    else:
                        step(entry.path, left, os.path.join(real, entry.name))
                elif not rest and not like_pathlib:
                    found.append(entry.path)
        elif any(char in part for char in "*?["):
            hidden = like_pathlib or part.startswith(".")
            for entry in entries(folder):
                if (not hidden and entry.name.startswith(".")) or not fnmatch.fnmatch(entry.name, part) or linked_away(entry):
                    continue
                if rest and is_folder(entry) and (entry.is_symlink() or entry.is_junction()):
                    links.append((entry.path, rest))
                elif not rest or is_folder(entry):
                    step(entry.path, rest)
        else:
            child = os.path.join(folder, part)
            if not away(child) and os.path.lexists(child):
                step(child, rest)

    if far_share(base, root) is not None:
        note(str(base))
    elif os.path.isdir(base):
        step(str(base), parts)
        for path, left in links:        # grows while it is walked
            step(path, left)
    return list(dict.fromkeys(found))


def walk_near(top, followlinks: bool = False) -> Iterator[tuple[str, list[str], list[str]]]:
    """``os.walk`` of *top*, top down, that looks through no link to another computer: such a link
    is in neither list. A folder that cannot be listed is left out. A folder that is a symlink is
    entered only with *followlinks*. Links to folders come last. A folder is entered once under
    its own path and once for each name of a link to it, and through no link that leads to a
    folder it lies in."""
    folders = [(os.fspath(top), os.path.realpath(top), "")]
    links: list[tuple[str, str]] = []           # each link, and the folder it lies in
    entered: set[tuple[str, str]] = set()       # each folder, and the name of the link that led there
    while folders or links:
        if folders:
            folder, real, name = folders.pop()
        else:
            folder, inside = links.pop(0)
            real, name = os.path.realpath(folder), os.path.basename(folder)
            if os.path.join(inside, "").startswith(os.path.join(real, "")):
                continue
        if (real, name) in entered:
            continue
        entered.add((real, name))
        dirs: list[str] = []
        names: list[str] = []
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    try:
                        if not _listed_entry(entry, os.fspath(top)):
                            continue
                        is_dir = entry.is_dir()
                    except (OSError, ValueError):       # as os.walk: an entry that cannot be told is a file
                        is_dir = False
                    (dirs if is_dir else names).append(entry.name)
        except OSError:
            continue
        yield folder, dirs, names
        for child in reversed(dirs):
            path = os.path.join(folder, child)
            if not _is_link(path):
                folders.append((path, os.path.join(real, child), name))
            elif followlinks or not os.path.islink(path):
                links.append((path, real))


def near_path(path) -> Path:
    """*path* as a path that follows no link to another computer (:class:`_NearPath`),
    for the readers of project files nobody named."""
    return _NearPath(path)


def local_path(value: str, base: str, root: str = "", mapped: bool = False) -> Optional[str]:
    """The path *value* that a file of the project at *root* (default *base*) names, taken from
    the folder *base*, as :func:`real_local` gives it; None also for a *value* that is no path.
    Asked before anything is done with such a path."""
    try:
        if _leads_away(value, _near_drives(root or base), mapped):
            return None
        return real_local(os.path.join(base, value), root or base, mapped)
    except ValueError:
        return None


def _posix_resolve(path: str) -> Optional[str]:
    """*path* resolved the way a POSIX tool does: a ``..`` after a link steps
    back from the link's target, where :func:`os.path.realpath` and
    ``ntpath.realpath`` collapse ``..`` first. None when *path* is not absolute,
    when it, a link on the way or a link's target is a UNC or device path or a
    mapped network drive, or when more than :data:`_MAX_LINK_HOPS` links are
    followed. Never opens a network path."""
    from localm.pathsafe import is_mapped_network_drive, is_unc_or_device_path
    if _is_network_path(path) or not os.path.isabs(path):
        return None
    drive, rest = os.path.splitdrive(path)
    pending = [p for p in rest.replace("\\", "/").split("/") if p not in ("", ".")]
    pending.reverse()
    current = drive + os.sep
    hops = 0
    while pending:
        part = pending.pop()
        if part == "..":
            current = os.path.dirname(current)
            continue
        candidate = os.path.join(current, part)
        if not (os.path.lexists(candidate) and _is_link(candidate)):
            current = candidate
            continue
        hops += 1
        if hops > _MAX_LINK_HOPS:
            return None
        target = os.readlink(candidate)
        if target.startswith("\\\\?\\") and target[5:6] == ":":
            target = target[4:]
        t_drive, t_rest = os.path.splitdrive(target)
        if is_unc_or_device_path(target) or (
                t_drive and is_mapped_network_drive(t_drive + os.sep)):
            return None
        parts = [p for p in t_rest.replace("\\", "/").split("/") if p not in ("", ".")]
        if os.path.isabs(target):
            current = (t_drive or drive) + os.sep
        pending.extend(reversed(parts))
    return _local_realpath(current)


_HOME_MARKERS = ("${home}", "$home", "%userprofile%", "%homepath%",
                 "$env:userprofile", "$env:home", "~")


def _expand_home(text: str) -> Optional[str]:
    """*text* with a leading home marker (``~``, ``$HOME``, ``%USERPROFILE%``)
    or the shell guard's ``<home>`` sentinel replaced by the user's home
    directory, or *text* itself when it has none. None when the home directory
    is unknown."""
    low = text.lower()
    prefix = None
    for marker in _HOME_MARKERS:
        if low == marker or (low.startswith(marker) and text[len(marker)] in "/\\"):
            prefix = len(marker)
            break
    if prefix is None and (text == _sg._HOME or text.startswith(_sg._HOME + "/")):
        prefix = len(_sg._HOME)
    if prefix is None:
        return text
    try:
        home = Path.home().as_posix().rstrip("/")
    except (RuntimeError, OSError):
        return None
    return home + text[prefix:].replace("\\", "/")


def _dotdot_form(token: str, current: Optional[str]) -> Optional[str]:
    """The canonical :func:`_posix_resolve` form of the shell operand *token*
    (relative to the canonical directory *current*) when it has a ``..`` after
    a link, which :func:`shell_guard._norm_target` has already collapsed, else
    None. A ``~``, ``$HOME`` or ``<home>`` prefix is expanded first. No file
    system call is made on a UNC, device or mapped network path."""
    tok = token.strip()
    while tok.endswith("*"):
        tok = tok[:-1]
    if ".." not in tok.replace("\\", "/").split("/"):
        return None
    tok = _expand_home(tok)
    base = _expand_home(current) if current else None
    if tok is None or (current and base is None):
        return None
    if _is_network_path(tok) or (base and _is_network_path(base)):
        return None
    if _sg._canon(tok) is not None:
        raw = tok
    elif base:
        raw = base.rstrip("/") + "/" + tok
    else:
        return None
    if _is_network_path(raw):
        return None
    try:
        if not _sg._dotdot_after_link(raw, base or raw):
            return None
        resolved = _posix_resolve(raw)
    except (OSError, ValueError):
        return None
    return _sg._canon(resolved) if resolved else None


def _which_file(path: str, root: str) -> Optional[str]:
    """The file the absolute *path* names once every link on the way is followed, for a
    project at *root*. On Windows, None when a link leads in a circle or to a network place
    other than the project's own drive or share (:func:`real_local`), which is never
    opened. On POSIX a link to a target with two leading slashes is followed, a *path* that
    itself starts that way is not."""
    real = _local_realpath(path)
    if real is not None:
        return real
    from localm.pathsafe import is_unc_or_device_path
    if os.name == "posix" and not is_unc_or_device_path(path):
        return os.path.realpath(path)
    local = real_local(path, root)
    return None if local is None else os.path.realpath(local)


def _too_many_links(value: str, cwd: Optional[Path]) -> bool:
    """True when the file tools' path *value* in *cwd* leads through more than
    ``_MAX_LINK_HOPS`` links, so that the file it names is not known here although
    it can still be opened. Reads links only, and stops at a network place other than
    the project's own drive or share, which is never opened."""
    written = str(value).strip()
    if not written:
        return False
    joined = written if cwd is None or os.path.isabs(written) else os.path.join(str(cwd), written)
    pending = os.path.abspath(joined)
    root = str(cwd) if cwd is not None else pending
    for _ in range(_MAX_LINK_HOPS):
        if _is_network_path(pending) and _leads_away(pending, _near_drives(root), False):
            return False
        try:
            target = _first_link_target(pending)
        except (OSError, ValueError):
            return False
        if target is None:
            return False
        pending = target
    return True


def _file_forms(value: str, cwd: Optional[Path]) -> list[str]:
    """Canonical forms of a file-tool path: as written (a file name may end in a
    blank), without surrounding blanks (what the file tools open) and with ``~``
    expanded; each lexical, then symlink-resolved (:func:`_which_file`)."""
    text = str(value)
    stripped = text.strip()
    if not stripped:
        return []
    forms: list[str] = []
    for raw in dict.fromkeys((text, stripped, os.path.expanduser(stripped))):
        forms += [form for form in _forms_of(raw, cwd) if form not in forms]
    return forms


def _forms_of(raw: str, cwd: Optional[Path]) -> list[str]:
    """:func:`_file_forms` of *raw* taken as it stands."""
    p = Path(raw)
    if not p.is_absolute() and cwd is not None:
        p = near_path(cwd) / p
    forms = [os.path.abspath(p)]
    from localm.pathsafe import is_unc_or_device_path
    try:
        real = _which_file(forms[0], str(cwd) if cwd is not None else forms[0])
    except (OSError, ValueError):
        real = None
    if real:
        forms.append(real)
    if not is_unc_or_device_path(raw):
        if os.name == "posix":
            try:
                through = _posix_resolve(str(p))
            except (OSError, ValueError):
                through = None
            if through:
                forms.append(through)
    return [f for f in (_sg._canon(x) for x in forms) if f]


def file_of(label: str) -> str:
    """The file, folder or command that *label*, an answer of :func:`check`, stands for."""
    if label == _FOLDER_LABEL:
        from localm.config import home_dir
        return str(home_dir())
    return _FILES.get(label) or label.rpartition("(")[2].rstrip(")")


def protected_file(path: Path, home: Optional[Path] = None, *,
                   targets: Optional[Targets] = None) -> Optional[str]:
    """The label when *path* is, or lies inside, a protected entry of localm's
    data folder (compared lexically and symlink-resolved), or leads through more
    links than can be followed, else None. Pass *targets* (``protected_targets()``)
    to reuse them across many paths."""
    if targets is None:
        targets = protected_targets(home)
    if _too_many_links(str(path), None):
        return _TOO_MANY_LINKS_LABEL
    for form in _file_forms(str(path), None):
        p = _norm(form)
        for target, label in targets:
            if p == target or p.startswith(target + "/"):
                return label
    return None


def _localm_command(name: str, args: list[str]) -> Optional[str]:
    """A label when *name* (a shell_guard ``_argv`` base name) with *args* runs
    ``localm key <sub>`` (not ``list``), ``localm config <key> <value>``,
    ``localm config <credential key>``, ``localm job disable`` or ``remove``, also
    through ``python -m localm`` and ``uv run``."""
    argv = list(args)
    if name == "uv" and argv[:1] == ["run"] and len(argv) > 1:
        return _localm_command(_sg._base(argv[1]), argv[2:])
    if name in _PYTHON_NAMES:
        while argv and argv[0] in ("-P", "-I", "-u", "-B", "-E", "-s", "-S"):
            argv = argv[1:]
        if len(argv) >= 2 and argv[0] == "-m" and argv[1].casefold() == "localm":
            argv = argv[2:]
        else:
            return None
    elif name != "localm":
        return None
    ops = [a for a in argv if not a.startswith("-")]
    if not ops:
        return None
    if ops[0].casefold() == "key" and (len(ops) < 2 or ops[1].casefold() != "list"):
        return "localm's API keys (localm key)"
    if ops[0].casefold() == "config" and len(ops) >= 2:
        from localm.model_source_credentials import CREDENTIAL_KEYS
        # A token or API key can be given without a value: localm then asks
        # for it at a terminal.
        if len(ops) >= 3 or ops[1] in CREDENTIAL_KEYS:
            return "localm's settings (localm config)"
    if ops[0].casefold() == "job" and ops[1:2] and ops[1].casefold() in ("disable", "remove"):
        return "localm's scheduled jobs"
    return None


def _expand_home_vars(token: str, home: Path) -> str:
    """*token* with a leading LOCALM_HOME variable replaced by *home*."""
    low = token.casefold()
    for var in _HOME_VARS:
        if low.startswith(var) and (len(token) == len(var) or token[len(var)] in "/\\"):
            return str(home) + token[len(var):]
    return token


def _operands(args: Iterable[str]) -> Iterable[str]:
    """Each non-flag arg, and the value of a ``--opt=value`` flag."""
    for tok in args:
        if _sg._is_flag(tok):
            if "=" in tok:
                yield tok.split("=", 1)[1]
            continue
        yield tok


def _nested_command(name: str, args: Iterable[str]) -> Optional[str]:
    """The command line a shell is told to run (``sh -c``, ``cmd /c``,
    ``powershell -Command``), or None."""
    if name not in _SHELLS:
        return None
    argv = list(args)
    for i, tok in enumerate(argv):
        if tok.casefold() in _SHELL_COMMAND_FLAGS and i + 1 < len(argv):
            rest = argv[i + 1:]
            rest[0] = rest[0].strip("'\"")
            return " ".join(rest)
    return None


def _check_shell(command: str, cwd: Optional[Path], targets: Targets, home: Path,
                 depth: int = 0) -> Optional[str]:
    """The first protected target *command* reaches in any of the shell
    guard's quoting dialects, or None."""
    for segments in _sg._parses(command):
        label = _check_segments(segments, cwd, targets, home, depth)
        if label:
            return label
    return None


def _check_segments(segments, cwd: Optional[Path], targets: Targets, home: Path,
                    depth: int) -> Optional[str]:
    current = _sg._canon(str(cwd)) if cwd is not None else None
    for seg in segments:
        name, args = _sg._argv(seg)
        if not name:
            continue
        label = _localm_command(name, list(args))
        if label:
            return label
        nested = _nested_command(name, args)
        if nested and depth < _MAX_NESTING:
            label = _check_shell(nested, cwd, targets, home, depth + 1)
            if label:
                return label
        tree = name in _TREE_VERBS
        for tok in _operands(args):
            tok = _expand_home_vars(tok, home)
            label = _match_shell_path(_sg._norm_target(tok, current), targets, tree=tree)
            if label:
                return label
            label = _match(_dotdot_form(tok, current), targets, tree=tree)
            if label:
                return label
        for _op, target in seg.redirects:
            target = _expand_home_vars(target, home)
            label = _match_shell_path(_sg._norm_target(target, current), targets, tree=False)
            if label:
                return label
            label = _match(_dotdot_form(target, current), targets, tree=False)
            if label:
                return label
        if name == "cd":
            current = _sg._cd_destination(args, current)
    return None


def _resolved_form(norm_path: Optional[str]) -> Optional[str]:
    """The symlink- and junction-resolved canonical form of the canonical path
    *norm_path*, or None when it is not a local absolute path (relative, UNC)
    or cannot be resolved. A ``<home>`` form is resolved under the user's home
    directory. Never touches a UNC or device path (``pathsafe.is_unc_or_device_path``)."""
    from localm.pathsafe import is_unc_or_device_path
    if not norm_path or is_unc_or_device_path(norm_path):
        return None
    if norm_path == _sg._HOME or norm_path.startswith(_sg._HOME + "/"):
        try:
            norm_path = Path.home().as_posix().rstrip("/") + norm_path[len(_sg._HOME):]
        except (RuntimeError, OSError):
            return None
    if _sg._canon(norm_path) is None:
        return None
    try:
        real = _local_realpath(norm_path)
    except (OSError, ValueError):
        return None
    return _sg._canon(real) if real else None


def _match_shell_path(norm_path: Optional[str], targets: Targets, *,
                      tree: bool) -> Optional[str]:
    """:func:`_match` of a shell operand, as written and then resolved through
    symlinks and junctions (see :func:`_resolved_form`)."""
    label = _match(norm_path, targets, tree=tree)
    if label:
        return label
    return _match(_resolved_form(norm_path), targets, tree=tree)


def _patch_paths(diff: str) -> list[str]:
    out = []
    for line in str(diff or "").splitlines():
        if line.startswith(("+++ ", "--- ")):
            path = line[4:].split("\t", 1)[0].strip()
            if path.startswith(("a/", "b/")):
                path = path[2:]
            if path and path != "/dev/null":
                out.append(path)
    return out


PROJECT_IN_DATA = ("The project lies in LocaLM's data folder. "
                   "A session without shell rights does not open there.")


class ProjectInDataFolder(ValueError):
    """A restricted session asked to open inside localm's data folder."""


def _within_folder(norm_path: str, targets: Targets) -> bool:
    """Whether *norm_path* is localm's data folder or lies inside it."""
    return any(norm_path == folder or norm_path.startswith(folder + "/")
               for folder in targets.folders)


def in_data_folder(path, cwd: Optional[Path] = None, *,
                   targets: Optional[Targets] = None) -> bool:
    """Whether *path*, relative to *cwd*, is localm's data folder or lies inside it,
    as written or through links. Pass *targets* (``protected_targets()``) to reuse
    them across many paths. A path through more links than can be followed counts
    as inside."""
    if targets is None:
        targets = protected_targets()
    if _too_many_links(str(path), cwd):
        return True
    return any(_within_folder(_norm(form), targets) for form in _file_forms(str(path), cwd))


class HiddenFilter:
    """Whether a file or folder found by looking through *cwd* is localm's data
    folder or lies inside it. A folder is judged once and a file that is no link by
    its folder, so a large project is looked through fast; :meth:`forget` drops what
    was judged, for a later look. Only for names found on disk, never for a path a
    model wrote."""

    def __init__(self, cwd: Path, targets: Targets) -> None:
        self._cwd, self._targets = cwd, targets
        self._folders: dict[str, bool] = {}

    def forget(self) -> None:
        self._folders.clear()

    def _folder(self, path: str) -> bool:
        if path not in self._folders:
            self._folders[path] = in_data_folder(path, self._cwd, targets=self._targets)
        return self._folders[path]

    def __call__(self, path: Path) -> bool:
        full = os.path.join(str(self._cwd), str(path))
        # A link that is not followed, and what lies behind it, is judged by the folder the link stands in.
        # What is no link and lies in a folder already judged is behind none.
        if full not in self._folders and (os.path.dirname(full) not in self._folders or _is_link(full)):
            while far_share(full, self._cwd) is not None:
                full = os.path.dirname(full)
        if full in self._folders or os.path.isdir(full) or _is_link(full):
            return self._folder(full)
        return self._folder(os.path.dirname(full))


def data_folder_within(folder: Path, *, targets: Optional[Targets] = None) -> bool:
    """Whether localm's data folder lies inside *folder* or is it, so that a search
    of *folder* would meet it."""
    if targets is None:
        targets = protected_targets()
    outer = [_norm(form) for form in _file_forms(str(folder), None)]
    return any(data == top or data.startswith(top + "/")
               for data in targets.folders for top in outer)


def _opened_forms(value: str, cwd: Optional[Path]) -> list[str]:
    """The canonical form of the file a file tool opens for the path *value* in
    *cwd* (``tools.base._confine``); [] when it opens none, or when a link on the
    way leads to a network path other than the project's own drive or share
    (:func:`real_local`), which is not followed here."""
    if cwd is None:
        return []
    from localm.pathsafe import is_unc_or_device_path

    from .tools.base import _confine
    try:
        if (is_unc_or_device_path(value)
                or real_local(os.path.join(str(cwd), value.strip()), str(cwd)) is None):
            return []
        found = _confine(near_path(cwd), value)
    except (OSError, ValueError):
        return []
    canon = _sg._canon(str(found))
    return [canon] if canon else []


def check(call_name: str, args: dict, cwd: Optional[Path], *,
          shell_args: Iterable[str] = (), path_args: Iterable[str] = (),
          paths: Iterable[str] = (), home: Optional[Path] = None,
          whole_folder: bool = False) -> Optional[str]:
    """The label of the first protected target the call reaches, or None.

    *shell_args* name the args holding a command line, *path_args* the args
    holding a file path or a pattern (``glob``, and ``search_files``' ``pattern``;
    of a pattern the part before its first wildcard is checked), and *paths* are
    further target paths (nested or list args). A path is checked as written, as
    the file the file tools open for it, and, when it holds a wildcard, by the part
    before the first one.
    A ``search_replace`` glob also hits when its fixed part names a folder that
    contains a protected entry; a glob with no fixed part (the working folder)
    does not. ``patch_file``'s diff headers are checked as paths too. A path
    through more links than can be followed is a hit of its own. With
    *whole_folder* a path anywhere inside the data folder hits, not only the
    folder itself and its protected entries. Raises
    on an internal error; the caller must then treat the call as a hit."""
    if home is None:
        from localm.config import home_dir
        home = home_dir()
    targets = protected_targets(home)
    for arg in shell_args:
        command = args.get(arg)
        if isinstance(command, str) and command.strip():
            label = _check_shell(command, cwd, targets, home)
            if label:
                return label
    values = [(args.get(a), a == "glob" or (a == "pattern" and call_name == "search_files"))
              for a in path_args]
    values.extend((value, False) for value in paths)
    if call_name == "patch_file":
        values.extend((value, False) for value in _patch_paths(args.get("diff", "")))
    for value, is_pattern in values:
        if not value or not isinstance(value, str):
            continue
        cut = min((i for i in (value.find(c) for c in "*?[") if i >= 0), default=-1)
        stem = value if cut < 0 else value[:cut]
        if _too_many_links(stem if is_pattern else value, cwd):
            return _TOO_MANY_LINKS_LABEL
        forms = _file_forms(stem or ".", cwd) if cut >= 0 else []
        if cut < 0 or not is_pattern:
            forms += _file_forms(value, cwd) + _opened_forms(value, cwd)
        tree = (call_name == "search_replace"
                and stem.strip().rstrip("/\\") not in ("", "."))
        for form in forms:
            label = _match(form, targets, tree=tree)
            if label:
                return label
            if whole_folder and _within_folder(_norm(form), targets):
                return _FOLDER_LABEL
    return None
