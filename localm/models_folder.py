# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whose the files in the models folder are.

localm's own folder is ``<data>/models``. In a shared install it is
``<data>/models/localm``: one that was new when its ``models`` was a link or held files,
or when its data folder held anything that is not localm's. ``models-folder.json`` in
the data folder keeps that answer, the models taken off the list whose files stay, the
choice "always do this for this folder", notes of localm's own files, which tell them
from others' when ``models`` became a link later, where a link that ``models`` was at
first led (``target``), and where the data folder has been (:func:`former_parts`).

Stdlib and :mod:`localm.storekit` only at module level: configuration imports it."""

from __future__ import annotations

import ctypes
import functools
import json
import logging
import os
import re
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from localm.storekit import READ_ABSENT, READ_CURRENT, atomic_write, read_json_state, store_lock

FILE = "models-folder.json"
logger = logging.getLogger("localm")
# Taken before the lock file, which refuses a second thread of the same process.
_LOCK = threading.Lock()

MODELS = "models"
OWN = "localm"
# The models folder localm downloads ComfyUI models into, in the data folder.
COMFY_MODELS = "comfyui-models"
# What a ComfyUI of the person's own is told about it, and what localm keeps about that
# (localm.media.comfy_own).
COMFY_PATHS_FILE = "localm_model_paths.yaml"
COMFY_OWN_FILE = "comfy-own.json"

DATA_MARKER = ".localm-data"

# The top-level names localm itself creates inside its data folder. In a data
# folder that already existed before setup, only these (and the marker) are
# removed by "delete saved data". Kept in sync with the package by
# test_data_entries_cover_every_data_dir_child.
DATA_FILES = frozenset({
    "config.json", "registry.json", "instance_id.txt", "auth.key", "auth.json",
    "auth.kdf.json", "sessions.json", "model_source_credentials.json",
    "model_meta.json", "runtime_breakdowns.json", "coder-projects.json", "coder-hook-trust.json",
    "coder-job-choices.json", "coder-schedule-choices.json", "coder-test-choices.json", "prompts.json",
    "launcher.json", "chat-memory.md", "model_refs.migrated", "models-folder.json",
    COMFY_PATHS_FILE, COMFY_OWN_FILE,
})
DATA_DIRS = frozenset({
    "models", "cache", "logs", "run", "sessions", "bug-reports", "tls", "updates",
    "plugins", "rag", "memory", "chats", "coder", "checkpoints", "jobs",
    "activity", "uploads", "share_inbox", "gui_images", "gui_video", "gui_music",
    "gallery_index", "workflows", "mcp-images", "comfyui", "comfyui-models",
    "skills", "app-window", "runtimes", "voices", "tmp", "locks", "pending-pulls", "envs",
    "plugin-load",
})
# The files of the lock of the managed ComfyUI, this version's and the folder of 0.3.7.
_LOCK_ENTRIES = frozenset({"comfyui.update.flock", "comfyui.update.lock"})
DATA_ENTRIES = frozenset({DATA_MARKER}) | DATA_FILES | DATA_DIRS | _LOCK_ENTRIES
_DATA_PATTERNS = ("comfy-launch-*.log", "comfy-launched-*.json")

# The entries of the data folder that hold a key, the settings or the scheduled
# jobs, and what each is.
SECRET_ENTRIES: tuple[tuple[str, str], ...] = (
    ("auth.key", "localm's owner API key"),
    ("auth.json", "localm's API key store"),
    ("auth.kdf.json", "localm's owner key records"),
    ("sessions.json", "localm's browser session store"),
    ("config.json", "localm's settings"),
    ("config.json.bak", "localm's settings backup"),
    ("model_source_credentials.json", "localm's model-source credentials"),
    ("run", "localm's running-instance registry"),
    ("tls/ca.key", "localm's local CA private key"),
    ("tls/server.key", "localm's TLS server private key"),
    ("coder-hook-trust.json", "localm's coder hook and MCP server trust store"),
    ("jobs", "localm's scheduled jobs"),
    ("coder-schedule-choices.json", "localm's answers for the coder's scheduled jobs"),
)

#: How the path of the copy of the data begins that a downgrade leaves (``updater``).
_DATA_COPIES = "updates/data-before-"

# Files only a data folder localm has used holds.
_USED = ("registry.json", "registry.json.bak", DATA_MARKER)
# Names the system puts into a folder by itself, in lower case.
_SYSTEM_NAMES = frozenset({"desktop.ini", "thumbs.db", ".ds_store", "lost+found",
                           "$recycle.bin", "system volume information"})


def is_data_entry(name: str) -> bool:
    """Whether *name* is a top-level entry localm creates in its data folder:
    one of DATA_ENTRIES, a ``comfy-launch-*.log`` or ``comfy-launched-*.json``, or the ``.lock`` / ``.bak`` /
    ``.<suffix>.tmp`` companion of one of localm's own files."""
    import fnmatch
    if name in DATA_ENTRIES:
        return True
    if any(fnmatch.fnmatchcase(name, p) for p in _DATA_PATTERNS):
        return True
    for f in DATA_FILES:
        if name in (f + ".lock", f + ".bak") or (
                name.startswith(f + ".") and name.endswith(".tmp")):
            return True
    return False


@functools.lru_cache(maxsize=4096)
def _is_folder(path: str, dev: int, ino: int) -> bool:
    """Whether *path* is the folder with this device and file number."""
    try:
        st = os.stat(path)
    except OSError:
        return False
    return (st.st_dev, st.st_ino) == (dev, ino)


def look_anew() -> None:
    """Forget which folders ``below`` has looked at, and where the entries of a data folder that
    are links lead to."""
    _is_folder.cache_clear()
    _linked_entries.cache_clear()


def below(path, folder, top: Optional[os.stat_result] = None) -> Optional[str]:
    """*path* (resolved, or below no link) relative to *folder*, "" for the folder
    itself, however the folder is spelled; None when it does not lie in it. *top*:
    ``os.stat(folder)``, when it is there already."""
    try:
        top = top or os.stat(folder)
    except OSError:
        return None
    for d in (Path(path), *Path(path).parents):
        if _is_folder(str(d), top.st_dev, top.st_ino):
            rel = os.path.relpath(path, d)
            return "" if rel == "." else rel
    return None


# Folders of the data folder that plugins and the coder fill, besides DATA_DIRS.
_FILLED_BY_OTHERS = frozenset({"plugin-data", "toolchains"})


def data_parts(path, home, top: Optional[os.stat_result] = None) -> tuple:
    """The parts of *path* below localm's data folder *home*, the first in lower case, when that is
    something localm or a plugin keeps there (``is_data_entry``, ``_FILLED_BY_OTHERS``, a file set
    aside as unreadable); empty for any other path. *path* is resolved, or below no link; an
    entry that is a link to another folder counts there too. *top*: ``os.stat(home)``,
    when it is there already."""
    rel = below(path, home, top)
    if rel is None:
        for name, target in _linked_entries(str(home), top.st_mtime_ns if top else _changed_at(home)):
            inner = below(path, target)
            if inner is not None:
                return (name, *Path(inner).parts) if inner else (name,)
        return ()
    first, *rest = Path(rel).parts if rel else ("",)
    return (first.lower(), *rest) if is_kept_entry(first) else ()


@functools.lru_cache(maxsize=4096)
def is_kept_entry(name: str) -> bool:
    """Whether *name* is a top-level entry of a data folder that localm or a plugin keeps there
    (``data_parts``)."""
    low = name.lower()
    stem, aside, _when = low.partition(".unreadable-")
    return (is_data_entry(name) or is_data_entry(low) or low in _FILLED_BY_OTHERS
            or bool(aside) and is_data_entry(stem))


def was_data_folder(folder: str) -> bool:
    """Whether *folder* holds what only a data folder localm has used holds."""
    return any(os.path.exists(os.path.join(folder, name)) for name in _USED)


# ---------------------------------------------------------------- where it has been

# By data folder: the places known in this process, which stay known when the file cannot be
# read, with the state of the file they were read from; when a read failed last; and when a
# write was refused last. The first two under the lock, which is never held during a write.
_known: dict[str, tuple[dict, tuple]] = {}
_unread: dict[str, float] = {}
_refused: dict[str, float] = {}
_KNOWN_LOCK = threading.Lock()
_READ_PAUSE_S = 5
_PAUSE_S = 60


def _of_windows(text: str) -> bool:
    return os.name == "nt" or bool(re.match(r"[A-Za-z]:[\\/]|\\\\", text))


def place_text(path) -> str:
    """*path* as places are compared: for a Windows path, also on another system, with "/" and
    in lower case. A folder has no "/" at its end."""
    text = str(path)
    return (text.replace("\\", "/").lower() if _of_windows(text) else text).rstrip("/")


def _as_places(kept: Optional[dict]) -> dict:
    found = (kept or {}).get("places")
    return {str(p): inside for p, inside in found.items() if isinstance(inside, str) and place_text(p)
            } if isinstance(found, dict) else {}


def _within(since: dict, home: str, seconds: float) -> bool:
    return time.monotonic() < since.get(home, float("-inf")) + seconds


def places(home) -> dict:
    """``{path: ""}`` of each path the data folder *home* has or had, and ``{path: name}`` of
    each folder that its entry *name* is or was a link to. What was known once in this process
    stays known, also while the file cannot be read, which is tried again after some seconds;
    when the file does not hold it any more, it is written again."""
    home, lost = str(home), False
    with _KNOWN_LOCK:
        known, seen = _known.get(home, ({}, ()))
        try:
            st = os.stat(os.path.join(home, FILE))
            now = st.st_mtime_ns, st.st_size
        except OSError:
            return known
        if now == seen or _within(_unread, home, _READ_PAUSE_S):
            return known
        kept = _read(Path(home))
        if kept is None:
            _unread[home] = time.monotonic()
            kept, now = read_json_state(Path(home) / (FILE + ".bak"), dict)[0], ()
        else:
            lost = not known.keys() <= _as_places(kept).keys()
        known = {**known, **_as_places(kept if isinstance(kept, dict) else None)}
        _known[home] = known, now
    if lost:
        _write_places(home, known)
    return known


def _write_places(home: str, known: dict) -> None:
    """Add *known* to the places in the file, when the data folder is there. When that is
    refused, which is logged, it is not tried again for a minute."""
    if not os.path.isdir(home) or _within(_refused, home, _PAUSE_S):
        return
    try:
        _change(Path(home), lambda d: d.update(places={**d.get("places", {}), **known}))
    except OSError as e:
        _refused[home] = time.monotonic()
        logger.info("could not keep where the data folder has been: %s", e.strerror or type(e).__name__)


def add_places(home, found: dict) -> None:
    """Keep *found* (``{path: inside}``, see ``places``) for the data folder *home*, those
    that are not known yet. When they cannot be written they are known while this process runs,
    and written with the next ones."""
    home = str(home)
    places(home)
    with _KNOWN_LOCK:
        known, seen = _known.get(home, ({}, ()))
        texts = {place_text(p) for p in known}
        new = {str(p): inside for p, inside in found.items() if place_text(p) and place_text(p) not in texts}
        if not new:
            return
        known = {**known, **new}
        _known[home] = known, seen
    _write_places(home, known)


def former_parts(path, home, known: Optional[dict] = None) -> tuple:
    """``data_parts`` of *path* by the text of ``places``, for a folder that is there or gone:
    of the innermost place in which it is something localm or a plugin keeps. *known*:
    ``places(home)``, when it is there already."""
    text, spelled = place_text(path), str(path)
    known = places(home) if known is None else known
    fit = [(place, inside) for p, inside in known.items() if text.startswith((place := place_text(p)) + "/")]
    names = (spelled.replace("\\", "/") if _of_windows(spelled) else spelled).split("/") if fit else []
    for place, inside in sorted(fit, key=lambda f: -len(f[0])):
        parts = [p for p in [inside, *names[place.count("/") + 1:]] if p]
        if parts and is_kept_entry(parts[0]):
            return (parts[0].lower(), *parts[1:])
    return ()


def data_folders(home) -> list:
    """The data folder *home*, and each folder that one of its entries is a link to."""
    return [home, *(target for _name, target in _linked_entries(str(home), _changed_at(home)))]


def linked_folders(home) -> dict:
    """``{path: name}`` of each folder that an entry of the data folder *home* is a link to."""
    return {target: name for name, target in _linked_entries(str(home), _changed_at(home))}


def _changed_at(folder) -> int:
    try:
        return os.stat(folder).st_mtime_ns
    except OSError:
        return 0


@functools.lru_cache(maxsize=8)
def _linked_entries(home: str, _changed: int) -> tuple:
    """``(name, target)`` of each folder in *home* that localm keeps and that is a link, the
    models folder not among them. *_changed*: when *home* was changed."""
    out = []
    for name in sorted(DATA_DIRS | _FILLED_BY_OTHERS):
        path = os.path.join(home, name)
        if name != MODELS and (os.path.islink(path) or os.path.isjunction(path)):
            out.append((name, os.path.realpath(path)))
    return tuple(out)


#: Makes the look at whose the files of the data folder are (``media.gallery.DataFileOwners``);
#: set by the server, which knows keys and galleries.
_data_file_owners: Optional[Callable[[], Any]] = None


def set_data_file_owners(make: Callable[[], Any]) -> None:
    """Make *make* the answer of :func:`data_file_owners`."""
    global _data_file_owners
    _data_file_owners = make


def data_file_owners() -> Any:
    """A new look at whose the files of the data folder are, for one request or one run: it
    reads each list once. None in a program without a server, where no file is a key's."""
    return _data_file_owners() if _data_file_owners is not None else None


def is_secret_entry(rel: str) -> bool:
    """Whether *rel*, a path below a data folder with either slash, is an entry of
    SECRET_ENTRIES, lies in one, or is a copy localm writes beside such a file
    (.bak, .tmp)."""
    low = rel.replace("\\", "/").lower()
    return any(low == name or low.startswith(name + "/")
               or "." in name and low.startswith(name + ".") for name, _ in SECRET_ENTRIES)


def in_data_copy(rel: str) -> bool:
    """Whether *rel*, a path below a data folder with either slash, lies in a copy of the
    data folder made before a downgrade."""
    return rel.replace("\\", "/").lower().startswith(_DATA_COPIES)


def secret_entries_in(names) -> set:
    """Those of *names*, the file names of an archive, that ``is_secret_entry`` says
    of a data folder in it: a folder with the marker, or with the settings and the
    model list."""
    folders: dict = {}
    for name in names:
        folder, slash, last = name.replace("\\", "/").rpartition("/")
        folders.setdefault(folder + slash, set()).add(last)
    homes = [f for f, held in folders.items()
             if DATA_MARKER in held or {"config.json", "registry.json"} <= held]
    return {n for n in names for h in homes
            if n.replace("\\", "/").startswith(h) and is_secret_entry(n[len(h):])}


# ---------------------------------------------------------------- whose folder

def is_link(path) -> bool:
    """Whether *path* is a symbolic link, a junction, or the place of a mounted drive or
    folder."""
    return _points_away(path) or os.path.ismount(path) or _mounted(str(path))


def _points_away(path) -> bool:
    """Whether *path* is a symbolic link or a junction, also one that leads nowhere."""
    isjunction = getattr(os.path, "isjunction", lambda _p: False)
    return os.path.islink(path) or isjunction(path)


def _mounted(path: str) -> bool:
    """Whether Linux lists *path* as a mount, also one of a folder on the same disk."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as f:
            places = [line.split(" ")[4] for line in f if line.count(" ") > 4]
    except OSError:
        return False
    here = os.path.join(os.path.realpath(os.path.dirname(os.path.abspath(path))),
                        os.path.basename(path))
    return here in (re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), p) for p in places)


def not_connected(home: Path) -> bool:
    """Whether the models folder is a link that leads nowhere."""
    return os.path.lexists(home / MODELS) and not (home / MODELS).exists()


def not_connected_text(home: Path) -> str:
    """What the user is told while the models folder leads nowhere, else an empty string."""
    return (f"Your models folder is not connected: {os.path.realpath(home / MODELS)}"
            if not_connected(home) else "")


def _foreign(home: Path) -> bool:
    """Whether *home* holds anything that is neither localm's nor the system's."""
    return any(not is_data_entry(n) and n.lower() not in _SYSTEM_NAMES
               for n in os.listdir(home))


def is_shared(own: Path) -> bool:
    """Whether localm's own folder *own* lies in a models folder it shares."""
    return own.name == OWN and own.parent.name == MODELS


def data_folder(own: Path) -> Path:
    """The data folder localm's own folder *own* belongs to."""
    return own.parent.parent if is_shared(own) else own.parent


def own_folder(home: Path) -> Path:
    """localm's own folder in the data folder *home*: the kept answer, else what the
    folder shows now. A folder that cannot be looked into counts as shared. Without an
    answer, or while it cannot be read, a ``models/localm`` that is there is localm's."""
    kept = _read(home)
    models = home / MODELS
    if kept and "shared" in kept:
        shared = bool(kept["shared"])
    elif (models / OWN).is_dir():
        shared = True
    elif kept is None or any((home / n).exists() for n in _USED):
        shared = False
    else:
        try:
            shared = (is_link(models) or models.is_dir() and any(models.iterdir())
                      or home.is_dir() and _foreign(home))
        except OSError:
            shared = True
    return models / OWN if shared else models


def remember(home: Path, own: Path) -> None:
    """Keep the answer that *own* is localm's folder, and what ``models`` is now, unless an
    answer is kept already: ``link`` is False for a folder, True for a link and "mount" for
    a mounted drive or folder; for a link also ``target``, where it leads, which a record
    without one gets at the next call at which the link leads to something. What is kept follows :func:`_link`, and a damaged file is
    written anew."""
    kept = _read(home)
    models = home / MODELS
    if kept is None:
        return
    if "shared" not in kept:
        answer = {"shared": is_shared(own),
                  "link": _points_away(models) or is_link(models) and "mount"}
        if answer["link"] is True and models.exists():
            answer["target"] = os.path.realpath(models)
        _change(home, lambda d: d.update({**answer, **d}))
    elif _link(home, kept) != kept.get("link") or _damaged(home / FILE):
        _change(home, lambda d: d.update(link=_link(home, d)))
    elif kept.get("link") is True and "target" not in kept and models.exists():
        _change(home, lambda d: d.setdefault("target", os.path.realpath(models)))


def _link(home: Path, kept: dict):
    """What *kept* says of ``models``, corrected by what it is now: False once the link of
    the first start is gone, or a link stands where a drive was mounted. An empty folder in
    place of a mount stays "mount": the drive can be away."""
    link, models = kept.get("link"), home / MODELS
    if link is True and not is_link(models) or link == "mount" and _points_away(models):
        return False
    return link


def _leads_elsewhere(home: Path, kept: dict) -> bool:
    """Whether ``models`` was a link at first and leads to another folder now than the
    ``target`` kept for it. False without a kept one, and once the link of the first start
    is gone."""
    target = kept.get("target")
    return (_link(home, kept) is True and isinstance(target, str)
            and place_text(os.path.realpath(home / MODELS)) != place_text(target))


# ---------------------------------------------------------------- the file

# In place of ``link``: nothing says whose the files are, so each counts as another program's.
_UNKNOWN = "unknown"


def _read(home: Path) -> Optional[dict]:
    """What is kept for *home*, empty when nothing is; None when the file is there and
    cannot be read, also after waiting for another process that is replacing it. For a
    damaged file it is what the ``.bak`` holds; when that is damaged or gone too, what the
    folder shows: ``models/localm`` is there only in a shared one."""
    data, state = read_json_state(home / FILE, dict)
    if not isinstance(data, dict) or state not in (READ_CURRENT, READ_ABSENT):
        if not _damaged(home / FILE):
            return None
        backup = home / (FILE + ".bak")
        data, state = read_json_state(backup, dict)
        if state == READ_ABSENT or _damaged(backup):
            return {"shared": (home / MODELS / OWN).is_dir(), "link": _UNKNOWN}
        if state != READ_CURRENT or not isinstance(data, dict):
            return None
    return {k: v for k, v in data.items()
            if k not in ("notes", "off_list", "places") or isinstance(v, dict)}


def _damaged(path: Path) -> bool:
    """Whether the file *path* can be read and does not hold what localm writes."""
    try:
        return not isinstance(json.loads(path.read_bytes().decode("utf-8-sig")), dict)
    except OSError:
        return False
    except (ValueError, RecursionError):
        return True


def is_kept(home: Path) -> bool:
    """Whether anything but ``places`` is kept for *home*, readable or not."""
    kept = _read(home)
    return kept is None or bool(kept.keys() - {"places"})


def _change(home: Path, change: Callable[[dict], object]) -> None:
    """Read, *change* and write what is kept for *home*, first the file, then the same to
    its ``.bak``. The file is on the disk before the ``.bak`` is touched. Raises OSError,
    and leaves both as they are, when the file cannot be read or written."""
    with _LOCK, store_lock(home / FILE):
        data = _read(home)
        if data is None:
            raise OSError(f"{home / FILE} cannot be read, so it was not changed")
        change(data)
        text = json.dumps(data, indent=2) + "\n"
        atomic_write(home / FILE, text)
        try:
            with open(home / FILE, "rb+") as f:
                os.fsync(f.fileno())
            atomic_write(home / (FILE + ".bak"), text)
        except OSError as e:
            logger.warning("could not write %s: %s", home / (FILE + ".bak"), e)


def through(own: Path) -> Optional[Callable[[str], str]]:
    """How a path is written that lies where the link ``models`` leads to: through
    ``models``. None when ``models`` is no link."""
    models = str(data_folder(own) / MODELS)
    real = os.path.realpath(models).rstrip("/\\")
    if not real or not is_link(models):
        return None

    def write(path: str) -> str:
        inside = (os.path.normcase(path[:len(real)]) == os.path.normcase(real)
                  and path[len(real):][:1] in ("/", os.sep))
        return models + path[len(real):] if inside else path
    return write


# ---------------------------------------------------------------- notes of localm's files

def became_link(home: Path) -> bool:
    """Whether only the notes tell localm's files: ``models`` was localm's own folder and is a
    link now, or it was a link at first and leads elsewhere now (:func:`_leads_elsewhere`).
    True as well while nothing says what it was."""
    kept = _read(home)
    if kept is None:
        return True
    link = _link(home, kept)
    return (link == _UNKNOWN or link is False and is_link(home / MODELS)
            or _leads_elsewhere(home, kept))


def _marks(home: Path, paths: Iterable[Path]) -> Iterator[tuple[str, list]]:
    """``(key, [size, time, creation time])`` of each file among *paths* and in the folders
    among them that lies in ``models``, hidden ones left out. The creation time is 0 when
    the system does not give it, and for a file that has a second name elsewhere."""
    for path in paths:
        top = key(home, path) or ""
        if not top.startswith(MODELS + "/"):
            continue
        for f in [path] if path.is_file() else path.rglob("*"):
            k = top if f == path else f"{top}/{f.relative_to(path).as_posix()}"
            if f.is_file() and not any(part.startswith(".") for part in k.split("/")):
                st = f.stat()
                yield k, [st.st_size, st.st_mtime, _born(f, st) if st.st_nlink < 2 else 0]


def _born(path: Path, st: os.stat_result) -> float:
    """When the file *path* was made, 0 when the system does not tell. Python gives it on
    Windows and macOS; on Linux the system call ``statx`` does."""
    if hasattr(st, "st_birthtime") or not sys.platform.startswith("linux"):
        return getattr(st, "st_birthtime", 0)
    statx, found = getattr(ctypes.CDLL(None), "statx", None), ctypes.create_string_buffer(256)
    at_fdcwd, btime = -100, 0x800
    if statx is None or statx(at_fdcwd, os.fsencode(path), 0, btime, found) != 0:
        return 0
    (given,), (sec, nsec) = struct.unpack_from("I", found), struct.unpack_from("qI", found, 80)
    return sec + nsec / 1e9 if given & btime else 0


def note(home: Path, paths: Iterable[Path], *, own: bool = False) -> None:
    """Note the files *paths*, and those in the folders among them, as localm's. After
    ``models`` became a link only with *own*: localm put them there itself. In one that was a
    link at first nothing is noted until it is a folder with files again, or, with *own*, it
    leads elsewhere. What cannot be noted is logged; it counts as another program's then."""
    kept = _read(home) or {}
    link, linked = _link(home, kept), is_link(home / MODELS)
    moved = _leads_elsewhere(home, kept)
    if (kept.get("shared") or link is None or linked and link in (True, "mount") and not moved
            or not own and (linked or link == _UNKNOWN)):
        return
    old = kept.get("notes") or {}
    try:
        new = {k: m for k, m in _marks(home, paths) if k not in old
               or old[k][:2] != m[:2] or m[2] > old[k][2]}
        for k, m in new.items():
            # Other content under the name and creation time of the noted file came in now.
            if not own and k in old and 0 < m[2] <= old[k][2]:
                m[2] = time.time()
        if new:
            _change(home, lambda d: (d.update(link=moved or link == _UNKNOWN and link),
                                     d.setdefault("notes", {}).update(new)))
        elif link != kept["link"]:
            _change(home, lambda d: d.update(link=link))
    except OSError as e:
        logger.warning("could not note localm's own model files: %s", e)


def noted(home: Path, paths: Iterable[Path]) -> bool:
    """Whether every file of the model *paths* is as noted: its size, its time (within two
    seconds), and not made earlier. False when one was never noted, cannot be read, or the
    system does not tell when it was made."""
    notes = (_read(home) or {}).get("notes") or {}
    try:
        now = list(_marks(home, paths))
    except OSError:
        return False
    return bool(now) and all(
        k in notes and m[0] == notes[k][0] and abs(m[1] - notes[k][1]) <= 2
        and m[2] and notes[k][2] and m[2] >= notes[k][2] - 2 for k, m in now)


# ---------------------------------------------------------------- off the list

def key(home: Path, path) -> Optional[str]:
    """*path* as ``models/...`` or as a path in the data folder *home*, whatever a link
    leads to; None when it lies in neither."""
    real = os.path.realpath(path)
    for root, name in ((home / MODELS, MODELS), (home, "")):
        base = os.path.realpath(root)
        try:
            inside = os.path.commonpath([base, real]) == os.path.commonpath([base])
        except ValueError:
            continue
        if inside and os.path.normcase(real) != os.path.normcase(base):
            return Path(name, os.path.relpath(real, base)).as_posix()
    return None


def _stamp(path: Path) -> Optional[list]:
    """The size of the file or folder *path* and its newest time; None when it is gone."""
    try:
        files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
        stats = [p.stat() for p in files]
    except OSError:
        return None
    return [sum(s.st_size for s in stats), int(max(s.st_mtime for s in stats))] if stats else None


def off_list(home: Path) -> dict:
    """``{key: {"name", "entry", "stamp"}}`` of the models taken off the list."""
    rows = (_read(home) or {}).get("off_list")
    return {k: r for k, r in rows.items() if isinstance(r, dict)
            and isinstance(r.get("entry"), dict)} if isinstance(rows, dict) else {}


def off_paths(home: Path) -> set:
    """The real paths of the models off the list that have not changed since."""
    return {os.path.realpath(home / k) for k, r in off_list(home).items()
            if _stamp(home / k) == r.get("stamp") is not None}


def take_off(home: Path, path, name: str, entry: dict) -> None:
    """Keep the model at *path* off the list; *name* and *entry* bring it back."""
    k = key(home, path)
    if k is not None:
        row = {"name": name, "entry": entry, "stamp": _stamp(home / k)}
        _change(home, lambda d: d.setdefault("off_list", {}).update({k: row}))


def forget(home: Path, path) -> None:
    """Drop the model at *path* from the ones off the list."""
    rows = off_list(home)
    k = key(home, path) if rows else None
    if k in rows:
        _change(home, lambda d: d.get("off_list", {}).pop(k, None))


# ---------------------------------------------------------------- always

def always(home: Path) -> bool:
    """Whether files in the shared models folder are to be deleted as a rule, chosen for
    the folder ``models`` leads to now."""
    return (_read(home) or {}).get("always") == os.path.realpath(home / MODELS)


def set_always(home: Path, on: bool) -> None:
    value = os.path.realpath(home / MODELS) if on else None
    if always(home) != on:
        _change(home, lambda d: d.update(always=value))
