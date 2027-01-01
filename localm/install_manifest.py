# SPDX-License-Identifier: AGPL-3.0-or-later
"""Install provenance ledger - what setup created and where - and the uninstaller
that removes exactly that.

``record()`` merges what a setup step created into ``.localm-install.json`` at
the root of the clone. Setup calls it as it goes (after the environment is
created, when the data folder is chosen, and at the end), so an install that
stops half way still has a record of what it made. Paths are stored absolute.

``prepare_data()`` creates the data folder and records who owns what in it: a
folder setup created (or the clone's own ``home``) belongs to localm entirely;
in a folder that already existed, only localm's own top-level entries
(``DATA_ENTRIES``) that were not already there count as localm's.

``uninstall()`` plans and executes the removal. It removes only recorded items
and localm's own fixed in-clone locations (``.venv`` with its marker,
``.python``, ``.cache``, ``.uv``, ``home``, the runtime lib folder), classifies
anything it is not sure of as a warning (removed only with ``force``), refuses
dangerous targets outright (root, a drive root, $HOME, the clone, an ancestor of
it, a symlink), and never touches a path it has no record or fixed rule for.
The user's saved data (the data folder) is kept unless ``purge_data``.

Removal of the Python runtime the uninstaller itself runs on is DEFERRED: with
``defer_runtime`` (setup scripts and the graphical installer) the in-clone
runtime folders are never deleted in-process; their names are written to
``.localm-uninstall-pending`` and the calling shell deletes them after this
process exits, then deletes the pending file and the manifest.

The manifest is deleted only when everything recorded is gone; after a failure
it stays, so running uninstall again retries.

Setup also keeps a journal, ``.localm-setup-journal`` in the clone: one tab-separated
line per event (``begin`` / ``done`` a step, ``intend`` an artifact it is about to
create outside the clone, ``complete``, ``resume``). A setup that is killed leaves a
journal without ``complete``, so the next run can say where the last one stopped, and
uninstall treats a journaled shortcut or command it never got to record as if it had
been recorded (through the same checks). A step that was begun but never finished
while it could touch the user's profile is reported as a note.

Stdlib only, plus ``localm._home_cfg``, ``localm.models_folder`` (the names localm uses in
its data folder) and, inside the functions that read the manifest and list the files to
remove, ``localm.storekit``, ``localm.procs`` and ``localm.comfy_link`` (the link in a
ComfyUI of the user's own); these need the stdlib only themselves.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable, Optional

from localm import _home_cfg, models_folder
from localm.models_folder import (  # noqa: F401  (re-exported)
    DATA_DIRS, DATA_ENTRIES, DATA_FILES, DATA_MARKER, is_data_entry)

MANIFEST_NAME = ".localm-install.json"
PENDING_NAME = ".localm-uninstall-pending"
JOURNAL_NAME = ".localm-setup-journal"
SETUP_TMP_NAME = ".localm-setup-tmp"
#: Where setup keeps the output of a failed step for the problem report.
SETUP_FAILURE_NAME = ".localm-setup-failure.log"
HOME_CFG_NAME = _home_cfg.NAME
PORTABLE_HOME = "home"
SCHEMA_VERSION = 3

# Exit codes of `python -m localm.install_manifest uninstall`.
EXIT_OK = 0
EXIT_FAILED = 1          # something could not be removed; nothing deferred
EXIT_PARTIAL = 2         # finished, but an item you asked to remove was refused
EXIT_RUNNING = 3         # LocaLM is running from this folder; nothing touched
EXIT_ABORTED = 4         # the record is newer than this uninstaller
EXIT_INCOMPLETE = 5      # journal status: a setup started here and did not finish
EXIT_UNAVAILABLE = 3     # current-data / prepare-data --keep-current: the data folder
                         # this install is set to use does not exist right now

# In-clone runtime folders, by manifest key. Only these names are ever written
# to the pending file, and the shells accept only these names from it.
RUNTIME_DIRS: dict[str, str] = {"python_dir": ".python", "cache_dir": ".cache",
                                "uv_dir": ".uv"}
DEFERRABLE = (".venv",) + tuple(RUNTIME_DIRS.values())
# What an update keeps beside the venv (``localm.updater_components``): copies named
# ``..venv-<snapshot>``, each with this marker inside, and the folder a venv restore
# moves replaced files into.
_VENV_COPY_PREFIX = "..venv-"
_VENV_COPY_MARKER = ".localm-venv-copy"
_VENV_REPLACED_DIR = ".venv.localm-replaced"

_LIB_SENTINELS = (".gitignore", ".gitkeep")
_DEFAULT_LIB = ("runtime", "localm_llama_runtime", "lib")
_SHORTCUT_NAMES = ("localm.lnk", "localm.desktop")
_SHIM_NAMES = ("localm", "localm.cmd")
_LAUNCHER_DESKTOP = "LocaLM.desktop"

# LocaLM entries whose names other programs use too. In a data folder with no
# record of what was in it before LocaLM ("legacy"), these are kept.
_LEGACY_KEPT = frozenset({
    "models", "cache", "logs", "plugins", "workflows", "skills", "memory",
    "comfyui", "run", "jobs", "checkpoints", "uploads", "updates", "tls",
    "runtimes", "voices", "tmp", "locks", "config.json", "registry.json",
})

_ALL_KEYS = ("venv", "lib_dir", "lib_entries", "home_cfg", "data_dir",
             "data_created", "data_preexisting", "data_parents_created",
             "previous_data_dirs",
             "shortcut", "files", "runtime_contained", "python_dir", "cache_dir",
             "uv_cache_dir",
             "uv_dir", "uv_exe", "uv_shared_installed", "path_dir", "command_shim",
             "path_modified")


def manifest_path(root) -> Path:
    return Path(root) / MANIFEST_NAME


def pending_path(root) -> Path:
    return Path(root) / PENDING_NAME


def journal_path(root) -> Path:
    return Path(root) / JOURNAL_NAME


_JOURNAL_EVENTS = ("begin", "done", "abandon", "intend", "complete", "resume")
_INTENT_KINDS = ("shortcut", "command")
# Steps that can touch the user's profile: an unfinished one is reported.
_PROFILE_STEPS = {
    "menu-entry": "the application-menu or desktop entry",
    "global-command": "the global localm command (and the PATH change that goes with it)",
    "uv-bootstrap": "uv in its shared per-user location",
}


def journal_event(root, event: str, name: str = "", path: str = "") -> Path:
    """Append one event to the setup journal under *root*. ``begin``, ``done`` and
    ``abandon`` take a step *name* (``abandon`` closes a begun step that was
    refused before it changed anything, without recording it as finished);
    ``intend`` takes a *name* of ``shortcut`` or ``command`` and
    the *path* of the artifact setup is about to create. The line is written with a
    single append and flushed to disk, so a kill leaves either the whole line or
    none of it. Raises ValueError for a malformed event."""
    if event not in _JOURNAL_EVENTS:
        raise ValueError(f"unknown journal event {event!r}")
    fields = [event]
    if event in ("begin", "done", "abandon"):
        fields.append(name)
    elif event == "intend":
        if name not in _INTENT_KINDS:
            raise ValueError(f"unknown intent kind {name!r}")
        fields += [name, _plain_abs(path)]
    for f in fields[1:]:
        if not f or any(c in f for c in "\t\r\n"):
            raise ValueError(f"bad journal field {f!r}")
    target = journal_path(root)
    fd = os.open(str(target), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, ("\t".join(fields) + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return target


def journal_state(root) -> dict:
    """What the setup journal under *root* says. ``exists``; ``complete`` (the last
    run reached ``complete``); ``done`` (finished steps, in order); ``started``
    (steps begun and never finished); ``last_done``; ``intents`` as ``(kind, path)``
    pairs; ``resumed`` (how many times setup was re-run over an unfinished journal).
    A torn final line (no newline) and unrecognised lines are ignored."""
    state = {"exists": False, "complete": False, "done": [], "started": [],
             "last_done": "", "intents": [], "resumed": 0}
    try:
        text = journal_path(root).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return state
    state["exists"] = True
    lines = text.split("\n")
    lines.pop()  # whatever follows the last newline is not a whole line
    open_steps: list[str] = []
    for line in lines:
        parts = line.rstrip("\r").split("\t")
        ev = parts[0]
        if ev == "begin" and len(parts) == 2:
            state["complete"] = False
            if parts[1] not in open_steps:
                open_steps.append(parts[1])
        elif ev == "done" and len(parts) == 2:
            if parts[1] in open_steps:
                open_steps.remove(parts[1])
            if parts[1] not in state["done"]:
                state["done"].append(parts[1])
            state["last_done"] = parts[1]
        elif ev == "abandon" and len(parts) == 2:
            if parts[1] in open_steps:
                open_steps.remove(parts[1])
        elif ev == "intend" and len(parts) == 3 and parts[1] in _INTENT_KINDS:
            state["intents"].append((parts[1], parts[2]))
        elif ev == "complete":
            state["complete"] = True
            open_steps = []
        elif ev == "resume":
            state["resumed"] += 1
    state["started"] = open_steps
    return state


def journal_reset(root) -> None:
    """Delete the setup journal under *root* (a fresh install over a finished one)."""
    try:
        journal_path(root).unlink()
    except FileNotFoundError:
        pass


def describe_journal(state: dict) -> str:
    """One line saying how far the last setup got, for the next run to print."""
    if not state.get("exists"):
        return "no setup has started here"
    if state.get("complete"):
        return "the last setup finished"
    done, started = state.get("last_done"), state.get("started") or []
    after = f"after '{done}'" if done else "before finishing its first step"
    during = f", while running '{started[-1]}'" if started else ""
    return f"the last setup stopped {after}{during}"


def _with_journal_intents(m: Optional[dict], root: Path) -> Optional[dict]:
    """*m* with the shortcuts and command shims the journal says setup was about to
    create added as if they had been recorded, so uninstall checks and removes them
    through the same rules. Anything already recorded is left alone. Returns *m*
    itself when the journal adds nothing."""
    intents = journal_state(root)["intents"]
    if not intents:
        return m
    out = dict(m) if m else {"schema": SCHEMA_VERSION, "root": str(root)}
    files = list(out.get("files") or [])
    added = False
    for kind, path in intents:
        if kind == "shortcut":
            if not any(_same(path, f) for f in files) and not (
                    out.get("shortcut") and _same(path, out["shortcut"])):
                files.append(_plain_abs(path))
                added = True
        elif kind == "command" and not out.get("command_shim"):
            out["command_shim"] = _plain_abs(path)
            added = True
    if not added:
        return m
    out["files"] = files
    return _upgrade(out, root) if not m else out


def _abs(p) -> str:
    return str(Path(p).expanduser().resolve()) if p else ""


def _plain_abs(p) -> str:
    """Absolute without resolving links, so a symlinked folder stays visible as
    one to the guards."""
    return os.path.normpath(os.path.abspath(os.path.expanduser(str(p)))) if p else ""


def _same(a, b) -> bool:
    try:
        return os.path.normcase(os.path.abspath(str(a))) == \
            os.path.normcase(os.path.abspath(str(b)))
    except (TypeError, ValueError):
        return False


def _lib_entries(lib_dir: Optional[Path]) -> list:
    """Snapshot of the top-level names in *lib_dir* (files and folders) other
    than the tracked git sentinels: everything setup-llama provisioned there."""
    out: list = []
    if not lib_dir:
        return out
    try:
        for f in sorted(Path(lib_dir).iterdir()):
            if f.name not in _LIB_SENTINELS:
                out.append(f.name)
    except OSError:
        pass
    return out


# --------------------------------------------------------------------------- #
#  Reading and writing the record                                              #
# --------------------------------------------------------------------------- #

def load(root) -> Optional[dict]:
    from localm.storekit import retry_refused
    path = manifest_path(root)
    try:
        data = json.loads(retry_refused(lambda: path.read_text(encoding="utf-8"), path=path))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _upgrade(m: dict, root: Path) -> dict:
    """A manifest older than schema 3, in schema-3 terms.

    Schema 1 and 2 listed only binary suffixes (``binaries``), and the console
    setups recorded a custom data folder as created even when it already
    existed, so that claim is dropped: such a folder is treated as one that
    already existed, with its earlier contents unknown."""
    out = dict(m)
    if (out.get("schema") or 0) >= 3:
        return out
    if "lib_entries" not in out:
        out["lib_entries"] = list(out.get("binaries") or [])
    data_dir = out.get("data_dir") or ""
    if data_dir and not _same(data_dir, root / PORTABLE_HOME):
        out["data_created"] = False
        out["data_preexisting"] = None
    return out


_IN_ROOT_KEYS = ("venv", "lib_dir", "home_cfg", "python_dir", "cache_dir", "uv_dir",
                 "uv_cache_dir", "data_dir", "command_shim")
_IN_ROOT_LISTS = ("files", "previous_data_dirs", "data_parents_created")


def _recorded_root(m: dict) -> str:
    """The install folder *m* was written in: its ``root``, else the folder
    holding its recorded ``.venv``. "" when neither is recorded."""
    if isinstance(m.get("root"), str) and m["root"]:
        return m["root"]
    venv = m.get("venv")
    if isinstance(venv, str) and venv:
        venv = venv.rstrip("\\/")
        if os.path.basename(venv) == ".venv":
            return os.path.dirname(venv)
    return ""


def _rebase(m: dict, root: Path) -> tuple[dict, str]:
    """(*m* with every path recorded inside the folder it was written in moved
    under *root*, that folder) for an install folder that was moved, renamed
    or copied after setup. The folder is "" when it is *root* or unknown, and
    *m* is then returned unchanged. The PATH entry and the paths outside the
    folder stay as recorded."""
    old = _recorded_root(m)
    if not old or _same(old, root):
        return m, ""

    def move(p):
        if isinstance(p, str) and p and _inside(p, old):
            rel = os.path.relpath(os.path.abspath(p), os.path.abspath(old))
            return str(root if rel == "." else root / rel)
        return p

    out = dict(m)
    for key in _IN_ROOT_KEYS:
        out[key] = move(out.get(key, ""))
    for key in _IN_ROOT_LISTS:
        out[key] = [move(p) for p in out.get(key) or []]
    return out, old


def _write(root: Path, data: dict) -> Path:
    p = manifest_path(root)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


def uv_cache_of(root, uv="", env: Optional[dict] = None) -> str:
    """The cache folder uv uses for the install at *root* in the environment *env*
    (this process's when None), as ``uv cache dir`` of *uv* names it. Without *uv*: of
    ``<root>/.uv``, else of the recorded ``uv_exe``, else of the uv on PATH (never one
    in the current folder). "" when there is no uv, when it names none, or when
    ``UV_NO_CACHE`` is on, each of which is said on stderr."""
    no_cache = (os.environ if env is None else env).get("UV_NO_CACHE", "")
    if no_cache.strip().lower() not in ("", "0", "false", "no", "off", "n", "f"):
        print("[install] could not record uv's cache folder: UV_NO_CACHE is set",
              file=sys.stderr)
        return ""
    if not uv:
        from localm import sysprog
        name = "uv.exe" if os.name == "nt" else "uv"
        own = [Path(root) / ".uv" / name, Path(root) / ".uv" / "bin" / name]
        named = str((load(root) or {}).get("uv_exe") or "")
        if os.path.isabs(named):
            own.append(Path(named))
        uv = next((str(p) for p in own if p.is_file()), None) or sysprog.find_on_path("uv")
    said = "no uv was found"
    if uv:
        flags = ({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {})
        try:
            done = subprocess.run([str(uv), "--color", "never", "cache", "dir"],
                                  cwd=str(root), env=env,
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=60, **flags)
        except (OSError, subprocess.SubprocessError) as e:
            said = str(e)
        else:
            found = done.stdout.strip()
            if done.returncode == 0 and os.path.isabs(found):
                return found
            said = done.stderr.strip() or f"uv exited {done.returncode}"
    print(f"[install] could not record uv's cache folder: {said}", file=sys.stderr)
    return ""


def record(root, *, venv="", lib_dir="", home_cfg="", data_dir="",
           data_created=False, shortcut="", stamp="",
           runtime_contained=False, python_dir="", cache_dir="", uv_dir="",
           path_dir="", command_shim="", path_modified=False,
           files: Iterable[str] = (), uv_shared_installed=False, uv_exe="",
           data_preexisting: Optional[list[str]] = None,
           data_parents_created: Iterable[str] = (), uv_cache_dir="") -> Path:
    """Merge what a setup step created into the manifest under *root*.

    Empty values leave the recorded ones alone, flags only ever turn on, and
    ``files`` accumulate, so a later step (or a later setup run) never erases
    what an earlier one created. Recorded paths inside the folder the record was
    written in are moved under *root*. Passing *lib_dir* re-snapshots its contents.
    Passing *data_dir* sets the data-folder fields; for the folder already
    recorded, the parent folders setup created are kept, and a different
    folder moves the recorded one to ``previous_data_dirs``. *command_shim* is
    stored as given, not resolved, so a symlink stays the symlink.

    Raises ValueError when the existing manifest is newer than this code."""
    root = Path(root).resolve()
    old = load(root) or {}
    if (old.get("schema") or 0) > SCHEMA_VERSION:
        raise ValueError(f"install record schema {old.get('schema')!r} is newer "
                         "than this setup understands")
    data = _rebase(_upgrade(old, root), root)[0] if old else {}
    data.pop("binaries", None)
    data["schema"] = SCHEMA_VERSION
    data["root"] = str(root)
    if stamp:
        data["stamp"] = stamp

    for key, value in (("venv", venv), ("home_cfg", home_cfg),
                       ("shortcut", shortcut), ("python_dir", python_dir),
                       ("cache_dir", cache_dir), ("uv_dir", uv_dir),
                       ("path_dir", path_dir), ("uv_cache_dir", uv_cache_dir)):
        if value:
            data[key] = _abs(value)
    if command_shim:
        data["command_shim"] = _plain_abs(command_shim)
    if uv_exe:
        data["uv_exe"] = _plain_abs(uv_exe)
    for key, value in (("runtime_contained", runtime_contained),
                       ("path_modified", path_modified),
                       ("uv_shared_installed", uv_shared_installed)):
        data[key] = bool(data.get(key)) or bool(value)
    if lib_dir:
        data["lib_dir"] = _abs(lib_dir)
        data["lib_entries"] = _lib_entries(Path(lib_dir))
    if data_dir:
        new_dir = _plain_abs(data_dir)
        old_dir = data.get("data_dir") or ""
        parents = [_plain_abs(p) for p in data_parents_created]
        previous = [p for p in data.get("previous_data_dirs") or [] if p]
        if old_dir and _same(old_dir, new_dir):
            parents = list(dict.fromkeys((data.get("data_parents_created") or []) + parents))
        elif old_dir:
            if not any(_same(old_dir, p) for p in previous):
                previous.append(old_dir)
        data["previous_data_dirs"] = [p for p in previous if not _same(p, new_dir)]
        data["data_dir"] = new_dir
        data["data_created"] = bool(data_created)
        data["data_preexisting"] = (None if data_preexisting is None
                                    else sorted(set(data_preexisting)))
        data["data_parents_created"] = parents
    have = list(data.get("files") or [])
    for f in files:
        if f and _abs(f) not in have:
            have.append(_abs(f))
    data["files"] = have
    for key in _ALL_KEYS:
        data.setdefault(key, [] if key in ("lib_entries", "files", "data_parents_created",
                                           "previous_data_dirs") else
                        (False if key in ("data_created", "runtime_contained",
                                          "uv_shared_installed", "path_modified")
                         else (None if key == "data_preexisting" else "")))
    return _write(root, data)


def record_model_packages(root, entries: Iterable[dict]) -> Optional[Path]:
    """Add *entries* (``{"project", "version", "for_modules"}``) to the
    ``model_packages`` list of the manifest under *root*, replacing an entry for
    the same project. Does nothing and returns None when *root* has no manifest
    (a source checkout).

    Raises ValueError when the existing manifest is newer than this code, and
    OSError when it cannot be written."""
    root = Path(root).resolve()
    old = load(root)
    if old is None:
        return None
    if (old.get("schema") or 0) > SCHEMA_VERSION:
        raise ValueError(f"install record schema {old.get('schema')!r} is newer "
                         "than this localm understands")
    kept = [e for e in old.get("model_packages") or [] if isinstance(e, dict)]
    for entry in entries:
        kept = [e for e in kept if e.get("project") != entry.get("project")]
        kept.append(dict(entry))
    data = dict(old)
    data["model_packages"] = kept
    return _write(root, data)

def refresh_lib(lib_dir) -> Optional[Path]:
    """Re-snapshot *lib_dir* (``<clone>/runtime/localm_llama_runtime/lib``) into
    the install record of the clone that holds it. Returns the manifest path,
    or None when that clone has no record, the record is newer than this code,
    or it names a different runtime folder."""
    lib = Path(lib_dir).resolve()
    if len(lib.parents) < 3:
        return None
    root = lib.parents[2]
    m = load(root)
    if m is None or (m.get("schema") or 0) > SCHEMA_VERSION:
        return None
    if m.get("lib_dir") and not _same(m["lib_dir"], lib):
        return None
    return record(root, lib_dir=str(lib))


def _this_host() -> str:
    try:
        return socket.gethostname()
    except OSError:
        return ""


def read_marker(folder) -> Optional[dict]:
    """The ``.localm-data`` marker of *folder*, or None when there is none or it
    cannot be read.

    ``bound`` is True when the marker names *folder* as its own; a marker
    copied from another folder, or left in a folder that was moved, is not
    bound, and its ``created`` and ``preexisting`` say nothing about
    *folder*. ``created``: setup created the folder. ``preexisting``: the
    names that were in it before LocaLM first used it, or None when that is
    unknown. ``installs``: ``{"path", "host"}`` for each install that uses
    it; ``host`` is "" when the marker did not record one."""
    try:
        data = json.loads((Path(folder) / DATA_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    own = data.get("folder")
    pre = data.get("preexisting")
    installs = []
    for entry in data.get("installs") or []:
        if isinstance(entry, str) and entry:
            installs.append({"path": entry, "host": ""})
        elif isinstance(entry, dict) and isinstance(entry.get("path"), str) and entry["path"]:
            host = entry.get("host")
            installs.append({"path": entry["path"],
                             "host": host if isinstance(host, str) else ""})
    return {"bound": isinstance(own, str) and bool(own) and _same(own, folder),
            "created": bool(data.get("created")),
            "preexisting": (sorted({str(n) for n in pre}) if isinstance(pre, list)
                            else None),
            "installs": installs}


def _write_marker(folder: Path, marker: dict) -> None:
    pre = marker["preexisting"]
    body = {"created_by": "localm setup", "folder": _plain_abs(folder),
            "created": bool(marker["created"]),
            "preexisting": None if pre is None else sorted(set(pre)),
            "installs": [{"path": i["path"], "host": i["host"]} for i in marker["installs"]]}
    tmp = folder / (DATA_MARKER + ".tmp")
    tmp.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, folder / DATA_MARKER)


def _live_install(path: str) -> bool:
    p = Path(path)
    return (p / MANIFEST_NAME).is_file() or (p / ".venv").is_dir()


def _other_host(host: str) -> bool:
    here = _this_host()
    return bool(host) and bool(here) and host.casefold() != here.casefold()


def _uses_folder(install: str, folder) -> bool:
    """Whether the install at *install* is set up to use *folder* as its data
    folder (its ``localm-home.cfg``, else its ``home``)."""
    configured, _exists = configured_data_dir(install)
    return bool(configured) and _same(configured, folder)


def _others_using(folder, root: Path, marker: Optional[dict]) -> list[str]:
    """The other installs *marker* lists that still use *folder*: on this
    computer, those that exist and are set up to use it; on another computer,
    every one listed, since it cannot be checked from here."""
    out: list[str] = []
    for inst in (marker or {}).get("installs", []):
        if _other_host(inst["host"]):
            out.append(f"{inst['path']} on the computer {inst['host']}")
        elif (not _same(inst["path"], root) and _live_install(inst["path"])
              and _uses_folder(inst["path"], folder)):
            out.append(inst["path"])
    return out


def configured_data_dir(root) -> tuple[str, bool]:
    """(folder, exists) for the data folder the clone at *root* is set up to
    use: the path named in ``localm-home.cfg`` (a relative one taken relative
    to *root*), else ``<root>/home`` when it exists. ("", False) when there is
    none or the setting cannot be read."""
    root = Path(root).resolve()
    cfg = root / HOME_CFG_NAME
    if cfg.is_file():
        try:
            line = _home_cfg.read_line(cfg)
        except (OSError, ValueError, LookupError):
            return "", False
        if not line:
            return "", False
        path = str(_home_cfg.data_dir(line, root))
        return _plain_abs(path), os.path.isdir(path)
    home = root / PORTABLE_HOME
    return (str(home), True) if home.is_dir() else ("", False)


def current_data_dir(root) -> str:
    """The data folder the clone at *root* is set up to use, when it exists:
    the folder named in ``localm-home.cfg``, else ``<root>/home``. "" when
    there is none, it does not exist, or the setting cannot be read."""
    folder, exists = configured_data_dir(root)
    return folder if exists else ""


def _already_used(root: Path, folder) -> bool:
    """Whether the install at *root* already uses *folder*: its setting names
    it, or its record lists it as the current or an earlier data folder."""
    configured, _exists = configured_data_dir(root)
    if configured and _same(configured, folder):
        return True
    m = load(root) or {}
    recorded = [m.get("data_dir") or ""] + list(m.get("previous_data_dirs") or [])
    return any(isinstance(p, str) and p and _same(p, folder) for p in recorded)


def check_data_dir(root, data_dir) -> Path:
    """The data folder *data_dir* names for the install at *root*, as a full
    path, after the checks :func:`prepare_data` makes before it creates
    anything. Writes nothing. Raises ValueError for an empty or relative path, a
    path that is a file, or a folder uninstall could never safely delete (a drive
    root, the home folder, this install folder or one that contains it, or a
    folder inside the environment, runtime or tooling folders uninstall
    removes)."""
    root = Path(root).resolve()
    text = str(data_dir or "").strip().strip('"')
    if not text:
        raise ValueError("no data folder given")
    target = Path(os.path.expanduser(text))
    if not target.is_absolute():
        raise ValueError(f"{text} is not a full path (it must start at a "
                         "drive or /, for example D:\\LocaLM-data)")
    target = Path(_plain_abs(target))
    reason = _unsafe_data_dir(str(target), root, allow_link=True)
    if not reason:
        inside = next((n for n in DEFERRABLE + ("runtime",) if _inside(target, root / n)),
                      None)
        if inside:
            reason = f"it is inside {root / inside}, which uninstall removes"
    if reason == HOME_UNKNOWN:
        raise ValueError(f"{HOME_UNKNOWN}, so no data folder can be checked against "
                         "it; set HOME (USERPROFILE on Windows) and try again")
    if reason:
        raise ValueError(f"{target} cannot be the data folder ({reason}); "
                         "choose a folder of its own")
    if (target.exists() or target.is_symlink()) and not target.is_dir():
        raise ValueError(f"{target} is a file, not a folder")
    return target


def env_data_dir() -> Optional[Path]:
    """The data folder the ``LOCALM_HOME`` environment variable names, made
    absolute the way localm.config.home_dir does; None when it is unset or
    blank. While it is set, localm uses it instead of the install's own data
    folder."""
    env = os.environ.get("LOCALM_HOME", "").strip()
    if not env:
        return None
    return Path(env).expanduser().absolute()


def env_data_dir_note() -> str:
    """What setup says before a data folder is chosen while ``LOCALM_HOME`` is
    set; "" when it is not."""
    env_home = env_data_dir()
    if env_home is None:
        return ""
    return (f"LOCALM_HOME is set: LocaLM keeps its data in {env_home}, whatever "
            "folder is chosen or kept here. The chosen or kept folder is used when "
            "LOCALM_HOME is not set.")


def data_dir_lines(own) -> list:
    """The lines setup names the data folder localm will use with, given this
    install's own data folder *own*: LOCALM_HOME's folder while that variable
    points somewhere else."""
    env_home = env_data_dir()
    if env_home is not None and not _same(env_home, own):
        return [f"Data directory: {env_home} (set by LOCALM_HOME)",
                f"This install's own data folder, {own}, is used when "
                "LOCALM_HOME is not set."]
    return [f"Data directory: {own}"]


def prepare_data(root, *, data_dir="", portable=False) -> Path:
    """Create the data folder, point the clone at it, and record ownership.

    *portable* uses ``<root>/home`` and removes ``localm-home.cfg``; otherwise
    *data_dir* must be a full path, and ``localm-home.cfg`` is written with it
    (UTF-8). The folder's ``.localm-data`` marker names the folder and records
    whether setup created it, what was in it before LocaLM first used it, and
    which installs use it (with the computer each one is on). A marker written
    for this folder is kept as it is, so preparing the same folder again (a
    repair, another install) never counts anything that was there before as
    LocaLM's. A folder without one counts everything in it as pre-existing,
    except the folder this install already uses, where what was there before
    is unknown; a marker written for another folder only contributes its list
    of installs. Installs on this computer that no longer use the folder are
    dropped from that list.

    Returns the data folder. Raises ValueError for a relative path, a path that
    is a file, or a folder uninstall could never safely delete
    (:func:`check_data_dir`), OSError when the folder cannot be created or the
    marker written."""
    root = Path(root).resolve()
    cfg = root / HOME_CFG_NAME
    if portable:
        target = root / PORTABLE_HOME
    else:
        target = check_data_dir(root, data_dir)
    existed = target.exists() or target.is_symlink()
    if existed and not target.is_dir():
        raise ValueError(f"{target} is a file, not a folder")

    found = read_marker(target) if existed else None
    parents: list = []
    if found is not None and found["bound"]:
        marker = {"created": found["created"], "preexisting": found["preexisting"],
                  "installs": found["installs"]}
    elif existed:
        if _already_used(root, target):
            pre = None
        else:
            names = sorted(e.name for e in os.scandir(target))
            pre = [n for n in names if n not in (DATA_MARKER, DATA_MARKER + ".tmp")]
        marker = {"created": False, "preexisting": pre,
                  "installs": found["installs"] if found else []}
    else:
        p = target.parent
        while not p.exists() and p != p.parent:
            parents.append(str(p))
            p = p.parent
        parents.reverse()
        marker = {"created": True, "installs": [], "preexisting": []}
    marker["installs"] = [i for i in marker["installs"]
                          if _other_host(i["host"])
                          or (not _same(i["path"], root) and _live_install(i["path"])
                              and _uses_folder(i["path"], target))]
    marker["installs"].append({"path": str(root), "host": _this_host()})
    target.mkdir(parents=True, exist_ok=True)
    models_folder.remember(target, models_folder.own_folder(target))
    _write_marker(target, marker)
    if portable:
        if cfg.exists():
            cfg.unlink()
    else:
        cfg.write_text(str(target) + "\n", encoding="utf-8")
    record(root, data_dir=str(target), data_created=marker["created"],
           data_preexisting=marker["preexisting"], data_parents_created=parents,
           home_cfg="" if portable else str(cfg))
    return target


# --------------------------------------------------------------------------- #
#  Guards                                                                      #
# --------------------------------------------------------------------------- #

HOME_UNKNOWN = "your home folder could not be found"


def _unsafe_data_dir(path: str, repo: Path, *, allow_link: bool = False) -> Optional[str]:
    """A reason string if *path* is too dangerous for ``rm -rf``, else None.
    Refuses empty/relative paths, symlinks (unless *allow_link*), the
    filesystem or drive root, $HOME, the repo, and any ancestor of the repo."""
    if not path:
        return "empty path"
    p = Path(path)
    if not p.is_absolute():
        return "not an absolute path"
    if not allow_link and (p.is_symlink() or _is_junction(p)):
        return "is a symlink"
    try:
        rp = p.resolve()
    except OSError:
        return "cannot resolve path"
    if rp == rp.parent:                       # the filesystem root or a Windows drive root
        return "filesystem/drive root"
    try:
        if rp == Path.home().resolve():
            return "user home directory"
    except Exception:
        return HOME_UNKNOWN
    repo_r = repo.resolve()
    if rp == repo_r:
        return "repository root"
    if repo_r.is_relative_to(rp):             # rp is an ancestor of the repo
        return "an ancestor of the install directory"
    return None


def _is_junction(p: Path) -> bool:
    fn = getattr(os.path, "isjunction", None)
    if fn is not None:
        try:
            return bool(fn(p))
        except OSError:
            return False
    if sys.platform != "win32":
        return False
    try:
        st = os.lstat(p)
    except OSError:
        return False
    return getattr(st, "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)


def _is_link(p: Path) -> bool:
    return p.is_symlink() or _is_junction(p)


def _inside(child, parent) -> bool:
    try:
        c = os.path.normcase(os.path.abspath(str(child)))
        par = os.path.normcase(os.path.abspath(str(parent)))
    except (TypeError, ValueError):
        return False
    return c == par or c.startswith(par.rstrip("\\/") + os.sep)


def _is_our_venv(venv: Path) -> bool:
    return ((venv / ".localm-venv").is_file()
            or (venv / "Scripts" / "localm.exe").is_file()
            or (venv / "bin" / "localm").exists())


# --------------------------------------------------------------------------- #
#  Removing things                                                             #
# --------------------------------------------------------------------------- #

def _long_path(path) -> str:
    """*path* absolute and, on Windows, in the form that reaches a file deeper than
    260 characters."""
    text = os.path.abspath(path)
    if os.name != "nt" or text.startswith("\\\\?\\"):
        return text
    return "\\\\?\\UNC\\" + text[2:] if text.startswith("\\\\") else "\\\\?\\" + text


def _rmtree(path: Path) -> None:
    """``shutil.rmtree`` that also removes read-only files (a git checkout's
    object files on Windows). Links inside are removed, never followed."""
    def _retry(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass
        func(p)
    target = _long_path(path)
    if sys.version_info >= (3, 12):
        shutil.rmtree(target, onexc=_retry)
    else:  # pragma: no cover - older interpreters
        shutil.rmtree(target, onerror=lambda f, p, e: _retry(f, p, e[1]))


@contextlib.contextmanager
def scratch_folder(prefix: str, parent=None):
    """A new temporary folder (in *parent*, else where the system keeps them), deleted
    afterwards; gives its path. One that cannot be deleted stays and is named in the debug log."""
    folder = tempfile.TemporaryDirectory(prefix=prefix, dir=parent, ignore_cleanup_errors=True)
    try:
        with folder:
            yield folder.name
    finally:
        if os.path.exists(folder.name):
            from localm.debuglog import logger
            logger.debug("the temporary folder %s could not be deleted", folder.name)


def _remove_entry(p: Path) -> None:
    """Remove a file, a link (never its target) or a folder."""
    if _is_link(p):
        if p.is_dir() and _is_junction(p):
            os.rmdir(p)
        else:
            p.unlink()
    elif p.is_dir():
        _rmtree(p)
    else:
        try:
            p.unlink()
        except PermissionError:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
            p.unlink()


def _tree_size(path: Path, max_entries: int = 500_000) -> tuple[int, int, bool]:
    """(bytes, files, complete) for *path*, without following links."""
    total = files = seen = 0
    stack = [str(path)]
    while stack:
        d = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                seen += 1
                if seen > max_entries:
                    return total, files, False
                try:
                    if e.is_dir(follow_symlinks=False):
                        if not _is_junction(Path(e.path)):
                            stack.append(e.path)
                    elif e.is_file(follow_symlinks=False):
                        total += e.stat(follow_symlinks=False).st_size
                        files += 1
                except OSError:
                    continue
    return total, files, True


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"  # pragma: no cover


# --------------------------------------------------------------------------- #
#  Running processes                                                           #
# --------------------------------------------------------------------------- #

def _win_processes() -> Optional[list]:
    """[(pid, ppid, exe or None, start)] from a toolhelp snapshot."""
    import ctypes
    from ctypes import wintypes

    class PE(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", wintypes.LONG),
                    ("dwFlags", wintypes.DWORD),
                    ("szExeFile", wintypes.WCHAR * 260)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.Process32FirstW.restype = wintypes.BOOL
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PE)]
    k32.Process32NextW.restype = wintypes.BOOL
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PE)]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    k32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD)]
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    k32.CloseHandle.argtypes = [wintypes.HANDLE]

    invalid = ctypes.c_void_p(-1).value
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    if not snap or snap == invalid:
        return None
    rows = []
    try:
        pe = PE()
        pe.dwSize = ctypes.sizeof(PE)
        ok = k32.Process32FirstW(snap, ctypes.byref(pe))
        while ok:
            rows.append((int(pe.th32ProcessID), int(pe.th32ParentProcessID)))
            ok = k32.Process32NextW(snap, ctypes.byref(pe))
    finally:
        k32.CloseHandle(snap)

    out = []
    for pid, ppid in rows:
        exe = None
        start = None
        h = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if h:
            try:
                buf = ctypes.create_unicode_buffer(32768)
                size = wintypes.DWORD(len(buf))
                if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                    exe = buf.value
                times = [wintypes.FILETIME() for _ in range(4)]
                if k32.GetProcessTimes(h, *[ctypes.byref(t) for t in times]):
                    start = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
            finally:
                k32.CloseHandle(h)
        out.append((pid, ppid, exe, start))
    return out


def _proc_processes() -> Optional[list]:
    """[(pid, ppid, exe or None, start, argv0 or None)] from /proc (Linux).
    argv0 is the path the program was started by; for a venv's symlinked
    ``bin/python`` it is the venv path while exe is the base interpreter."""
    out = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return None
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            with open(f"/proc/{pid}/stat", "rb") as fh:
                raw = fh.read().decode("utf-8", "replace")
            fields = raw[raw.rindex(")") + 2:].split()
            ppid, start = int(fields[1]), int(fields[19])
        except (OSError, ValueError, IndexError):
            continue
        if fields[0] in ("Z", "X"):                 # exited, not yet reaped
            continue
        try:
            exe = os.readlink(f"/proc/{pid}/exe")
        except OSError:
            exe = None
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                argv0 = fh.read().split(b"\0", 1)[0].decode("utf-8", "replace") or None
        except OSError:
            argv0 = None
        out.append((pid, ppid, exe, start, argv0))
    return out


def _etime_seconds(text: str) -> Optional[int]:
    """The ``etime`` column of ps (``[[dd-]hh:]mm:ss``) as seconds, or None."""
    days, _, clock = text.strip().rpartition("-")
    parts = clock.split(":")
    if not 2 <= len(parts) <= 3 or not all(p.isdigit() for p in parts) or (
            days and not days.isdigit()):
        return None
    seconds = 0
    for p in parts:
        seconds = seconds * 60 + int(p)
    return seconds + int(days or 0) * 86400


def _ps_processes(lines: Optional[list] = None, now: Optional[float] = None) -> Optional[list]:
    """[(pid, ppid, exe or None, start or None)] from ps (macOS and other
    POSIX), start the epoch second the process started, from its elapsed time
    (None when ps does not give one); None when ps is not installed or does not
    answer. *lines* and *now* stand in for the output of ps and the clock."""
    if lines is None:
        from localm import sysprog
        ps = sysprog.find("ps")
        if not ps:
            return None
        try:
            res = subprocess.run([ps, "-axo", "pid=,ppid=,etime=,comm="],
                                 capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            return None
        if res.returncode != 0:
            return None
        lines = res.stdout.splitlines()
    now = int(time.time() if now is None else now)
    out = []
    for line in lines:
        parts = line.strip().split(None, 3)
        if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        elapsed = _etime_seconds(parts[2]) if len(parts) > 2 else None
        exe = parts[3] if len(parts) > 3 and os.path.isabs(parts[3]) else None
        out.append((int(parts[0]), int(parts[1]), exe,
                    None if elapsed is None else now - elapsed))
    return out


def list_processes() -> Optional[list]:
    """[(pid, ppid, exe or None, start or None[, argv0])] for every visible
    process, or None when this platform cannot be enumerated."""
    try:
        if sys.platform == "win32":
            return _win_processes()
        if os.path.isdir("/proc"):
            return _proc_processes()
        return _ps_processes()
    except Exception:
        return None


def command_line(pid: int) -> Optional[str]:
    """The command line of process *pid* as one string, or None when it cannot
    be read (the process is gone, access is denied, or the platform offers no
    way). Never raises."""
    try:
        if sys.platform == "win32":
            return _win_command_line(pid)
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            raw = fh.read()
        return raw.replace(b"\0", b" ").decode("utf-8", "replace").strip() or None
    except Exception:
        return None


def _win_command_line(pid: int) -> Optional[str]:
    """``NtQueryInformationProcess(ProcessCommandLineInformation)``, which needs
    only PROCESS_QUERY_LIMITED_INFORMATION (Windows 8.1 and later). None on any
    other platform."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class _UnicodeString(ctypes.Structure):
        _fields_ = [("Length", wintypes.USHORT), ("MaximumLength", wintypes.USHORT),
                    ("Buffer", ctypes.c_void_p)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    nt = ctypes.WinDLL("ntdll")
    nt.NtQueryInformationProcess.restype = ctypes.c_long
    nt.NtQueryInformationProcess.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                             wintypes.ULONG, ctypes.POINTER(wintypes.ULONG)]
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        buf = ctypes.create_string_buffer(0x10000 + ctypes.sizeof(_UnicodeString))
        got = wintypes.ULONG(0)
        if nt.NtQueryInformationProcess(h, 60, buf, len(buf), ctypes.byref(got)) != 0:
            return None
        us = _UnicodeString.from_buffer(buf)
        if not us.Buffer or not us.Length:
            return None
        return ctypes.wstring_at(us.Buffer, us.Length // 2)
    finally:
        k32.CloseHandle(h)


def process_parent(by_pid: dict, pid: int, *, proven: bool = True) -> Optional[int]:
    """The running parent of *pid*, or None. *by_pid* maps each pid to its row
    of :func:`list_processes`.

    A parent pid is only a number: once the parent exits, the system can give
    that number to an unrelated process, so the process now holding it is the
    parent only when it started no later than *pid*. With *proven* (for a walk
    DOWN to the processes to stop) both start times must be known and in that
    order; a process whose start time cannot be read (Windows gives none for a
    protected system process such as csrss.exe or winlogon.exe) is never
    anyone's child. With ``proven=False`` (for a walk UP to the processes to
    spare) only a parent that provably started later is refused."""
    row = by_pid.get(pid)
    if row is None:
        return None
    ppid = row[1]
    if not ppid or ppid == pid or ppid not in by_pid:
        return None
    child_start, parent_start = row[3], by_pid[ppid][3]
    if child_start is None or parent_start is None:
        return None if proven else ppid
    return ppid if parent_start <= child_start else None


def descendants(by_pid: dict, top: int) -> list:
    """*top* and every running descendant of it (:func:`process_parent`, proven
    links only), deepest first. *by_pid* maps each pid to its row of
    :func:`list_processes`."""
    children: dict = {}
    for pid in by_pid:
        parent = process_parent(by_pid, pid)
        if parent is not None:
            children.setdefault(parent, []).append(pid)
    order, stack = [], [(top, 0)]
    seen = set()
    while stack:
        pid, depth = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        order.append((depth, pid))
        stack.extend((c, depth + 1) for c in children.get(pid, ()))
    return [pid for _d, pid in sorted(order, key=lambda x: -x[0])]


def _ancestors(procs: list, pid: int) -> set:
    """*pid* and its ancestors in *procs* (:func:`process_parent` with
    ``proven=False``: a parent of unknown start time is kept)."""
    by_pid = {p[0]: p for p in procs}
    out = set()
    cur: Optional[int] = pid
    while cur and cur not in out:
        out.add(cur)
        cur = process_parent(by_pid, cur, proven=False) if cur in by_pid else None
    return out


def running_from(dirs: Iterable, *, procs: Optional[list] = None,
                 self_pid: Optional[int] = None) -> Optional[list]:
    """Processes running a program from inside any of *dirs* (by executable
    path, or on Linux the absolute program path they were started with),
    excluding this process and its ancestors. Programs they started from
    elsewhere, such as a web browser, are not included.

    Returns [(pid, exe)], or None when processes cannot be listed on this
    platform."""
    procs = list_processes() if procs is None else procs
    if procs is None:
        return None
    me = os.getpid() if self_pid is None else self_pid
    skip = _ancestors(procs, me)
    roots = [d for d in (str(x) for x in dirs) if d]

    def programs(p) -> list:
        out = [p[2]] if p[2] else []
        if len(p) > 4 and p[4] and os.path.isabs(p[4]):
            out.append(p[4])
        return out

    return [(p[0], p[2]) for p in procs
            if p[0] not in skip and any(_inside(x, d) for x in programs(p) for d in roots)]


def _same_start(start, now) -> bool:
    """Whether the start time *now* read for a pid is the *start*
    :func:`list_processes` gave for it (ps start times are whole seconds
    derived from the elapsed time, so they may differ by one)."""
    try:
        now, start = int(now), int(start)
    except (TypeError, ValueError):
        return False
    if sys.platform == "win32" or os.path.isdir("/proc"):
        return now == start
    return abs(now - start) <= 1


def _proc_start(pid: int) -> Optional[int]:
    """The start time of *pid* in the form :func:`list_processes` gives it on
    Linux and other POSIX systems, or None when it cannot be read."""
    if os.path.isdir("/proc"):
        try:
            with open(f"/proc/{pid}/stat", "rb") as fh:
                raw = fh.read().decode("utf-8", "replace")
            return int(raw[raw.rindex(")") + 2:].split()[19])
        except (OSError, ValueError, IndexError):
            return None
    from localm import sysprog
    ps = sysprog.find("ps")
    if not ps:
        return None
    try:
        res = subprocess.run([ps, "-o", "etime=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    elapsed = _etime_seconds(res.stdout) if res.returncode == 0 else None
    return None if elapsed is None else int(time.time()) - elapsed


def _signal_same(pid: int, start, sig) -> bool:
    """POSIX: send *sig* to *pid* only while its process is still the one that
    started at *start* (through a pidfd where the system has one, so a reused
    pid is never signalled). True when it was sent."""
    if sys.platform == "win32":
        return False
    import signal
    fd = None
    if hasattr(os, "pidfd_open"):
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            return False
        except OSError:
            fd = None
    try:
        if not _same_start(start, _proc_start(pid)):
            return False
        if fd is not None:
            signal.pidfd_send_signal(fd, sig)
        else:
            os.kill(pid, sig)
        return True
    except OSError:
        return False
    finally:
        if fd is not None:
            os.close(fd)


def _stop_pidfd(fd: int, pid: int, start, timeout: float) -> bool:
    """:func:`_stop` through *fd*, a pidfd opened on *pid* (Linux): the start
    time is read after the pidfd is opened, so a pidfd whose process still has
    *start* is that process and every signal reaches it, never a reused pid."""
    import select
    import signal
    now = _proc_start(pid)
    if now is None or not _same_start(start, now):
        return True if now is not None else not _alive(pid)

    def exited(wait: float) -> bool:
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        return bool(poller.poll(max(0, int(wait * 1000))))

    for sig, wait in ((signal.SIGTERM, timeout), (signal.SIGKILL, 2.0)):
        try:
            signal.pidfd_send_signal(fd, sig)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        if exited(wait):
            return True
    return False


def _stop(pid: int, timeout: float = 8.0, *, start=None) -> bool:
    """Terminate *pid* and wait for it to exit. True when it is gone.

    With *start* (the start time :func:`list_processes` gave for *pid*), the
    process is ended only while its start time still reads the same: a pid
    whose process started at another time was reused by another program, which
    is left alone, and the process that had it counts as gone. A start time
    that cannot be read ends nothing (False)."""
    if not isinstance(start, int) or isinstance(start, bool):
        start = None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.WaitForSingleObject.restype = wintypes.DWORD
        k32.GetProcessTimes.restype = wintypes.BOOL
        k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        # TERMINATE | SYNCHRONIZE | QUERY_LIMITED_INFORMATION
        h = k32.OpenProcess(0x0001 | 0x00100000 | 0x1000, False, pid)
        if not h:
            return not _alive(pid)
        try:
            if start is not None:
                times = [wintypes.FILETIME() for _ in range(4)]
                if not k32.GetProcessTimes(h, *[ctypes.byref(t) for t in times]):
                    return False
                now = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
                if not _same_start(start, now):
                    return True
            k32.TerminateProcess(h, 1)
            return k32.WaitForSingleObject(h, int(timeout * 1000)) == 0
        finally:
            k32.CloseHandle(h)
    if start is not None and hasattr(os, "pidfd_open"):
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            return True
        except OSError:
            fd = None
        if fd is not None:
            try:
                return _stop_pidfd(fd, pid, start, timeout)
            finally:
                os.close(fd)
    import signal
    if start is not None:
        now = _proc_start(pid)
        if now is None:
            return not _alive(pid)
        if not _same_start(start, now):
            return True
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    time.sleep(0.3)
    return not _alive(pid)


def stop_tree(tree: Iterable, deadline: float, starts: Optional[dict] = None, *,
              each: float = 5.0) -> list:
    """Terminate every pid of *tree* in its order and wait for each to exit, at most *each*
    seconds and not past *deadline* (``time.monotonic``; a pid whose turn comes later still
    gets a tenth of a second; outside Windows one that has to be killed gets up to two seconds
    more). A pid with a start time in *starts* is ended only while it is
    still that process (:func:`_stop`). Returns the pids still running. Never raises for one."""
    starts = starts or {}
    left = []
    for pid in tree:
        budget = max(0.1, min(each, deadline - time.monotonic()))
        try:
            gone = _stop(pid, timeout=budget, start=starts.get(pid))
        except Exception as e:
            from localm.debuglog import logger
            logger.warning("could not stop process %s: %s", pid, e)
            gone = False
        if not gone:
            left.append(pid)
    return left


def end_child(pid: int, timeout: float) -> list:
    """End *pid*, a child of this process that it has not waited on yet, and every process
    below it, deepest first, and wait until all of them have ended, with the one limit of
    *timeout* seconds that :func:`stop_tree` keeps. Returns the pids still running then, which the debug
    log names too. When the processes of this system cannot be listed, only *pid* is ended and
    the debug log says so. A child that is not listed any more has ended: nothing is ended."""
    from localm.debuglog import logger
    rows = list_processes()
    by_pid = {row[0]: row for row in rows or ()}
    if rows and pid not in by_pid:
        return []
    if not rows:
        logger.debug("the running processes cannot be listed: only process %s is ended, not "
                     "what it started", pid)
    left = stop_tree(descendants(by_pid, pid), time.monotonic() + timeout,
                     {p: row[3] for p, row in by_pid.items()})
    if left:
        logger.debug("still running after process %s and what it started were ended: %s", pid,
                     ", ".join(map(str, left)))
    return left


def _alive(pid: int) -> bool:
    """Whether *pid* is still running. An exited process its parent has not
    reaped yet (a zombie) counts as gone."""
    if sys.platform == "win32":
        procs = list_processes()
        return bool(procs) and any(p[0] == pid for p in procs)
    if os.path.isdir("/proc"):
        try:
            with open(f"/proc/{pid}/stat", "rb") as fh:
                raw = fh.read().decode("utf-8", "replace")
            return raw[raw.rindex(")") + 2:].split()[0] not in ("Z", "X")
        except (OSError, ValueError, IndexError):
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    from localm import sysprog
    ps = sysprog.find("ps")
    if not ps:
        return True
    try:
        res = subprocess.run([ps, "-o", "stat=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=10)
        return not res.stdout.strip().startswith("Z")
    except (OSError, subprocess.SubprocessError):
        return True


# --------------------------------------------------------------------------- #
#  Planning                                                                    #
# --------------------------------------------------------------------------- #

class _Item:
    __slots__ = ("path", "kind", "status", "reason", "root")

    def __init__(self, path, kind, status, reason="", root=None):
        self.path, self.kind, self.status, self.reason = str(path), kind, status, reason
        self.root = root


def _data_dirs(root: Path, m: Optional[dict]) -> list:
    """[(folder, mode, preexisting, parents, recorded, others)] - every data
    folder this install used. mode is 'owned' (all LocaLM's: the clone's own
    ``home``, or a folder whose marker is its own and says setup created it),
    'entries' (LocaLM's entries that are not in *preexisting*) or 'legacy'
    (nothing records what was there before). *parents* are the folders to
    remove afterwards when they are empty. *others* lists the other installs
    that still use the folder."""
    out: list = []
    seen: list = []

    def add(path, recorded, parents=()):
        if not path or any(_same(path, s) for s in seen):
            return
        seen.append(path)
        marker = read_marker(path)
        others = _others_using(path, root, marker)
        if _same(path, root / PORTABLE_HOME):
            out.append((path, "owned", None, [], recorded, others))
        elif marker is not None and marker["bound"]:
            if marker["preexisting"] is None:
                out.append((path, "legacy", None, [], recorded, others))
            else:
                owned = marker["created"]
                out.append((path, "owned" if owned else "entries", marker["preexisting"],
                            list(parents) if owned else [], recorded, others))
        elif m and _same(path, m.get("data_dir", "")) \
                and isinstance(m.get("data_preexisting"), list):
            empty = [path] + list(parents) if m.get("data_created") else []
            out.append((path, "entries", m["data_preexisting"], empty, recorded, others))
        else:
            out.append((path, "legacy", None, [], recorded, others))

    if m and m.get("data_dir"):
        add(m["data_dir"], True, m.get("data_parents_created") or [])
    for p in (m or {}).get("previous_data_dirs") or []:
        add(p, True)
    portable = root / PORTABLE_HOME
    if portable.is_dir():
        add(str(portable), False)
    line = _cfg_data_dir(root)
    if line:
        add(_plain_abs(line), False)
    return out


def _cfg_data_dir(root: Path) -> str:
    """The data folder ``localm-home.cfg`` names (a relative line taken
    relative to *root*), or "" when there is none or it cannot be read (_plan
    reports the unreadable case)."""
    cfg = root / HOME_CFG_NAME
    if not cfg.is_file():
        return ""
    try:
        line = _home_cfg.read_line(cfg)
    except (OSError, ValueError, LookupError):
        return ""
    return str(_home_cfg.data_dir(line, root)) if line else ""


def _kept_venv_folders(root: Path) -> list[Path]:
    """The folders an update keeps beside the venv of the clone at *root*: venv copies
    (hard links to the venv's files where they could be made, so removing one frees
    only what the venv no longer holds) and replaced files. Links are not listed, and
    a ``..venv-`` folder without the marker is not one of ours."""
    try:
        names = os.listdir(root)
    except OSError:
        return []
    out = []
    for name in sorted(names):
        p = root / name
        if _is_link(p) or not p.is_dir():
            continue
        if name == _VENV_REPLACED_DIR or (name.startswith(_VENV_COPY_PREFIX)
                                          and (p / _VENV_COPY_MARKER).is_file()):
            out.append(p)
    return out


def _update_items(root: Path, *, purge_data: bool) -> list:
    """What updates left in the clone at *root* and in its runtime package: removed,
    except files of the user that an update replaced, which go with *purge_data* only.
    Those of the Python environment go with it."""
    items = []
    for folder in (root / ".localm-update", root.joinpath(*_DEFAULT_LIB).parent / ".localm-update"):
        if _is_link(folder) or not folder.is_dir():
            continue
        kept = folder / "kept"
        if purge_data or _is_link(kept) or not kept.is_dir() or not any(kept.iterdir()):
            items.append(_Item(folder, "update", "remove"))
            continue
        items += [_Item(p, "update", "remove") for p in sorted(folder.iterdir()) if p != kept]
        items.append(_Item(kept, "update", "keep", "files of your own that an update replaced"))
    kept = root / ".venv" / ".localm-kept"
    if not _is_link(kept) and kept.is_dir() and any(kept.iterdir()):
        items.append(_Item(kept, "note", "note", "files of your own that an update replaced; "
                           "they are removed with the Python environment"))
    return items


def _plan(root: Path, m: Optional[dict], *, purge_data: bool,
          defer_runtime: bool, old_root: str = "") -> tuple[list[_Item], list]:
    items: list[_Item] = []
    data_info = []
    in_use = [p for p in {sys.executable, getattr(sys, "_base_executable", ""),
                          sys.prefix, sys.base_prefix} if p]

    def runtime(path: Path, kind: str, recorded: bool):
        name = path.name
        fixed = _same(path, root / name) and name in DEFERRABLE
        if not path.exists():
            if recorded:
                items.append(_Item(path, kind, "gone"))
            return
        reason = _unsafe_data_dir(str(path), root) if kind == "runtime" else None
        if reason:
            items.append(_Item(path, kind, "refuse", reason))
            return
        busy = any(_inside(p, path) for p in in_use)
        if (defer_runtime or busy) and fixed:
            items.append(_Item(path, kind, "defer" if recorded else "warn-defer",
                               "" if recorded else "not in the install record"))
        elif busy:
            items.append(_Item(path, kind, "refuse",
                               "in use by this uninstaller - remove it after it exits"))
        else:
            items.append(_Item(path, kind, "remove" if recorded else "warn",
                               "" if recorded else "not in the install record"))

    # The environment.
    venv = root / ".venv"
    recorded_venv = m.get("venv") if m else ""
    if recorded_venv and not _same(recorded_venv, venv):
        items.append(_Item(recorded_venv, "venv", "refuse",
                           "recorded outside this folder"))
    if venv.exists():
        if _is_our_venv(venv) or recorded_venv:
            runtime(venv, "venv", True)
        else:
            items.append(_Item(venv, "venv", "keep",
                               "not a LocaLM environment (no setup marker)"))
    for kept in _kept_venv_folders(root):
        items.append(_Item(kept, "venv-copy", "remove"))
    items += _update_items(root, purge_data=purge_data)

    # Portable Python tooling.
    for key, name in RUNTIME_DIRS.items():
        rec = m.get(key, "") if m else ""
        if rec:
            p = Path(rec)
            if m.get("runtime_contained"):
                if _same(p, root / name) or _inside(p, root):
                    runtime(p, "runtime", True)
                else:
                    items.append(_Item(p, "runtime", "refuse",
                                       "recorded outside this folder"))
            else:
                items.append(_Item(p, "runtime", "keep",
                                   "shared runtime kept (used by other clones)"))
        elif (root / name).is_dir():
            runtime(root / name, "runtime", False)

    # Native runtime files.
    lib_dir = Path(m["lib_dir"]) if m and m.get("lib_dir") else root.joinpath(*_DEFAULT_LIB)
    recorded_names = list((m or {}).get("lib_entries") or (m or {}).get("binaries") or [])
    lib_ok = _inside(lib_dir, root) and not _same(lib_dir, root)
    for name in recorded_names:
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            items.append(_Item(name, "lib", "refuse", "suspicious name in the install record"))
            continue
        if not (m and m.get("lib_dir")):
            items.append(_Item(name, "lib", "refuse", "no runtime folder recorded"))
            continue
        if not lib_ok:
            items.append(_Item(lib_dir / name, "lib", "refuse",
                               "runtime folder recorded outside this folder"))
            continue
        items.append(_Item(lib_dir / name, "lib", "remove"))
    if lib_ok and lib_dir.is_dir():
        for name in _lib_entries(lib_dir):
            if name not in recorded_names:
                items.append(_Item(lib_dir / name, "lib", "warn",
                                   "in LocaLM's runtime folder but not in the install record"
                                   if m else "no install record - not certain we created this"))

    # Single files: the data-folder pointer, shortcuts, launcher entries.
    cfg = root / HOME_CFG_NAME
    rec_cfg = (m or {}).get("home_cfg", "")
    if rec_cfg and not _same(rec_cfg, cfg):
        items.append(_Item(rec_cfg, "file", "refuse", "not this clone's localm-home.cfg"))
    elif rec_cfg:
        items.append(_Item(cfg, "file", "remove"))
    elif cfg.exists():
        items.append(_Item(cfg, "file", "warn", "not in the install record"))
    seen = root / _home_cfg.SEEN_NAME
    if seen.is_file():
        items.append(_Item(seen, "file", "remove"))
    moved_away = bool(old_root) and not os.path.exists(old_root)

    def shortcut(f: str) -> _Item:
        p = Path(f)
        if not (p.exists() or _is_link(p)) or _inside(p, root):
            return _Item(f, "file", "remove")
        opens = _mentions_folder(p, root)
        if opens is False and moved_away:
            opens = _mentions_folder(p, old_root)
        if opens is None:
            return _Item(f, "file", "keep", "cannot read it to check that it opens this "
                                            "LocaLM folder - kept")
        if not opens:
            return _Item(f, "file", "keep", "opens another LocaLM folder - kept")
        return _Item(f, "file", "remove")

    recorded_shortcut = (m or {}).get("shortcut", "")
    if recorded_shortcut:
        if Path(recorded_shortcut).name.lower() in _SHORTCUT_NAMES:
            items.append(shortcut(recorded_shortcut))
        else:
            items.append(_Item(recorded_shortcut, "file", "refuse", "not a LocaLM shortcut"))
    for f in (m or {}).get("files") or []:
        if _inside(f, root) and not _same(f, root):
            items.append(_Item(f, "file", "remove"))
        elif Path(f).name.lower() in _SHORTCUT_NAMES:
            items.append(shortcut(f))
        else:
            items.append(_Item(f, "file", "refuse",
                               "outside this folder and not a LocaLM shortcut"))
    desktop = root / _LAUNCHER_DESKTOP
    if desktop.is_file() and not any(_same(i.path, desktop) for i in items):
        items.append(_Item(desktop, "file", "warn", "not in the install record"))

    # The user's saved data.
    cfg = root / HOME_CFG_NAME
    if cfg.is_file():
        try:
            _home_cfg.read_line(cfg)
        except (OSError, ValueError, LookupError) as e:
            items.append(_Item(cfg, "note", "note",
                               f"cannot read it ({e}); the data folder it names "
                               "was not checked"))
    if purge_data:
        items.append(_Item("Your web browser", "note", "note",
                           "it may keep copies of recent chats until you clear its "
                           "site data for the address LocaLM ran on"))
    from localm import comfy_link
    for d, mode, pre, parents, recorded, others in _data_dirs(root, m):
        dp = Path(d)
        if not dp.exists():
            if recorded:
                items.append(_Item(d, "data", "gone"))
            continue
        for comfy in comfy_link.read_state(dp)["links"]:
            if not comfy_link.link_folder(comfy).is_dir():
                continue
            items.append(_Item(comfy, "comfy-link", "keep" if others else "remove",
                               "the LocaLM install in " + ", ".join(others)
                               + " uses the link in this ComfyUI too" if others else "", d))
        size, count, complete = _tree_size(dp)
        info = {"path": d, "mode": mode, "bytes": size, "files": count,
                "complete": complete, "delete": purge_data, "entries": [],
                "kept_entries": []}
        data_info.append(info)
        if not purge_data:
            items.append(_Item(d, "data", "keep", "your saved data"))
            continue
        reason = _unsafe_data_dir(d, root)
        if not reason and others:
            reason = ("also used by the LocaLM install in " + ", ".join(others)
                      + " - uninstall that one too, or delete it by hand")
        if reason:
            items.append(_Item(d, "data", "refuse", reason))
            info["delete"] = False
            continue
        own_models = models_folder.own_folder(dp)
        # A folder made for localm with nothing kept about its models folder is localm's.
        shared = models_folder.is_shared(own_models) and (
            mode != "owned" or models_folder.is_kept(dp))
        if shared and own_models.is_dir():
            items.append(_Item(own_models, "data-entry", "remove"))
        if mode == "owned" and not shared:
            items.append(_Item(d, "data", "remove"))
            for par in sorted(parents, key=len, reverse=True):
                items.append(_Item(par, "empty-dir", "remove"))
            continue
        foreign = set(pre or []) | ({models_folder.MODELS} if shared else set())
        try:
            names = sorted(e.name for e in os.scandir(dp))
        except OSError as e:
            items.append(_Item(d, "data", "refuse", f"cannot read it: {e}"))
            info["delete"] = False
            continue
        unsure, before, not_ours = [], 0, 0
        for name in names:
            if name in foreign:
                info["kept_entries"].append(name)
                before += 1
            elif not is_data_entry(name):
                info["kept_entries"].append(name)
                not_ours += 1
            elif mode == "legacy" and name in _LEGACY_KEPT:
                info["kept_entries"].append(name)
                unsure.append(name)
            else:
                items.append(_Item(dp / name, "data-entry", "remove"))
                info["entries"].append(name)
        if unsure:
            items.append(_Item(d, "data", "keep",
                               "LocaLM cannot tell whether these were already yours, so "
                               "they are kept; delete them by hand if they are LocaLM's: "
                               + ", ".join(unsure)))
        if before:
            items.append(_Item(d, "data", "keep", f"{before} item(s) kept: was already in "
                               "this folder before LocaLM first used it"))
        if not_ours:
            items.append(_Item(d, "data", "keep",
                               f"{not_ours} item(s) kept: not one of LocaLM's own files"))
        for par in sorted(parents, key=len, reverse=True):
            items.append(_Item(par, "empty-dir", "remove"))

    # A data folder named by LOCALM_HOME, which LocaLM uses while it is set.
    env_home = os.path.expanduser(os.environ.get("LOCALM_HOME", "").strip().strip('"'))
    if env_home and os.path.isabs(env_home) and os.path.isdir(env_home) \
            and not any(_same(env_home, d["path"]) for d in data_info) \
            and not any(i.kind == "data" and _same(env_home, i.path) for i in items):
        eh = _plain_abs(env_home)
        size, count, complete = _tree_size(Path(eh))
        data_info.append({"path": eh, "mode": "legacy", "bytes": size, "files": count,
                          "complete": complete, "delete": False, "entries": [],
                          "kept_entries": []})
        if purge_data:
            items.append(_Item(eh, "data", "refuse",
                               "LocaLM uses this folder while LOCALM_HOME is set; it is not "
                               "part of this install's record, so it is not deleted - "
                               "delete it by hand if it holds nothing else"))
        else:
            items.append(_Item(eh, "data", "keep",
                               "LocaLM uses this folder while LOCALM_HOME is set"))

    # A stale lock left by an interrupted runtime download.
    lock = lib_dir.with_name(lib_dir.name + ".setup.lock")
    if lib_ok and lock.is_dir():
        items.append(_Item(lock, "lib", "warn", "left by an interrupted runtime download"))
    lock_file = lib_dir.with_name(lib_dir.name + ".setup.flock")
    if lib_ok and lock_file.is_file():
        items.append(_Item(lock_file, "lib", "remove"))

    # Scratch files setup.bat keeps in the clone while it runs, and the files that
    # name the running processes.
    from localm import procs
    for scratch in (root / SETUP_TMP_NAME, root / procs.FOLDER, root / SETUP_FAILURE_NAME):
        if scratch.exists() or _is_link(scratch):
            items.append(_Item(scratch, "data-entry", "remove"))

    # uv's own entries that point into this folder: PATH, shell files, receipt.
    uv_item = next((i for i in items if _same(i.path, root / ".uv")), None)
    if uv_item is None:
        follow = "remove" if not (root / ".uv").exists() else None
    else:
        follow = {"remove": "remove", "defer": "remove", "gone": "remove",
                  "warn": "warn", "warn-defer": "warn"}.get(uv_item.status)
    handled = (m.get("path_dir", "") if m and m.get("path_modified") else "")
    for it in _pointers_into(root):
        if it.kind == "command":
            if not (m and m.get("command_shim") and _same(m["command_shim"], it.path)):
                items.append(it)
            continue
        if it.kind == "path-entry" and handled and _same(it.path, handled):
            continue
        if it.kind != "path-entry" and follow is None:
            continue
        if it.kind != "path-entry":
            it.status = follow
        items.append(it)
    if moved_away:
        for it in _pointers_into(Path(old_root)):
            if it.kind == "command" and m and m.get("command_shim") \
                    and _same(m["command_shim"], it.path):
                continue
            if it.kind == "path-entry" and handled and _same(it.path, handled):
                continue
            if any(i.kind == it.kind and _same(i.path, it.path) for i in items):
                continue
            it.status, it.root = "remove", old_root
            it.reason = (f"points into {old_root}, where this install was before it "
                         "was moved")
            items.append(it)

    # Things kept on purpose, reported so nothing setup did is silent.
    if m and m.get("uv_shared_installed"):
        where = shutil.which("uv") or "your user profile"
        items.append(_Item(where, "report", "keep",
                           "uv was installed by LocaLM setup; other programs may use it"))
        items.extend(_shared_uv_pointers())
    if m and m.get("uv_exe") and not m.get("uv_shared_installed"):
        items.append(_Item(m["uv_exe"], "report", "keep",
                           "your own uv, which LocaLM setup used but did not install"))
    if m and m.get("venv") and not m.get("runtime_contained"):
        items.append(_Item("uv's Python and download cache in your user profile",
                           "report", "keep",
                           "shared setup - other programs and LocaLM folders may use them"))
    if purge_data:
        for p in _webview_profiles(root):
            items.append(_Item(p, "report", "keep",
                               "the app window's saved sign-in and copies of recent chats; "
                               "other pywebview apps share this folder, so delete it by "
                               "hand if nothing else uses it"))
        for d in data_info:
            for proj in _coder_project_dirs(Path(d["path"])):
                items.append(_Item(proj, "report", "keep",
                                   "LocaLM coder notes inside one of your projects"))
    return items, data_info


def _pointers_into(root: Path) -> list[_Item]:
    """Entries outside this folder that exist only to point into it: user
    PATH entries (Windows), the lines Astral's uv installer adds to shell
    startup files for a uv in ``<root>/.uv``, and its install receipt."""
    out: list[_Item] = []
    if sys.platform == "win32":
        for e, x in _user_path_entries():
            if _inside(x, root):
                out.append(_Item(e, "path-entry", "remove", "points into this folder"))
    else:
        for rc in _rc_files():
            if _uv_lines_in(rc, root):
                out.append(_Item(rc, "rc-line", "remove",
                                 "a line that loads the uv in this folder"))
        shim = Path.home() / ".local" / "bin" / "localm"
        if shim.is_symlink() and _shim_points_into(shim, root):
            out.append(_Item(shim, "command", "remove",
                             "the localm command, which points into this folder"))
    for receipt in _uv_receipts():
        try:
            data = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        prefix = data.get("install_prefix") if isinstance(data, dict) else ""
        if isinstance(prefix, str) and prefix and _inside(prefix, root):
            out.append(_Item(receipt, "file", "remove",
                             "uv's install receipt for the uv in this folder"))
    return out


def _mentions_folder(path: Path, folder) -> Optional[bool]:
    """Whether the shortcut or menu entry at *path* names *folder* as a whole
    path (not as the start of a longer folder name), in any of the encodings
    a Windows shortcut or a text file stores it in. None when it cannot be
    read."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    want = os.path.normcase(os.path.abspath(str(folder))).rstrip("\\/")
    texts = [raw.decode("utf-8", "ignore"), raw.decode("utf-16-le", "ignore"),
             raw[1:].decode("utf-16-le", "ignore"), raw.decode("latin-1")]
    if sys.platform == "win32":
        texts.append(raw.decode("mbcs", "ignore"))
    for text in texts:
        hay = os.path.normcase(text)
        at = hay.find(want)
        while at >= 0:
            end = at + len(want)
            if end == len(hay) or hay[end] in "\\/\"' \t\r\n\x00;":
                return True
            at = hay.find(want, at + 1)
    return False


def _is_full_path(p: str) -> bool:
    """Whether *p* names a location on its own: on Windows a drive or UNC path
    (not ``\\x``, ``x`` or one with an undefined ``%VAR%`` left in it),
    elsewhere a path starting with ``/``."""
    if not p or "%" in p:
        return False
    if os.sep == "\\":
        drive, rest = os.path.splitdrive(p)
        return bool(drive) and rest.startswith(("\\", "/"))
    return os.path.isabs(p)


_LEGACY_RELATIVE_TARGET = os.path.join(".venv", "bin", "localm")


def _shim_points_into(shim: Path, root: Path) -> bool:
    """Whether the command *shim* belongs to the install at *root*: a symlink
    whose target is inside it, or a file inside it. True when it is gone. A
    symlink to the relative ``.venv/bin/localm`` (written by older setups)
    counts as ours."""
    if shim.is_symlink():
        try:
            target = os.readlink(shim)
        except OSError:
            return False
        if not os.path.isabs(target):
            if target == _LEGACY_RELATIVE_TARGET:
                return True
            target = os.path.join(str(shim.parent), target)
        return _inside(target, root)
    return not shim.exists() or _inside(shim, root)


_UV_RC_NAMES = (".profile", ".bashrc", ".bash_profile", ".bash_login", ".zshrc",
                ".zshenv", os.path.join(".config", "fish", "conf.d", "uv.env.fish"))


def _rc_files() -> list[Path]:
    home = Path.home()
    return [home / n for n in _UV_RC_NAMES if (home / n).is_file()]


def _uv_line_forms(root: Path) -> set:
    return _env_line_forms(root / ".uv")


def _env_line_forms(uvdir: Path) -> set:
    """The lines Astral's uv installer adds to a shell startup file to load the
    uv in *uvdir*."""
    exprs = {uvdir.as_posix(), str(uvdir)}
    try:
        exprs.add("$HOME/" + uvdir.relative_to(Path.home()).as_posix())
    except ValueError:
        pass
    forms = set()
    for x in exprs:
        for script in ("env", "env.fish"):
            forms.add(f'. "{x}/{script}"')
            forms.add(f'source "{x}/{script}"')
    return forms


def _uv_lines_in(rc: Path, root: Path) -> int:
    return _env_lines_in(rc, _uv_line_forms(root))


def _env_lines_in(rc: Path, forms: set) -> int:
    try:
        text = rc.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return 0
    return sum(1 for line in text.splitlines() if line.strip() in forms)


def _user_path_entries() -> list:
    """``(entry, expanded)`` for each full-path entry of the Windows user PATH,
    or [] when it cannot be read."""
    try:
        from localm import globalcmd
        value, _ = globalcmd._win_read_user_path()
    except Exception:
        value = ""
    out = []
    for entry in value.split(os.pathsep):
        e = entry.strip().strip('"')
        x = os.path.expandvars(e)
        if e and _is_full_path(x):
            out.append((e, x))
    return out


def _shared_uv_pointers() -> list:
    """Report items (kept) for what Astral's uv installer added outside this
    folder for a uv in the user profile: the user PATH entry for
    ``~/.local/bin`` (Windows) or the lines that load it in shell startup
    files (Linux, macOS)."""
    bindir = Path.home() / ".local" / "bin"
    why = "added by uv's installer for the shared uv; other programs may use it"
    out = []
    if sys.platform == "win32":
        for e, x in _user_path_entries():
            if _same(x, bindir):
                out.append(_Item(f"{e} on your user PATH", "report", "keep", why))
        return out
    forms = _env_line_forms(bindir)
    for rc in _rc_files():
        if _env_lines_in(rc, forms):
            out.append(_Item(rc, "report", "keep", "a line that loads uv from "
                             f"{bindir}, {why}"))
    return out


def _strip_uv_lines(rc: Path, root: Path) -> int:
    """Remove the uv-loading lines for ``<root>/.uv`` from *rc*, leaving every
    other byte as it was. A symlinked *rc* is edited through the link (the
    file it points to is rewritten, the link stays), and the file keeps its
    permissions. Deletes uv's own fish snippet when nothing else is left in it
    and it is a plain file. Returns the number of lines removed."""
    raw = rc.read_bytes().decode("utf-8")
    forms = _uv_line_forms(root)
    lines = raw.splitlines(keepends=True)
    kept = [ln for ln in lines if ln.strip() not in forms]
    removed = len(lines) - len(kept)
    if not removed:
        return 0
    text = "".join(kept)
    if rc.name == "uv.env.fish" and not text.strip() and not rc.is_symlink():
        rc.unlink()
        return removed
    real = Path(os.path.realpath(rc))
    tmp = real.with_name(real.name + ".localm-tmp")
    tmp.write_bytes(text.encode("utf-8"))
    try:
        shutil.copymode(real, tmp)
        os.replace(tmp, real)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return removed


def _uv_receipts() -> list[Path]:
    dirs = []
    for base in (os.environ.get("XDG_CONFIG_HOME", ""), os.environ.get("LOCALAPPDATA", ""),
                 str(Path.home() / ".config")):
        if base:
            dirs.append(Path(base) / "uv")
    out = []
    for d in dirs:
        f = d / "uv-receipt.json"
        if f.is_file() and not any(_same(f, o) for o in out):
            out.append(f)
    return out


def _webview_profiles(root: Path) -> list[str]:
    """pywebview's default profile folders (shared by every pywebview app),
    where the app window keeps its cookies and page storage, when this install
    has the app-window package and the folder exists."""
    venv = root / ".venv"
    if not (any(venv.glob("Lib/site-packages/webview"))
            or any(venv.glob("lib/python*/site-packages/webview"))):
        return []
    if sys.platform == "win32":
        cands = [os.path.join(os.environ.get("APPDATA", ""), "pywebview"),
                 os.path.join(os.environ.get("USERPROFILE", ""), "pywebview")]
    elif sys.platform.startswith("linux"):
        cands = [str(Path.home() / ".pywebview")]
    else:
        cands = []
    return [c for c in cands if c and os.path.isdir(c)]


def _coder_project_dirs(data_dir: Path) -> list[str]:
    """``<project>/.localcoder`` for each project in the data folder's coder
    project list that has one."""
    try:
        entries = json.loads((data_dir / "coder-projects.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return []
    out = []
    for e in entries if isinstance(entries, list) else []:
        path = e.get("path") if isinstance(e, dict) else None
        if not isinstance(path, str) or path.startswith(("\\\\", "//")):
            continue
        d = os.path.join(path, ".localcoder")
        if os.path.isdir(d):
            out.append(d)
    return out


# --------------------------------------------------------------------------- #
#  Uninstall                                                                   #
# --------------------------------------------------------------------------- #

def uninstall(root, *, purge_data=False, dry_run=False, force=False,
              stop_running=False, defer_runtime=False, log=print) -> dict:
    """Plan (and unless *dry_run*, execute) the uninstall of the clone at *root*.

    Item statuses: remove (recorded), warn (removed only with *force*), keep,
    refuse (never removed, even with *force*), defer (left for the caller to
    delete after this process exits). With *defer_runtime* the in-clone Python
    runtime folders are always deferred and their names written to the
    pending file.

    When LocaLM is running from this folder, nothing is touched unless
    *stop_running*, which stops those processes first.

    The report's ``exit`` is one of the EXIT_* codes."""
    root = Path(root).resolve()
    report = {"removed": [], "skipped": [], "warned": [], "refused": [],
              "failed": [], "deferred": [], "running": [], "stopped": [], "notes": [],
              "data": [], "venv": "", "ok": True, "no_manifest": False,
              "dry_run": bool(dry_run), "force": bool(force), "exit": EXIT_OK}

    m = load(root)
    if m is not None and (m.get("schema") or 0) > SCHEMA_VERSION:
        log(f"[uninstall] Manifest schema {m.get('schema')!r} is newer than this "
            "installer understands - aborting for safety. Nothing removed.")
        report["ok"] = False
        report["exit"] = EXIT_ABORTED
        return report
    old_root = ""
    if m is None:
        report["no_manifest"] = True
    else:
        m, old_root = _rebase(_upgrade(m, root), root)
    m = _with_journal_intents(m, root)
    for step in journal_state(root)["started"]:
        if step in _PROFILE_STEPS:
            report["notes"].append((
                step, f"setup was stopped while it was creating {_PROFILE_STEPS[step]}; "
                      "anything it left in your profile that does not point into this "
                      "folder is not removed - check by hand"))
    report["venv"] = str(root / ".venv")
    report["moved_from"] = old_root

    items, data_info = _plan(root, m, purge_data=purge_data,
                             defer_runtime=defer_runtime, old_root=old_root)
    report["data"] = data_info

    busy_dirs = ([root / ".venv"] + [root / n for n in RUNTIME_DIRS.values()]
                 + _kept_venv_folders(root))
    for info in data_info:
        if info["delete"] and info["mode"] == "owned":
            busy_dirs.append(Path(info["path"]))
        elif info["delete"]:
            busy_dirs.extend(Path(info["path"]) / e for e in info["entries"])
    running = running_from(busy_dirs)
    report["running"] = running or []
    if running is None:
        report["skipped"].append(("running LocaLM processes",
                                  "could not list processes on this system"))

    if dry_run:
        for it in items:
            _classify(report, it, force=force, dry_run=True, root=root)
        _global_command(report, m, root, old_root, dry_run=True)
        return _finish(report, root, m, items, dry_run=True)

    if report["running"]:
        if not stop_running:
            report["ok"] = False
            report["exit"] = EXIT_RUNNING
            return report
        if not _stop_all(report, busy_dirs):
            report["ok"] = False
            report["exit"] = EXIT_FAILED
            return report

    for it in items:
        _classify(report, it, force=force, dry_run=False, root=root)
    _global_command(report, m, root, old_root, dry_run=False)
    return _finish(report, root, m, items, dry_run=False)


EXIT_CANNOT_LIST = 4     # `running`: processes cannot be listed on this system


def running_in_folder(root, *, stop: bool = False, log=print) -> int:
    """List the programs running from inside *root*, one "PID <pid> <exe>" line
    each; with *stop*, stop them as well and rescan.

    Returns 0 when nothing (is left) running, EXIT_RUNNING when programs run and
    *stop* is False, EXIT_FAILED when one could not be stopped, EXIT_CANNOT_LIST
    when processes cannot be listed here. Nothing outside *root* is touched."""
    root = Path(root).resolve()
    found = running_from([root])
    if found is None:
        log("  [i] Could not list the running programs on this system.")
        return EXIT_CANNOT_LIST
    for pid, exe in found:
        log(f"PID {pid} {exe}")
    if not found:
        return 0
    if not stop:
        return EXIT_RUNNING
    report = {"running": found, "stopped": [], "failed": []}
    if not _stop_all(report, [root]):
        for label, why in report["failed"]:
            log(f"  [!] {label}: {why}")
        return EXIT_FAILED
    return 0


def _stop_all(report: dict, dirs: list, rounds: int = 3) -> bool:
    """Stop every process running from *dirs*, parents first, rescanning for
    anything a stopped process started meanwhile. False when one survives."""
    pending = list(report["running"])
    for _ in range(rounds):
        procs = list_processes()
        if procs is not None:
            pending = running_from(dirs, procs=procs) or []
            if not pending:
                return True
        started = {p[0]: p[3] for p in procs or []}
        for pid, exe in pending:
            label = f"PID {pid}" + (f" {exe}" if exe else "")
            if _stop(pid, start=started.get(pid)):
                if label not in report["stopped"]:
                    report["stopped"].append(label)
            else:
                report["failed"].append((label, "could not stop it - close LocaLM and try again"))
                return False
        time.sleep(0.5)
        pending = running_from(dirs) or []
        if not pending:
            return True
    for pid, exe in pending:
        report["failed"].append((f"PID {pid}" + (f" {exe}" if exe else ""),
                                 "keeps restarting - close LocaLM and try again"))
    return False


def _global_command(report: dict, m: Optional[dict], root: Path, old_root: str = "",
                    *, dry_run: bool) -> None:
    """Remove the optional global `localm` command through globalcmd. A
    recorded command that now points to another install is kept. When the
    install folder was moved from *old_root*, a command or PATH entry that
    points into *old_root* is removed if that folder no longer exists, and
    kept if it does (it then belongs to the install still there)."""
    if m is None or not (m.get("command_shim") or m.get("path_modified")):
        return
    shim = m.get("command_shim", "")
    if shim and Path(shim).name.lower() not in _SHIM_NAMES:
        report["refused"].append((shim, "not a localm command shim"))
        report["partial"] = True
        return
    gone = bool(old_root) and not os.path.exists(old_root)
    if shim and not (_shim_points_into(Path(shim), root)
                     or (gone and _shim_points_into(Path(shim), Path(old_root)))):
        report["skipped"].append((shim, "points to another LocaLM install - kept"))
        shim = ""
    path_dir = m.get("path_dir", "") if m.get("path_modified") else ""
    if path_dir and old_root and not gone and _inside(path_dir, old_root):
        report["skipped"].append((f"PATH entry {path_dir}",
                                  f"belongs to the LocaLM install in {old_root} - kept"))
        path_dir = ""
    if dry_run:
        if shim:
            report["removed"].append(shim)
        if path_dir:
            report["removed"].append(f"PATH entry {path_dir}")
        return
    try:
        from localm import globalcmd
        gc = globalcmd.uninstall_command(path_dir, shim)
    except Exception as e:
        report["failed"].append((shim or path_dir,
                                 f"could not remove the global command: {e}"))
        return
    report["removed"].extend(gc.get("removed", []))
    for n in gc.get("notes", []):
        if n.startswith("could not"):
            report["failed"].append((shim or path_dir, n))
        else:
            report["skipped"].append((n, "global command"))


def _classify(report: dict, it: _Item, *, force: bool, dry_run: bool,
              root: Path) -> None:
    st = it.status
    if st == "gone":
        report["skipped"].append((it.path, "already gone"))
        return
    if st == "keep":
        report["skipped"].append((it.path, it.reason))
        return
    if st == "refuse":
        report["refused"].append((it.path, it.reason))
        return
    if st == "note":
        report["notes"].append((it.path, it.reason))
        return
    if st in ("warn", "warn-defer"):
        report["warned"].append((it.path, it.reason))
        if not force:
            return
        st = "defer" if st == "warn-defer" else "remove"
        if dry_run:
            return
    if st == "defer":
        report["deferred"].append(it.path)
        return
    if it.kind == "path-entry":
        label = f"PATH entry {it.path}"
        if dry_run:
            report["removed"].append(label)
            return
        try:
            from localm import globalcmd
            changed = globalcmd._win_path_remove(it.path)
        except Exception as e:
            report["failed"].append((label, f"could not update PATH: {e}"))
            return
        if changed:
            report["removed"].append(label)
        else:
            report["skipped"].append((label, "already gone"))
        return
    if it.kind == "rc-line":
        label = f"uv line in {it.path}"
        if dry_run:
            report["removed"].append(label)
            return
        try:
            n = _strip_uv_lines(Path(it.path), Path(it.root) if it.root else root)
        except (OSError, ValueError) as e:
            report["failed"].append((label, f"could not edit it: {e}"))
            return
        if n:
            report["removed"].append(label)
        else:
            report["skipped"].append((label, "already gone"))
        return
    if it.kind == "comfy-link":
        from localm import comfy_link
        label = str(comfy_link.link_folder(it.path))
        if dry_run:
            report["removed"].append(label)
            return
        try:
            gone = comfy_link.remove_link(it.path, it.root)
        except OSError as e:
            report["refused"].append((label, f"could not remove it: {e} - delete it by hand"))
            report["partial"] = True
            return
        if gone:
            report["removed"].append(label)
        else:
            report["skipped"].append((label, "already gone"))
        return
    p = Path(it.path)
    if not (p.exists() or _is_link(p)):
        report["skipped"].append((it.path, "already gone"))
        return
    if dry_run:
        report["removed"].append(f"{it.path}  (if it is empty by then)"
                                 if it.kind == "empty-dir" else it.path)
        return
    try:
        if it.kind == "empty-dir":
            try:
                p.rmdir()
            except OSError:
                report["skipped"].append((it.path, "not empty - kept"))
                return
        elif it.kind in ("data", "runtime", "venv", "venv-copy", "update", "data-entry",
                         "lib"):
            _remove_entry(p)
        elif p.is_dir() and not _is_link(p):
            report["refused"].append((it.path, "expected a file, found a folder"))
            return
        else:
            _remove_entry(p)
        report["removed"].append(it.path)
    except OSError as e:
        if it.kind in ("venv-copy", "update"):
            report["refused"].append((it.path, f"could not remove it: {e} - delete it by hand"))
            report["partial"] = True
        else:
            report["failed"].append((it.path, f"could not remove: {e}"))


def _finish(report: dict, root: Path, m: Optional[dict], items: list[_Item],
            *, dry_run: bool) -> dict:
    asked_refused = report.get("partial") or any(
        it.status == "refuse" and it.kind in ("data", "data-entry", "venv", "runtime", "lib", "file")
        for it in items)
    if report["failed"]:
        report["ok"] = False
        report["exit"] = EXIT_FAILED
    elif asked_refused:
        report["exit"] = EXIT_PARTIAL
    if dry_run:
        _sweep_pycache(report, root, dry_run=True)
        return report
    if report["failed"]:
        # Keep the manifest and the runtime; write no pending file.
        report["deferred"] = []
        try:
            pending_path(root).unlink()
        except OSError:
            pass
        return report
    _sweep_pycache(report, root, dry_run=False)
    names = [Path(p).name for p in report["deferred"]
             if Path(p).name in DEFERRABLE and _same(p, root / Path(p).name)]
    if names:
        keep = {"schema": SCHEMA_VERSION}
        if ".venv" in names:
            keep["venv"] = str(root / ".venv")
        for key, name in RUNTIME_DIRS.items():
            if name in names:
                keep[key] = str(root / name)
                keep["runtime_contained"] = True
        try:
            _write(root, keep)
            pending_path(root).write_text("\n".join(names) + "\n", encoding="ascii")
            journal_reset(root)
        except OSError as e:
            report["failed"].append((str(pending_path(root)), f"could not write: {e}"))
            report["ok"] = False
            report["exit"] = EXIT_FAILED
        return report
    for p in (manifest_path(root), pending_path(root), journal_path(root)):
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        except OSError as e:
            report["failed"].append((str(p), f"could not remove: {e}"))
            report["ok"] = False
            report["exit"] = EXIT_FAILED
    return report


def _pycache_dirs(root: Path, keep: Iterable[str] = ()) -> list[Path]:
    """The ``__pycache__`` folders under *root*, outside ``.git``, the runtime
    folders uninstall removes whole, the folders in *keep*, and links."""
    kept = [Path(k) for k in keep]
    out: list[Path] = []
    for dirpath, dirnames, _files in os.walk(root):
        here = Path(dirpath)
        if here == root:
            dirnames[:] = [d for d in dirnames if d not in DEFERRABLE and d != ".git"]
        dirnames[:] = [d for d in dirnames if not _is_link(here / d)
                       and not any(_same(here / d, k) for k in kept)]
        if "__pycache__" in dirnames:
            out.append(here / "__pycache__")
            dirnames.remove("__pycache__")
    return out


def _sweep_pycache(report: dict, root: Path, *, dry_run: bool) -> None:
    """Remove the Python bytecode caches running LocaLM from this folder
    created, leaving any inside a data folder that is not deleted whole."""
    keep = [d["path"] for d in report["data"] if not (d["delete"] and d["mode"] == "owned")]
    dirs = _pycache_dirs(root, keep)
    if not dirs:
        return
    left = 0
    if not dry_run:
        for d in dirs:
            try:
                _rmtree(d)
            except OSError:
                left += 1
    label = f"{root}{os.sep}...{os.sep}__pycache__  ({len(dirs)} Python bytecode cache folders)"
    if left:
        report["skipped"].append((label, f"{left} could not be removed - they are "
                                         "only caches and can be deleted by hand"))
    else:
        report["removed"].append(label)


def finish_pending(root) -> tuple[list, list]:
    """Remove the folders named in the pending file (allowlisted names only),
    then the pending file and the manifest when all are gone. For callers that
    run after the uninstaller's process has exited. Returns (removed, left)."""
    root = Path(root).resolve()
    try:
        names = pending_path(root).read_text(encoding="ascii").split()
    except (OSError, ValueError):
        return [], []
    removed, left = [], []
    for name in names:
        if name not in DEFERRABLE:
            continue
        p = root / name
        if not p.exists():
            continue
        try:
            _rmtree(p)
            removed.append(str(p))
        except OSError:
            left.append(str(p))
    if not left:
        for p in (pending_path(root), manifest_path(root)):
            try:
                p.unlink()
            except OSError:
                pass
    return removed, left


# --------------------------------------------------------------------------- #
#  Report                                                                      #
# --------------------------------------------------------------------------- #

def format_report(rep: dict) -> list[str]:
    """The report as the lines setup prints."""
    dry = rep.get("dry_run")
    out: list[str] = []

    def section(title, rows):
        if rows:
            out.append(f"  {title}")
            out.extend(f"    {r}" for r in rows)

    running = [f"PID {pid}  {exe or '(started by LocaLM)'}" for pid, exe in rep.get("running", [])]
    if dry:
        section("LocaLM is running from this folder - it will be stopped first:", running)
    section("Stopped:", rep.get("stopped", []))
    whole = [d["path"] for d in rep.get("data", []) if d["delete"] and d["mode"] == "owned"]
    entries = [os.path.join(d["path"], e) for d in rep.get("data", []) if d["delete"]
               for e in d["entries"]]
    removed = [x for x in rep.get("removed", [])
               if not any(_inside(x, d) for d in whole)
               and not any(_same(x, e) for e in entries)]
    if dry:
        removed = list(rep.get("deferred", [])) + removed
    section("Will be removed:" if dry else "Removed:", removed)
    if rep.get("data"):
        failed = [x for x, _ in rep.get("failed", [])]
        refused = [x for x, _ in rep.get("refused", [])]
        out.append("  Your saved data (chats, settings, downloaded models, generated images):")
        for d in rep["data"]:
            size = human_size(d["bytes"]) + ("" if d["complete"] else "+")
            what = f"{d['path']}  ({size}, {d['files']:,} files)"
            if not d["delete"] and any(_same(x, d["path"]) for x in refused):
                out.append(f"    NOT DELETED (see REFUSED below): {what}")
            elif not d["delete"]:
                out.append(f"    KEPT: {what}")
            elif d["mode"] == "owned":
                if dry:
                    out.append(f"    WILL BE DELETED: {what}")
                elif any(_same(x, d["path"]) for x in failed):
                    out.append(f"    NOT DELETED (see below): {what}")
                else:
                    out.append(f"    DELETED: {what}")
            else:
                out.append(f"    In {what}:")
                bad = [e for e in d["entries"]
                       if any(_same(x, os.path.join(d["path"], e)) for x in failed)]
                done = [e for e in d["entries"] if e not in bad]
                if done:
                    out.append(f"      {'will be deleted' if dry else 'deleted'}: "
                               + ", ".join(done))
                if bad:
                    out.append("      NOT deleted (see below): " + ", ".join(bad))
                if d["kept_entries"]:
                    out.append("      kept (see Kept below): " + ", ".join(d["kept_entries"]))
    kept = [f"{x}  ({why})" for x, why in rep.get("skipped", [])
            if why not in ("already gone", "your saved data")]
    section("Kept:", kept)
    section("Not in the install record - removed only if you continue:" if dry
            else ("Not in the install record - removed:" if rep.get("force")
                  else "Not in the install record - kept:"),
            [f"{x}  ({why})" for x, why in rep.get("warned", [])])
    section("REFUSED - never removed:", [f"{x}  ({why})" for x, why in rep.get("refused", [])])
    section("Could not remove:", [f"{x}  ({why})" for x, why in rep.get("failed", [])])
    section("Also note:", [f"{x}  ({why})" for x, why in rep.get("notes", [])])
    if rep.get("moved_from"):
        out.append(f"  This install was set up in {rep['moved_from']}; what was recorded "
                   "there was looked for in this folder.")
    if rep.get("no_manifest"):
        out.append("  [!] No install record (.localm-install.json) was found, so the")
        out.append("      items above are LocaLM's usual locations, not a record.")
    if not out:
        out.append("  Nothing to remove.")
    return out


def _print_report(rep: dict) -> None:
    for line in format_report(rep):
        print(line)


# --------------------------------------------------------------------------- #
#  CLI: invoked by setup.sh / setup.bat (python -m localm.install_manifest)    #
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="localm.install_manifest")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("record", help="merge what setup created into the manifest")
    r.add_argument("--root", default=".")
    r.add_argument("--venv", default="")
    r.add_argument("--lib-dir", default="")
    r.add_argument("--home-cfg", default="")
    r.add_argument("--data-dir", default="")
    r.add_argument("--data-created", action="store_true")
    r.add_argument("--shortcut", default="")
    r.add_argument("--stamp", default="")
    r.add_argument("--runtime-contained", action="store_true")
    r.add_argument("--python-dir", default="")
    r.add_argument("--cache-dir", default="")
    r.add_argument("--note-uv-cache", action="store_true",
                   help="record the cache folder uv uses in this environment")
    r.add_argument("--uv-dir", default="")
    r.add_argument("--uv-shared-installed", action="store_true")
    r.add_argument("--uv-exe", default="")
    r.add_argument("--path-dir", default="")
    r.add_argument("--command-shim", default="")
    r.add_argument("--path-modified", action="store_true")
    r.add_argument("--file", action="append", default=[],
                   help="another file setup created (repeatable)")

    d = sub.add_parser("prepare-data", help="create the data folder and record it")
    d.add_argument("--root", default=".")
    g = d.add_mutually_exclusive_group(required=True)
    g.add_argument("--portable", action="store_true")
    g.add_argument("--data-dir", default="")
    g.add_argument("--keep-current", action="store_true",
                   help="prepare the data folder this install already uses")

    c = sub.add_parser("current-data", help="print the data folder this install uses "
                                            "(exit 1 when there is none, 3 when it is "
                                            "set but not available)")
    c.add_argument("--root", default=".")

    sub.add_parser("data-note", help="print what LOCALM_HOME changes about the "
                                     "data folder (nothing when it is not set)")

    u = sub.add_parser("uninstall", help="remove what setup created")
    u.add_argument("--root", default=".")
    u.add_argument("--purge-data", action="store_true",
                   help="also delete the saved data (chats, settings, models)")
    u.add_argument("--dry-run", action="store_true")
    u.add_argument("--force", action="store_true",
                   help="also remove items with no install record (after the "
                        "caller has warned the user); never overrides the "
                        "catastrophic-path guard")
    u.add_argument("--stop-running", action="store_true",
                   help="stop LocaLM processes running from this folder first")
    u.add_argument("--defer-runtime", action="store_true",
                   help="leave the in-clone Python runtime for the calling "
                        f"script to delete, named in {PENDING_NAME}")

    rn = sub.add_parser("running", help="list LocaLM programs running from this folder "
                                        "(exit 3 when some do); --stop stops them")
    rn.add_argument("--root", default=".")
    rn.add_argument("--stop", action="store_true")

    f = sub.add_parser("finish", help="remove what a previous uninstall deferred")
    f.add_argument("--root", default=".")

    j = sub.add_parser("journal", help="the setup journal: begin/done STEP, "
                                       "intend KIND PATH, complete, resume, status, reset")
    j.add_argument("--root", default=".")
    j.add_argument("action", choices=list(_JOURNAL_EVENTS) + ["status", "reset"])
    j.add_argument("name", nargs="?", default="")
    j.add_argument("path", nargs="?", default="")

    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    if args.cmd == "current-data":
        current, exists = configured_data_dir(args.root)
        if not current:
            return 1
        print(current)
        return 0 if exists else EXIT_UNAVAILABLE
    if args.cmd == "data-note":
        note = env_data_dir_note()
        if note:
            print()
            print(f"  [!] {note}")
        return 0
    if args.cmd == "prepare-data" and args.keep_current:
        current, exists = configured_data_dir(args.root)
        if not current:
            print("  [!] No data folder is set up in this folder yet.")
            return 1
        if not exists:
            print(f"  [!] The data folder this install uses, {current}, is not available.")
            return EXIT_UNAVAILABLE
        portable = _same(current, Path(args.root).resolve() / PORTABLE_HOME)
        args.portable, args.data_dir = portable, ("" if portable else current)
    if args.cmd == "record":
        try:
            p = record(args.root, venv=args.venv, lib_dir=args.lib_dir,
                       home_cfg=args.home_cfg, data_dir=args.data_dir,
                       data_created=args.data_created, shortcut=args.shortcut,
                       stamp=args.stamp, runtime_contained=args.runtime_contained,
                       python_dir=args.python_dir, cache_dir=args.cache_dir,
                       uv_dir=args.uv_dir, uv_shared_installed=args.uv_shared_installed,
                       uv_exe=args.uv_exe,
                       path_dir=args.path_dir, command_shim=args.command_shim,
                       path_modified=args.path_modified, files=args.file,
                       uv_cache_dir=(uv_cache_of(args.root, args.uv_exe)
                                     if args.note_uv_cache else ""))
        except (OSError, ValueError) as e:
            print(f"[install] could not record the install: {e}", file=sys.stderr)
            return 1
        print(f"[install] recorded manifest at {p}")
        return 0
    if args.cmd == "prepare-data":
        try:
            target = prepare_data(args.root, data_dir=args.data_dir,
                                  portable=args.portable)
        except (OSError, ValueError) as e:
            print(f"  [!] Cannot use that data folder: {e}")
            return 1
        for line in data_dir_lines(target):
            print(f"  {line}")
        own = models_folder.own_folder(target)
        if models_folder.is_shared(own):
            print(f"  Models in this folder stay where they are. New ones go into {own}.")
        return 0
    if args.cmd == "journal":
        if args.action == "reset":
            journal_reset(args.root)
            return 0
        if args.action == "status":
            st = journal_state(args.root)
            print(describe_journal(st))
            return EXIT_INCOMPLETE if st["exists"] and not st["complete"] else 0
        try:
            journal_event(args.root, args.action, args.name, args.path)
        except (OSError, ValueError) as e:
            print(f"[install] could not write the setup journal: {e}", file=sys.stderr)
            return 1
        return 0
    if args.cmd == "running":
        return running_in_folder(args.root, stop=args.stop)
    if args.cmd == "finish":
        removed, left = finish_pending(args.root)
        for p in removed:
            print(f"  Removed: {p}")
        for p in left:
            print(f"  [!] Could not remove {p} - close any LocaLM window and delete it by hand.")
        return 1 if left else 0
    rep = uninstall(args.root, purge_data=args.purge_data, dry_run=args.dry_run,
                    force=args.force, stop_running=args.stop_running,
                    defer_runtime=args.defer_runtime)
    _print_report(rep)
    if rep["exit"] == EXIT_RUNNING:
        print("  [!] LocaLM is running from this folder. Close it (or let setup stop")
        print("      it) and run uninstall again. Nothing was changed.")
    return rep["exit"]


if __name__ == "__main__":
    raise SystemExit(main())
