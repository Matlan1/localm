# SPDX-License-Identifier: AGPL-3.0-or-later
"""The restore program (``restore <root>``): puts the install at *root* back after an
update that was interrupted, or ends one that was done. Text goes to stderr. At a
terminal it asks what to do about what it cannot change; without one it waits its full
time and then says what is in the way."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from . import disk, job, mover, shared, steps, steps_update

#: Exit status: localm may start; it may not; another process is updating the install.
OK, FAILED, BUSY = 0, 1, 3
#: The phases in which nothing of the install was changed or the new version is in use.
_LEAVES_RUNNING = (job.ENDING, job.DONE, job.ENDED)
#: The phase in the record of an install whose setup has to install the packages before
#: anything of localm starts (``localm/__init__.py`` lets what setup starts through).
SETUP = "setup"
#: The phase in the record of a repair that moved files out of the venv and has not ended.
REPAIR = "repair"
#: Seconds a process that has just started has until it says that it waits.
_ARRIVE_S = 1.0
_DOWNLOAD = "https://github.com/Matlan1/localm/releases"
_NOT_BACK = "The interrupted update could not be undone: "


def say(text: str) -> None:
    """Print *text* on stderr, as long as that can be written to."""
    if sys.stderr is not None:
        try:
            print(text, file=sys.stderr, flush=True)
        except (OSError, ValueError):
            sys.stderr = None


def at_terminal() -> bool:
    return bool(sys.stderr and sys.stdin and sys.stderr.isatty() and sys.stdin.isatty())


def _try_again(answers=None, *, then: str = "LocaLM does not start", tell=None) -> bool:
    """Ask "Try again" or "Cancel" through *tell* (:func:`say` when None), reading the
    answer from the lines of *answers* (standard input when None); *then* says what
    cancel does. True to try again; the end of *answers* counts as cancel."""
    tell = tell or say
    while True:
        tell("  [T] Try again   [C] Cancel" + (f" ({then})" if then else ""))
        answer = (sys.stdin if answers is None else answers).readline()
        if answer.strip().lower()[:1] in ("t", "c"):
            return answer.strip().lower().startswith("t")
        if not answer:
            return False


def _ask(held: disk.Held) -> bool:
    say(f"{held}. Close that program, then try again.")
    return _try_again()


def run(root) -> int:
    """Put the install at *root* back and return the exit status."""
    try:
        while True:
            code, lines = _once(root)
            for line in lines:
                say(line)
            if code != FAILED or not at_terminal() or not _try_again():
                return code
    except KeyboardInterrupt:
        say("Stopped. The next start of LocaLM goes on with it.")
        return FAILED


def _once(root) -> tuple:
    """One attempt: the exit status and the lines for the user."""
    try:
        with job.Lock(root) as lock:
            if _phase(root) == REPAIR:
                return _undo_repair(root)
            if _waits_for_setup(root) and not in_setup():
                return FAILED, [f"LocaLM's setup did not finish. Run setup in {root} again."]
            notes: list = []
            changed = ""
            try:
                changed = _changed_over(root)
                if changed:
                    why = [f"{changed} of LocaLM was changed since its update was interrupted: "
                           "it is neither the version before the update nor the one after it."]
                else:
                    running = _end_running(lock)
                    if running:
                        return FAILED, [_NOT_BACK + line for line in running]
                    result = steps_update.put_back(
                        lock, uv=find_uv(root), env=environment(root), say=say,
                        network=network(root), ask=_ask if at_terminal() else None)
                    notes, why = result.notes, [_NOT_BACK + line for line in result.errors]
                    if not why or result.held:
                        return (FAILED if why else OK), [*notes, *why]
                    if not in_setup():
                        return FAILED, [*notes, *why, *ways_out(root)]
            except mover.Unreadable as e:
                why = [_NOT_BACK + str(e)]
            aside = _set_aside(lock, added=not changed)
            return (OK, [*notes, aside]) if aside else (FAILED, [*notes, *why, *ways_out(root)])
    except job.Busy as e:
        by = ", ".join(f"{h['name']} (pid {h['pid']})"
                       for h in disk.holders_of(mover.update_folder(root) / "lock"))
        return BUSY, [f"{e}{by and ': ' + by}"]
    except PermissionError as e:
        return FAILED, [f"{_NOT_BACK}{e}. Close the program that holds it, or start LocaLM with "
                        f"the account that installed it."]
    except steps.STEP_ERRORS as e:
        return FAILED, [_NOT_BACK + str(e), *([] if isinstance(e, disk.Held) else ways_out(root))]


# ------------------------------------------------------------- what still runs

def _end_running(lock: job.Lock) -> list:
    """End what an interrupted update left running, except the processes that wait at
    the gate for this and the programs they started. Returns a line for each process of
    localm that still runs, the ones above this one among them."""
    procs, record = shared.also("procs"), job.current(lock.root)
    if procs is None or record is None or record.phase in _LEAVES_RUNNING:
        return []
    root, holders = disk.short_path(disk.real_folder(lock.root)), shared.apply_update.rm_holders
    seen: dict = {}

    def arrives(e) -> bool:
        return time.monotonic() - seen.setdefault(e.key, time.monotonic()) < _ARRIVE_S

    # The processes end_others spared in this pass because they had just arrived.
    arrived: set = set()

    def spared(running) -> set:
        found = _waiting(lock.root, running)
        for e in running:
            if e.recorded:
                if arrives(e):
                    found.add(e.pid)
                    arrived.add(e.key)
            elif e.parent and e.parent[0] in found:
                found.add(e.pid)
        return found

    try:
        while True:
            arrived.clear()
            left = procs.end_others(root, spare=spared, holders=holders)
            running = procs.list(root, holders=holders)
            waiting = _waiting(lock.root, running)
            left = left or [e for e in running if e.recorded and e.pid not in waiting]
            # One spared as arriving in this pass is ended in the next, however long the
            # pass took.
            if not any([e.key in arrived or arrives(e) for e in left]):
                break
            time.sleep(0.1)
    except OSError as e:
        return [str(e), *(_in_the_way(w) for w in getattr(e, "in_the_way", ()))]
    return [f"a process of LocaLM still runs ({e.purpose}): "
            + "; ".join(map(_in_the_way, e.in_the_way or ({"pid": e.pid, "name": "process"},)))
            for e in left]


def _in_the_way(what: dict) -> str:
    by = f"{what['name']} (pid {what['pid']})" if what.get("pid") else "the program"
    return f"close {by}, which holds {what['path']}" if what.get("path") else f"close {by}"


def _waiting(root, running: list) -> set:
    """The pids of *running* that wait at the gate. Deletes what ended ones left."""
    here = {f"waiting-{e.pid}-{e.start}": e.pid for e in running}
    folder, found = mover.update_folder(root), set()
    for name in os.listdir(folder):
        if name in here:
            found.add(here[name])
        elif name.startswith("waiting-"):
            disk.unlink(folder / name)
    return found


# ------------------------------------------------- an update that cannot be told

def ways_out(root) -> list:
    """What a user can do about an update that can be neither finished nor undone."""
    return [f"LocaLM does not start, because its files may be of two versions. The files the "
            f"update replaced are in {disk.short_path(mover.update_folder(root))}.",
            f"What helps: run setup in {root}. If it says this too, download LocaLM from "
            f"{_DOWNLOAD}, unzip it over {root} and run setup there (your chats, settings and "
            f"models stay). Setup with --uninstall removes LocaLM."]


def _changed_over(root) -> str:
    """What tells one release from another and is neither as the unfinished update found
    it nor as it leaves it (another release was put over the install, or the user changed
    it), or an empty string."""
    record = job.current(root)
    if (record is None or record.phase in (job.DONE, job.ENDED)
            or not mover.has_plans(root, record.id)):
        return ""
    ops = [op for plan in mover.read_plans(root, record.id) if plan.step == mover.FILES
           for op in plan.ops]
    for rel in (shared.update_package.NAME, "localm/__init__.py"):
        known = [i for op in ops if op.path == rel for i in (op.old, op.new, *op.release) if i]
        path = disk.real_folder(root) / rel
        if known and disk.lstat(path) is not None and not any(disk.same(path, i) for i in known):
            return rel
    return ""


def end_setup(root) -> int:
    """Delete the record that setup keeps in phase :data:`SETUP` while it makes the Python
    environment again, once that stands. A record in any other phase is of an update and
    stays. Returns :data:`OK` (deleted, or nothing to delete), :data:`BUSY` (another
    process holds the lock of the update) or :data:`FAILED`; each but OK is said."""
    root = os.path.abspath(root)
    try:
        with job.Lock(root):
            if _waits_for_setup(root):
                disk.unlink(job.record_path(root))
            elif disk.lstat(job.record_path(root)) is not None:
                say(f"{job.record_path(root)} is of an update, not of setup: it stays.")
        return OK
    except job.Busy as e:
        say(f"{e}. The record of the interrupted update stays; run setup again once that "
            "has ended.")
        return BUSY
    except (OSError, disk.Held, disk.Unsafe) as e:
        say(f"The record of the interrupted update could not be deleted: {e}. Run setup again.")
        return FAILED


def _phase(root) -> str:
    """The phase in the record of the install at *root*, an empty string when it has none
    that can be read."""
    try:
        raw = disk.read_json(job.record_path(root), job.MAX_RECORD_BYTES)
    except (OSError, ValueError, disk.Held, disk.Unsafe):
        return ""
    phase = raw.get("phase") if isinstance(raw, dict) else ""
    return phase if isinstance(phase, str) else ""


def _waits_for_setup(root) -> bool:
    return _phase(root) == SETUP


def _undo_repair(root) -> tuple:
    """The exit status and the lines for a repair that ended before it was done: every
    package it was replacing is restored from the copy of the venv it kept, whole
    (``updater_components.replay_aside``), and its record is deleted, unless something
    cannot be restored. Can be run again after it was ended halfway."""
    components = shared.updater_components
    venv = Path(root) / ".venv"
    try:
        state = components.aside_state(venv)
    except OSError as e:
        state, damaged = None, str(e)
    else:
        damaged = ""
    errors = [damaged] if damaged else components.replay_aside(venv)
    if errors:
        folder = components._move_aside_dir(venv)
        return FAILED, [f"A repair of LocaLM was interrupted and its packages could not be put "
                        f"back: {'; '.join(errors[:5])}.",
                        f"The files are in {folder}. Close the programs that use them, then "
                        "start LocaLM again; do not delete that folder."]
    if (state and not (state["moves"] or state["dists"]) and state["snapshot"]
            and state["copy"] and components._holds_copy(Path(state["snapshot"]),
                                                          Path(state["copy"]))):
        components.discard(Path(state["snapshot"]))
    disk.unlink(job.record_path(root))
    if state and (state["moves"] or state["dists"]):
        return OK, [f"A repair of LocaLM was interrupted: {len(state['dists'])} packages are "
                    "as they were before it. Run 'localm update --repair' again."]
    return OK, ["A repair of LocaLM was interrupted before it changed anything it had written "
                "down. Run 'localm update --repair' again."]


def _set_aside(lock: job.Lock, *, added: bool = True) -> str:
    """Put what an update that can be neither finished nor undone left away, when the
    files of the install are exactly those of one release; with *added*, also only when
    no file those updates added is there outside that release. Under setup the record stays,
    in phase :data:`SETUP`, until setup has made a new Python environment; otherwise this
    does nothing when Python packages were being replaced. Returns the line that says so,
    or an empty string."""
    root = disk.real_folder(lock.root)
    ids = [n for n in job.ids(root) if job.over_of(root, n) is None]
    version = release_of(root)
    if not version or (added and _added_left(root, ids)) or (not in_setup() and any(
            disk.lstat(mover.venv_folder(root, n)) is not None for n in ids)):
        return ""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    folder = mover.update_folder(root)
    if in_setup():
        disk.write_json(job.record_path(root), {"id": "0" * 32, "phase": SETUP})
        kept = disk.real_folder(root / ".venv") / mover.VENV_KEPT
        if disk.lstat(kept) is not None:
            disk.move(kept, folder / "kept" / f"venv-{stamp}", disk.Wait())
    for name in ids:
        os.rename(folder / name, folder / f"aside-{name}-{stamp}")
    if not in_setup() and disk.lstat(job.record_path(root)) is not None:
        os.rename(job.record_path(root), folder / f"aside-{stamp}.json")
    return (f"The files of this install are those of LocaLM {version}. What an interrupted "
            f"update left is put aside in {disk.short_path(folder)}."
            + (" Setup installs its Python packages again." if in_setup() else ""))


def release_of(root) -> str:
    """The version of the release whose statement the install at *root* has, when every
    file it states is there as stated, else an empty string."""
    try:
        version, differ = stated_differences(root, first=True)
    except (OSError, ValueError, disk.Unsafe, disk.Held):
        return ""
    return "" if differ else version


def stated_differences(root, *, first: bool = False) -> tuple:
    """``(version, paths)``: the version of the release whose statement the install at
    *root* has (empty when it has none that can be read) and the files it states that
    are absent or differ, in the statement's order; with *first*, at most the first of
    them. Raises OSError, ValueError, :class:`.disk.Unsafe` or :class:`.disk.Held`."""
    stated = _statement(root)
    if stated is None:
        return "", []
    differ = []
    a = mover.area(root, "0" * 32, mover.FILES, 1)
    for rel, identity in stated["files"].items():
        if a.inside(rel):
            path, st = a.find(rel)
            if st is None or not disk.same(path, identity, disk.Wait(0)):
                differ.append(rel)
                if first:
                    break
    return stated["version"], differ


def _statement(root) -> Optional[dict]:
    """The statement of the release the install at *root* has, None when it has none
    that can be read."""
    package = shared.update_package
    try:
        raw = disk.read_file(Path(root) / package.NAME, package.MAX_BYTES)
        return package.parse((raw or b"").decode("utf-8"))
    except (OSError, ValueError, disk.Unsafe, disk.Held):
        return None


def _added_left(root, ids: list) -> bool:
    """Whether a file that one of the updates *ids* added is there and is not a file of
    the release the install now has: the files are then not those of one release."""
    stated = set((_statement(root) or {"files": {}})["files"])
    try:
        a = mover.area(root, "0" * 32, mover.FILES, 1)
        for update_id in ids:
            try:
                plans = mover.read_plans(root, update_id) if mover.has_plans(root, update_id) else []
            except mover.Unreadable:   # damaged plans: only the stated files are looked at
                continue
            for plan in plans:
                for op in plan.ops if plan.step == mover.FILES else ():
                    if op.old is None and op.path not in stated and a.inside(op.path) and (
                            a.find(op.path)[1] is not None):
                        return True
    except (OSError, disk.Unsafe, disk.Held):
        return True
    return False


# ---------------------------------------------- what it needs of the install

def in_setup() -> bool:
    return os.environ.get("LOCALM_SETUP") == "1"


def _json(path: Path) -> dict:
    """What the JSON file *path* holds, an empty dict when it is not there. Raises
    OSError, ValueError or :class:`.disk.Held`."""
    raw = disk.read_json(path, 4 * 1024 * 1024)
    if raw is not None and not isinstance(raw, dict):
        raise ValueError(f"{path} is damaged")
    return raw or {}


def _installed(root) -> dict:
    """The record of what setup installed, empty when it cannot be read."""
    try:
        return _json(Path(root) / ".localm-install.json")
    except (OSError, ValueError, disk.Held, disk.Unsafe):
        return {}


def find_uv(root) -> Optional[str]:
    """The uv of the install at *root*: the one inside it, the one its record names, the
    one in its Python environment, or the one of the user. Never one from PATH."""
    root, name = Path(root), "uv.exe" if os.name == "nt" else "uv"
    home = Path(os.path.expanduser("~"))
    for path in (root / ".uv" / name, root / ".uv" / "bin" / name,
                 str(_installed(root).get("uv_exe") or ""),
                 root / ".venv" / ("Scripts" if os.name == "nt" else "bin") / name,
                 home / ".local" / "bin" / name, home / ".cargo" / "bin" / name):
        if (path and os.path.isabs(path) and os.path.isfile(path)
                and (os.name == "nt" or os.access(path, os.X_OK))):
            return str(path)
    return None


def environment(root, base=None) -> dict:
    """The environment for uv at the install at *root*: a copy of *base* (this process's
    environment when None). ``UV_CACHE_DIR`` is the cache the install's record names
    (``uv_cache_dir``, else ``cache_dir``; a folder that is not there and cannot be made
    is skipped, which is said), else ``<root>/.cache`` when that is a uv cache or the
    install is self-contained, else the cache :func:`_holding_cache` finds, else the
    folder uv itself uses in this environment (:func:`_named_by_uv`), else
    ``<root>/.cache``; ``UV_NO_CACHE`` is removed. ``UV_PYTHON_INSTALL_DIR`` is the recorded
    ``python_dir``, else ``<root>/.python`` when that folder is there or the install is
    self-contained; otherwise it is left as *base* has it. uv checks servers with
    the certificates of ``selfcmd.uv_certificates``."""
    env = shared.selfcmd.uv_certificates(dict(os.environ if base is None else base))
    record = _installed(root)
    inside = Path(os.path.abspath(root))
    own = str(inside / ".cache")
    cache = ""
    for key in ("uv_cache_dir", "cache_dir"):
        named = _recorded(root, record, key)
        if named and (os.path.isdir(named) or os.path.isdir(os.path.dirname(named))):
            cache = named
            break
        if named:
            say(f"The package cache {named}, named in the record of this install, is not there "
                "and cannot be made; another one is used.")
    if not cache and not (record.get("runtime_contained") or _is_uv_cache(own)):
        cache = _holding_cache(inside, env) or _uv_default_cache(inside, env)
    env["UV_CACHE_DIR"] = cache or own
    env.pop("UV_NO_CACHE", None)
    python = _recorded(root, record, "python_dir")
    if not python and (record.get("runtime_contained") or (inside / ".python").is_dir()):
        python = str(inside / ".python")
    if python:
        env["UV_PYTHON_INSTALL_DIR"] = python
    return env


def note_cache(root, cache: str) -> None:
    """Name *cache* as ``uv_cache_dir`` in the record of the install at *root*, when that
    record names no cache and uv has used *cache*. Without a record nothing is written.
    Raises OSError, ValueError or :class:`.disk.Held`."""
    path = Path(root) / ".localm-install.json"
    record = _json(path)
    if (record and not record.get("uv_cache_dir") and not record.get("cache_dir")
            and _is_uv_cache(cache)):
        disk.write_json(path, {**record, "uv_cache_dir": cache})


def _is_uv_cache(folder) -> bool:
    """Whether uv has used *folder* as its cache."""
    try:
        names = os.listdir(folder)
    except OSError:
        return False
    return "CACHEDIR.TAG" in names or any(n.startswith("archive-v") for n in names)


def _holding_cache(root: Path, env: dict) -> str:
    """The uv cache that holds most of the packages in the Python environment of the
    install at *root*, the first of equals in the order of :func:`_cache_folders`.
    "" when none holds one, or the install has no Python environment."""
    components = shared.updater_components
    site = components.site_packages(root / ".venv")
    wanted = {info[2] for info in components.dist_infos(site)} if site else set()
    best, most = "", 0
    for folder in _cache_folders(root, env) if wanted else ():
        held = len(_held(folder, wanted))
        if held > most:
            best, most = folder, held
        if most == len(wanted):
            break
    return best


def _cache_folders(root: Path, env: dict):
    """The folders a uv cache of the install at *root* can be in, each once: the one its
    uv names without ``UV_CACHE_DIR`` (uv's configuration or default), the one
    ``UV_CACHE_DIR`` of *env* names, and uv's default folders."""
    def places():
        yield _named_by_uv(root, env)
        yield env.get("UV_CACHE_DIR", "")
        home = os.path.expanduser("~")
        if os.name == "nt":
            yield os.path.join(env.get("LOCALAPPDATA", ""), "uv", "cache")
        yield os.path.join(env.get("XDG_CACHE_HOME", ""), "uv")
        yield os.path.join(home, ".cache", "uv")
        yield os.path.join(home, "Library", "Caches", "uv")

    seen = set()
    for folder in places():
        key = os.path.normcase(folder)
        if os.path.isabs(folder) and key not in seen:
            seen.add(key)
            yield folder


def _uv_default_cache(root: Path, env: dict) -> str:
    """The folder uv itself uses in *env* for the install at *root* when it has a Python
    environment, else "". It is where an install that was set up without a cache of its
    own keeps its packages."""
    components = shared.updater_components
    return _named_by_uv(root, env) if components.site_packages(root / ".venv") else ""


def _named_by_uv(root: Path, env: dict) -> str:
    """What ``uv cache dir`` of the install's uv prints in *env* without
    ``UV_CACHE_DIR``, "" when there is no uv or it cannot be asked (which is said)."""
    uv = find_uv(root)
    if not uv:
        return ""
    plain = {k: v for k, v in env.items()
             if k not in ("UV_CACHE_DIR", "UV_NO_CACHE", "FORCE_COLOR", "CLICOLOR_FORCE")}
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    try:
        done = subprocess.run([uv, "--color", "never", "cache", "dir"], cwd=str(root),
                              env=plain, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=60,
                              **flags)
    except (OSError, subprocess.SubprocessError) as e:
        say(f"uv could not be asked for its cache folder: {e}")
        return ""
    if done.returncode != 0:
        say(f"uv could not name its cache folder: {done.stderr.strip()}")
        return ""
    return done.stdout.strip()


def _held(folder: str, wanted: set) -> set:
    """The names of *wanted* that are folders of an unpacked package in the uv cache at
    *folder*. A part of it that cannot be read is left out, which is said once."""
    found: set = set()
    if not os.path.isdir(folder):
        return found
    unread = None
    try:
        for archive in os.scandir(folder):
            if not (archive.name.startswith("archive-v") and archive.is_dir()):
                continue
            for entry in os.scandir(archive.path):
                try:
                    if entry.is_dir():
                        found.update(wanted.intersection(os.listdir(entry.path)))
                except OSError as e:
                    unread = e
                if found == wanted:
                    return found
    except OSError as e:
        unread = e
    if unread is not None:
        say(f"Not all of the uv cache {folder} could be read: {unread}")
    return found


def _recorded(root, record: dict, key: str) -> str:
    """The folder *record* names under *key*, "" without an absolute one. A folder inside
    the one the record was written in is taken inside *root*, where that install is now."""
    value = record.get(key)
    if not isinstance(value, str) or not os.path.isabs(value):
        return ""
    old = record.get("root")
    if not isinstance(old, str) or not old:
        venv = str(record.get("venv") or "").rstrip("\\/")
        old = os.path.dirname(venv) if os.path.basename(venv) == ".venv" else ""
    if old:
        try:
            rel = os.path.relpath(os.path.abspath(value), os.path.abspath(old))
        except ValueError:   # another drive
            return value
        if rel != os.pardir and not rel.startswith(os.pardir + os.sep):
            return os.path.abspath(os.path.join(str(root), rel))
    return value


def data_folder(root) -> Path:
    """The data folder of the install at *root*. Raises OSError, ValueError or
    LookupError when the file that names it cannot be read."""
    named = os.environ.get("LOCALM_HOME", "").strip()
    if named:
        return Path(os.path.expanduser(named)).absolute()
    cfg, reader = Path(root) / "localm-home.cfg", shared.also("_home_cfg")
    line = reader.read_line(cfg) if reader and cfg.is_file() else ""
    return reader.data_dir(line, root) if reader and line else Path(root) / "home"


def network(root) -> bool:
    """Whether localm may use the network here. Setup always may."""
    mode = os.environ.get("LOCALM_NET_MODE", "").strip().lower()
    if not mode and not in_setup():
        try:
            mode = str(_json(data_folder(root) / "config.json").get("net_mode", "")).lower()
        except (OSError, ValueError, LookupError, disk.Held, disk.Unsafe):
            mode = "off"
    return in_setup() or mode.strip() != "off"
