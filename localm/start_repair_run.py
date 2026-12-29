# SPDX-License-Identifier: AGPL-3.0-or-later
"""The repair itself: what :func:`localm.start_repair.handle` runs from the spare copy
of LocaLM against the install whose start failed. It is started by name in a process of
its own, whose ``localm`` is the spare copy, and is imported nowhere else."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from localm.start_repair import (
    _LIST,
    _RETRY_S,
    _ROOT_FILES,
    _STATE,
    _TASK_ENV,
    _TEXT,
    RESTART,
    _kept_in_spare,
    _language,
    _say,
    _text,
    _version_of,
    spare_dir,
)


def defines(path: Path, name: str) -> bool | None:
    """Whether the module at *path* binds *name* at its top level. None when the file
    cannot be read or parsed."""
    try:
        tree = ast.parse(path.read_bytes())
    except (OSError, ValueError, SyntaxError, RecursionError):
        return None
    todo = list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                return True
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if any((a.asname or a.name.split(".")[0]) == name for a in node.names):
                return True
        for child in ast.walk(node) if isinstance(node, (ast.Assign, ast.AnnAssign)) else ():
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store) and child.id == name:
                return True
        for field in ("body", "orelse", "finalbody", "handlers"):
            todo.extend(getattr(node, field, ()))
    return False


def _parses(path: Path) -> bool:
    """False for a ``.py``, ``.json`` or ``.toml`` file that does not parse."""
    try:
        if path.suffix == ".py":
            ast.parse(path.read_bytes())
        elif path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8-sig"))
        elif path.suffix == ".toml" or path.name == "uv.lock":
            import tomllib
            tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, SyntaxError, RecursionError):
        return False
    return True


def _module_file(root: Path, module: str) -> str:
    """The release path of the module *module* of localm, "" for another module."""
    if module != "localm" and not module.startswith("localm."):
        return ""
    base = module.replace(".", "/")
    return base + ("/__init__.py" if (root / base).is_dir() else ".py")


def broken_files(root: Path, spare: Path, differ: list, missing: list, error: dict) -> list:
    """Those of the differing and missing release files that are themselves broken:
    missing, empty, not parsing, or lacking a name that *error* asks of them and the
    spare copy's file binds."""
    out = list(missing)
    asked: list = []
    if error.get("module") and error.get("name"):
        asked.append((_module_file(root, error["module"]), error["name"]))
    if error.get("file"):
        try:
            rel = Path(error["file"]).resolve().relative_to(root.resolve()).as_posix()
        except (ValueError, OSError):
            rel = ""
        if error.get("name"):
            asked.append((rel, error["name"]))
    for rel in differ:
        path = root.joinpath(*rel.split("/"))
        try:
            empty = path.stat().st_size == 0
        except OSError:
            empty = False
        if empty or not _parses(path):
            out.append(rel)
            continue
        for wanted, name in asked:
            if wanted == rel and defines(path, name) is False \
                    and defines(spare.joinpath(*rel.split("/")), name):
                out.append(rel)
                break
    return list(dict.fromkeys(out))


def _can_stop_a_start(rel: str) -> bool:
    """Whether the release file *rel* is one a start loads; the pages, documents and
    launchers are not."""
    return _kept_in_spare(rel) or rel in _ROOT_FILES


def _installed_versions(root: Path) -> dict:
    """``{package: version}`` from the folder names of the install's venv."""
    out: dict = {}
    venv = root / ".venv"
    for site in [venv / "Lib" / "site-packages", *venv.glob("lib/python3*/site-packages")]:
        for info in site.glob("*.dist-info"):
            name, _, version = info.name[:-len(".dist-info")].rpartition("-")
            out[name.lower().replace("_", "-")] = version
    return out


def _changes(before: dict, after: dict) -> list:
    """``["name old -> new", ...]`` of what differs between two :func:`_installed_versions`."""
    return [f"{name} {before.get(name, '-')} -> {after[name]}"
            for name in sorted(after) if before.get(name) != after[name]]


def _offline(urls) -> bool:
    """Whether one of *urls* cannot be reached at all; a server that answers with an
    error can be."""
    import urllib.error
    import urllib.request

    from localm.http_ssl import verified_urlopen
    for url in urls:
        if not url:
            continue
        try:
            with verified_urlopen(urllib.request.Request(url, method="HEAD",
                                                         headers={"User-Agent": "localm"}), timeout=10):
                pass
        except urllib.error.HTTPError:
            continue
        except (OSError, ValueError):
            return True
    return False


@contextlib.contextmanager
def _one_at_a_time(path: Path, waiting):
    """Hold the lock file *path* while the body runs, after ``waiting()`` and a wait when
    another repair holds it. The lock ends with the process."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        told = False
        while True:
            try:
                if sys.platform == "win32":
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if not told:
                    told = True
                    waiting()
                time.sleep(2)
        yield
    finally:
        os.close(fd)


def _importable(root: Path, module: str) -> bool:
    venv = root / ".venv"
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", _TASK_ENV)}
    return subprocess.run([str(python), "-I", "-c", f"import {module}"], env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, check=False).returncode == 0


class _Repair:
    """One run from the spare copy against the install named in *task*."""

    def __init__(self, task: dict) -> None:
        self.root = Path(task["root"])
        self.spare = spare_dir(self.root)
        self.task = task
        from localm.config import home_dir
        self.home = home_dir()
        self.language = _language(self.home)
        self.aside = (self.home / "updates" / "replaced"
                      / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}")
        self.files: list = []
        self.packages: list = []

    def say(self, key: str, **values) -> None:
        _say(_text(self.language, key, **values))

    def locked(self, work):
        """``work()`` under the repair's lock, waiting while another holds it."""
        from localm import updater
        from localm.bugreport import LocalmError
        told = False
        while True:
            try:
                with updater._apply_lock("repair"):
                    return work()
            except LocalmError as e:
                if "already being applied" not in str(e.summary):
                    raise
                if not told:
                    told = True
                    self.say("waiting")
                time.sleep(2)

    def save(self, rel: str) -> None:
        """Keep the install's file *rel*, if it is there, before it is replaced. A copy
        already kept is left as it is."""
        source = self.root.joinpath(*rel.split("/"))
        target = self.aside.joinpath(*rel.split("/"))
        if source.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    def replace(self, paths: list) -> None:
        """Put the release's content at *paths*: from the spare copy where it has it,
        else from the signed build of this version."""
        from localm import integrity
        rest, failed = [], []

        def from_the_spare() -> None:
            # An update or a rollback holds the same lock while it changes the files.
            manifest, _reason = integrity.statement(self.root)
            if manifest is None or manifest["version"] != _version_of(self.spare):
                return
            planned = []
            for rel in paths:
                try:
                    data = self.spare.joinpath(*rel.split("/")).read_bytes()
                except OSError:
                    data = None
                stated = manifest["files"].get(rel, {}).get("sha256")
                self.save(rel)
                if data is not None and hashlib.sha256(data).hexdigest() == stated:
                    planned.append((rel, data, False))
                else:
                    rest.append(rel)
            if planned:
                self.files += integrity._write_planned(self.root, planned, failed, _say)

        self.locked(from_the_spare)
        if rest:
            self.download(rest)
        for item in failed:
            _say(f"{item['path']}: {item['reason']}")

    def fetching(self, names: str, urls, work):
        """``work()``, which fetches *names*. It is tried again every minute while one of
        ``urls()`` cannot be reached, for a server start or with a person at the console
        and unless the network setting is off; any other failure is raised."""
        from localm.netpolicy import network_mode
        while True:
            try:
                return work()
            except Exception as e:
                waits = self.task["server"] or self.task["person"]
                if network_mode() == "off" or not waits or not _offline(urls()):
                    raise
                self.say("download", names=names, why=str(getattr(e, "reason", "") or e))
                time.sleep(_RETRY_S)

    def not_fetched(self, names: str, error: BaseException) -> None:
        self.say("no_download", names=names, why=str(getattr(error, "reason", "") or error))

    def download(self, paths: list) -> None:
        from localm import integrity, updater
        from localm.bugreport import LocalmError
        names = ", ".join(paths)
        try:
            done = self.fetching(names, lambda: [updater.endpoint()[0]],
                                 lambda: integrity.repair(paths, root=self.root))
        except (LocalmError, integrity.IntegrityError, OSError) as e:
            self.not_fetched(names, e)
            return
        self.files += done["repaired"]
        for item in done["failed"]:
            _say(f"{item['path']}: {item['reason']}")

    def reinstall(self, names: str, **which) -> bool:
        """``updater_parts._reinstall_deps`` of *which* under the update's lock, waiting
        for the connection as a download does; refused before anything is fetched when the
        network setting is off. Returns whether it ran."""
        from localm import pyinstall, updater, updater_parts
        from localm.bugreport import LocalmError
        try:
            updater._require_deps_source(self.root)
            self.fetching(names, lambda: pyinstall.PYPI_URLS, lambda: self.locked(
                lambda: updater_parts._reinstall_deps(self.root, runner=None, say=_say, **which)))
        except (LocalmError, OSError) as e:
            self.not_fetched(names, e)
            return False
        return True

    def differing(self) -> tuple:
        """``(differ, missing)`` of the release files; a list that cannot be read is
        first put back from the spare copy."""
        from localm import integrity
        if integrity.statement(self.root)[0] is None:
            spare_list = self.spare / _LIST
            if integrity.statement(self.spare)[0] is None:
                return [], []
            self.save(_LIST)
            shutil.copyfile(spare_list, self.root / _LIST)
            self.files.append(_LIST)
        found = integrity.check(self.root, write_record=False)
        return ([rel for rel in found["differ"] if _can_stop_a_start(rel)],
                [rel for rel in found["missing"] if _can_stop_a_start(rel)])

    def damaged_packages(self) -> None:
        from localm import updater_components, updater_parts
        found = updater_parts.damaged(self.root, updater_components)
        if found["names"]:
            before = _installed_versions(self.root)
            if self.reinstall(", ".join(found["names"]), found=found):
                self.packages += _changes(before, _installed_versions(self.root)) or found["names"]

    def missing_package(self) -> None:
        """Install the package of the module the start lacked, when the install had it
        at the last start that came up; the whole set from the lock only when that does
        not bring it."""
        module = (self.task["error"].get("module") or "").split(".")[0]
        if self.task["error"].get("type") != "ModuleNotFoundError" or module in ("", "localm"):
            return
        try:
            known = json.loads((self.spare / _STATE).read_text(encoding="utf-8"))["modules"].get(module)
        except (OSError, ValueError, LookupError, AttributeError, RecursionError) as e:
            self.say("failed", why=f"{type(e).__name__}: {e}")
            return
        if not known or _importable(self.root, module):
            return
        before = _installed_versions(self.root)
        found = {"packages": [tuple(p) for p in known], "names": [p[0] for p in known],
                 "folders": [], "partial": [], "clear": [], "foreign": []}
        names = ", ".join(found["names"])
        if self.reinstall(names, found=found) and not _importable(self.root, module):
            self.reinstall(names)
        self.packages += _changes(before, _installed_versions(self.root))

    def fix(self) -> bool:
        differ, missing = self.differing()
        broken = broken_files(self.root, self.spare, differ, missing, self.task["error"])
        first = [rel for rel in broken if rel.startswith("scripts/")]
        if first:
            self.replace(first)
        for step in (self.damaged_packages, None, self.missing_package):
            try:
                if step is None:
                    self.replace([rel for rel in broken if rel not in first])
                else:
                    step()
            except Exception as e:
                self.say("failed", why=f"{type(e).__name__}: {e}")
        return bool(self.files or self.packages)

    def ask(self) -> bool:
        """The files that differ without being broken: replaced on a yes from a person
        at the console, else listed."""
        from localm import integrity
        differ, missing = self.differing()
        others = differ + missing
        if not others:
            return False
        version = (integrity.statement(self.root)[0] or {}).get("version", "")
        names = "\n".join(f"  {rel}" for rel in others)
        if self.task["person"]:
            sys.stderr.write("[localm] " + _text(self.language, "question", version=version,
                                                 names=names, folder=self.aside))
            sys.stderr.flush()
            answer = sys.stdin.readline().strip().lower()
            if answer[:1] == _TEXT[self.language]["yes"]:
                self.replace(others)
                return bool(self.files)
            return False
        self.say("listed", version=version, names=names)
        return False

    def report(self) -> None:
        said = {}
        if self.files:
            said.update(files=", ".join(self.files), folder=str(self.aside))
            self.say("files", names=said["files"], folder=self.aside)
        if self.packages:
            said["packages"] = ", ".join(self.packages)
            self.say("packages", names=said["packages"])
        Path(self.task["said"]).write_text(json.dumps(said), encoding="utf-8")


def run() -> int:
    """Repair the install named in the task of the environment; :data:`RESTART` when
    something changed."""
    try:
        task = json.loads(os.environ.pop(_TASK_ENV))
    except (ValueError, LookupError, RecursionError) as e:
        _say(_text("en", "failed", why=f"{type(e).__name__}: {e}"))
        return 1
    from localm.update_mechanism import restoring
    os.environ["LOCALM_HOME"] = str(restoring.data_folder(task["root"]))
    repair = _Repair(task)
    lock = repair.root / ".localm-update" / "start-repair.lock"
    with _one_at_a_time(lock, lambda: repair.say("waiting")):
        repair.say("looking")
        changed = False if task["asking"] else repair.fix()
        if not changed:
            changed = repair.ask()
    repair.report()
    if changed:
        repair.say("again")
    return RESTART if changed else 0
