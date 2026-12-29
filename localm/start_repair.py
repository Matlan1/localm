# SPDX-License-Identifier: AGPL-3.0-or-later
"""The repair of a start that failed over a damaged file or package.

A server start that came up keeps a spare copy of LocaLM's own code under
``<install>/.localm-update/spare`` (:func:`write_spare`). When a later start fails,
:func:`handle` runs :func:`run` from that copy against the install and, when it
changed something, runs the same command again.

The module level imports the standard library only; everything of LocaLM is imported
inside the functions, and :func:`run` imports it from the spare copy."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

#: ``fixed`` or ``asked``: what the process before this one has done for this start.
TRIED_ENV = "LOCALM_START_REPAIRED"
#: What that process replaced, as JSON, for the page of this one.
SAID_ENV = "LOCALM_START_REPAIR_SAID"
_TASK_ENV = "LOCALM_START_REPAIR"
#: Exit status of :func:`run`: something changed, run the command again.
RESTART = 75

_SPARE = (".localm-update", "spare")
_LIST = "update-package.json"
_ROOT_FILES = ("VERSION", "pyproject.toml", "uv.lock", _LIST)
#: The packages the repair itself imports, kept with the spare copy.
_PACKAGES = ("rich", "pygments", "markdown_it", "mdurl")
_STATE = "spare.json"
_RETRY_S = 60.0

_tried: str | None = None
_listening = False

_TEXT = {
    "en": {
        "looking": "The start failed. LocaLM looks for damaged files and packages...",
        "files": "LocaLM replaced damaged files ({names}). The old ones are kept in {folder}.",
        "packages": "LocaLM installed: {names}.",
        "again": "LocaLM starts again.",
        "download": "LocaLM cannot fetch {names} ({why}). It tries again every minute.",
        "no_download": "LocaLM did not fetch {names}: {why}.",
        "waiting": "Another LocaLM is repairing this install. Waiting...",
        "question": "These files differ from version {version}:\n{names}\nThey get the text of this "
                    "version, and the old ones are kept in {folder}. Replace them? [y/N] ",
        "listed": "These files differ from version {version} and were not changed:\n{names}\n"
                  "'localm integrity --repair' replaces them.",
        "no_spare": "There is no spare copy of this version yet, so nothing was repaired. "
                    "'localm integrity --repair' puts the release's files back.",
        "failed": "The repair could not run: {why}",
        "yes": "y",
    },
    "de": {
        "looking": "Der Start ist fehlgeschlagen. LocaLM sucht beschädigte Dateien und Pakete...",
        "files": "LocaLM hat beschädigte Dateien ersetzt ({names}). Die alten liegen in {folder}.",
        "packages": "LocaLM hat installiert: {names}.",
        "again": "LocaLM startet neu.",
        "download": "LocaLM kann {names} nicht laden ({why}). Jede Minute folgt ein neuer Versuch.",
        "no_download": "LocaLM hat {names} nicht geladen: {why}.",
        "waiting": "Ein anderes LocaLM repariert diese Installation. Bitte warten...",
        "question": "Diese Dateien weichen von Version {version} ab:\n{names}\nSie erhalten den Text dieser "
                    "Version, die alten bleiben in {folder}. Ersetzen? [j/N] ",
        "listed": "Diese Dateien weichen von Version {version} ab und wurden nicht geändert:\n{names}\n"
                  "'localm integrity --repair' ersetzt sie.",
        "no_spare": "Von dieser Version gibt es noch keine Ersatzkopie, daher wurde nichts repariert. "
                    "'localm integrity --repair' stellt die Dateien der Version wieder her.",
        "failed": "Die Reparatur konnte nicht laufen: {why}",
        "yes": "j",
    },
    "es": {
        "looking": "El arranque ha fallado. LocaLM busca archivos y paquetes dañados...",
        "files": "LocaLM ha sustituido archivos dañados ({names}). Los anteriores están en {folder}.",
        "packages": "LocaLM ha instalado: {names}.",
        "again": "LocaLM vuelve a arrancar.",
        "download": "LocaLM no puede descargar {names} ({why}). Lo intenta de nuevo cada minuto.",
        "no_download": "LocaLM no ha descargado {names}: {why}.",
        "waiting": "Otro LocaLM está reparando esta instalación. Esperando...",
        "question": "Estos archivos difieren de la versión {version}:\n{names}\nRecibirán el texto de esta "
                    "versión y los anteriores se guardan en {folder}. ¿Sustituirlos? [s/N] ",
        "listed": "Estos archivos difieren de la versión {version} y no se han cambiado:\n{names}\n"
                  "'localm integrity --repair' los sustituye.",
        "no_spare": "Todavía no hay una copia de reserva de esta versión, así que no se ha reparado nada. "
                    "'localm integrity --repair' restaura los archivos de la versión.",
        "failed": "No se ha podido ejecutar la reparación: {why}",
        "yes": "s",
    },
    "fr": {
        "looking": "Le démarrage a échoué. LocaLM recherche les fichiers et paquets endommagés...",
        "files": "LocaLM a remplacé des fichiers endommagés ({names}). Les anciens sont dans {folder}.",
        "packages": "LocaLM a installé : {names}.",
        "again": "LocaLM redémarre.",
        "download": "LocaLM ne peut pas télécharger {names} ({why}). Nouvel essai chaque minute.",
        "no_download": "LocaLM n'a pas téléchargé {names} : {why}.",
        "waiting": "Un autre LocaLM répare cette installation. Veuillez patienter...",
        "question": "Ces fichiers diffèrent de la version {version} :\n{names}\nIls reçoivent le texte de cette "
                    "version, les anciens restent dans {folder}. Les remplacer ? [o/N] ",
        "listed": "Ces fichiers diffèrent de la version {version} et n'ont pas été modifiés :\n{names}\n"
                  "'localm integrity --repair' les remplace.",
        "no_spare": "Il n'y a pas encore de copie de secours de cette version, rien n'a donc été réparé. "
                    "'localm integrity --repair' rétablit les fichiers de la version.",
        "failed": "La réparation n'a pas pu s'exécuter : {why}",
        "yes": "o",
    },
}


def install_root() -> Path:
    return Path(__file__).resolve().parents[1]


def spare_dir(root: Path) -> Path:
    return root.joinpath(*_SPARE)


def _say(text: str) -> None:
    if sys.stderr is not None:
        try:
            print(f"[localm] {text}", file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass


def _text(language: str, key: str, **values) -> str:
    return _TEXT.get(language, _TEXT["en"])[key].format(**values)


def _language(home: Path) -> str:
    """The interface language of the settings in *home*, "en" when they cannot be read."""
    try:
        found = json.loads((home / "config.json").read_text(encoding="utf-8"))["language"]
        return found if found in _TEXT else "en"
    except (OSError, ValueError, LookupError, TypeError):
        return "en"


def listening() -> None:
    """Record that this process's server came up: a later error is no failed start."""
    global _listening
    _listening = True


def started() -> bool:
    return _listening


def take_marker() -> None:
    """Remove the marker of an earlier repair from the environment, so that nothing this
    process starts gets it; :func:`handle` still knows it."""
    global _tried
    found = os.environ.pop(TRIED_ENV, None)
    _tried = found or _tried


def tell_page() -> None:
    """Record as start notes what the process before this one repaired."""
    from localm import startnotes
    try:
        said = json.loads(os.environ.pop(SAID_ENV, "") or "{}")
        if said.get("files"):
            startnotes.note("files_repaired", f"replaced damaged files: {said['files']}",
                            names=said["files"], folder=said["folder"])
        if said.get("packages"):
            startnotes.note("packages_repaired", f"installed packages: {said['packages']}",
                            names=said["packages"])
    except (ValueError, LookupError, AttributeError) as e:
        _say(f"what the repair did cannot be shown on the page: {e}")


# ------------------------------------------------------------------ the spare

def _listed(root: Path) -> dict:
    """``{path: {"size", "sha256"}}`` of the release list in *root*, empty without one."""
    try:
        data = json.loads((root / _LIST).read_text(encoding="utf-8"))
        return data["files"] if isinstance(data["files"], dict) else {}
    except (OSError, ValueError, LookupError, TypeError):
        return {}


def _kept_in_spare(rel: str) -> bool:
    parts = rel.split("/")
    return parts[0] == "scripts" or (parts[0] == "localm" and "static" not in parts
                                     and "vendor" not in parts)


def _modules() -> dict:
    """``{import name: [[package, version], ...]}`` of what is installed now."""
    from importlib import metadata
    out: dict = {}
    for module, packages in metadata.packages_distributions().items():
        for package in packages:
            try:
                out.setdefault(module, []).append([package, metadata.version(package)])
            except metadata.PackageNotFoundError:
                continue
    return out


def _version_of(root: Path) -> str:
    try:
        return (root / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def write_spare(root: Path | None = None) -> bool:
    """Write the spare copy of the release install at *root* (default the running one)
    when it has none of its release list: built beside, then renamed into place.
    Returns whether it wrote. Never raises; a failure is logged."""
    root = root or install_root()
    try:
        files = _listed(root)
        if not files:
            return False
        state = {"version": _version_of(root),
                 "list": hashlib.sha256((root / _LIST).read_bytes()).hexdigest()}
        spare = spare_dir(root)
        try:
            old = json.loads((spare / _STATE).read_text(encoding="utf-8"))
            if (old["version"], old["list"]) == (state["version"], state["list"]):
                return False
        except (OSError, ValueError, LookupError, TypeError):
            pass
        new = spare.with_name(f"spare.new-{os.getpid()}")
        shutil.rmtree(new, ignore_errors=True)
        for rel in [*(r for r in files if _kept_in_spare(r)), *_ROOT_FILES]:
            source = root.joinpath(*rel.split("/"))
            if source.is_file():
                target = new.joinpath(*rel.split("/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        for name in _PACKAGES:
            found = importlib.util.find_spec(name)
            if found is not None and found.submodule_search_locations:
                shutil.copytree(list(found.submodule_search_locations)[0], new / "packages" / name,
                                ignore=shutil.ignore_patterns("__pycache__"))
        state["modules"] = _modules()
        (new / _STATE).write_text(json.dumps(state), encoding="utf-8")
        before = spare.with_name(f"spare.old-{os.getpid()}")
        if spare.exists():
            os.replace(spare, before)
        os.replace(new, spare)
        shutil.rmtree(before, ignore_errors=True)
        return True
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("the spare copy for repairs could not be written: %s", e)
        return False


# ------------------------------------------------------- the failing process

def describe(error: BaseException) -> dict:
    """What :func:`run` needs of *error*: its kind, the module and the name it names,
    and the file it arose in."""
    out = {"type": type(error).__name__, "module": None, "name": None, "file": None}
    if isinstance(error, SyntaxError):
        out["file"] = error.filename
    elif isinstance(error, ImportError):
        out["module"], out["name"] = error.name, getattr(error, "name_from", None)
    elif isinstance(error, AttributeError):
        holder = getattr(error, "obj", None)
        if isinstance(holder, type(sys)):
            out["module"], out["name"] = holder.__name__, error.name
    elif isinstance(error, NameError):
        tb = error.__traceback__
        while tb is not None and tb.tb_next is not None:
            tb = tb.tb_next
        if tb is not None:
            out["name"], out["file"] = error.name, tb.tb_frame.f_code.co_filename
    return out


def _person() -> bool:
    """Whether somebody sits at this process's console and can answer."""
    if os.environ.get("LOCALM_CONSOLE_HIDDEN") or os.environ.get("LOCALM_RESTART_IN_PROGRESS"):
        return False
    try:
        from localm import startnotes
        return startnotes.can_ask() and not startnotes.replayed()
    except Exception:
        return False


def _command_again(env: dict) -> int:
    """Run this command once more, in a new process, and return its exit status."""
    called = Path(sys.argv[0] or "").stem.lower()
    argv = [sys.executable, "-P", "-m", "localm",
            *(["coder"] if called == "localcoder" else []), *sys.argv[1:]]
    if sys.platform != "win32":
        os.execve(sys.executable, argv, env)
    return subprocess.call(argv, env=env)


def run_again(marker: str) -> None:
    """Run this command once more with *marker* in :data:`TRIED_ENV` and end this process
    with its exit status."""
    status = _command_again({**os.environ, marker: "1"})
    _end(status)


def _end(status: int) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (AttributeError, OSError, ValueError):
            pass
    os._exit(status)


def handle(error: BaseException) -> None:
    """A start failed with *error*: repair from the spare copy and, when something
    changed, run the command again and end this process with its exit status. Returns
    otherwise, for the caller to report *error* as before. Never raises for a failure of
    the repair."""
    if not isinstance(error, Exception) or _listening:
        return
    try:
        _handle(error)
    except KeyboardInterrupt:
        _end(130)
    except Exception as e:
        _say(_text("en", "failed", why=f"{type(e).__name__}: {e}"))


def _handle(error: BaseException) -> None:
    take_marker()
    root = install_root()
    if _tried == "asked" or not (root / _LIST).is_file() and not (spare_dir(root) / _LIST).is_file():
        return
    if (root / ".git").exists() or (root / ".localm-update" / "job.json").exists():
        return
    # Another Python than the install's own is not this install's damage.
    if Path(sys.prefix).resolve() != (root / ".venv").resolve():
        return
    spare = spare_dir(root)
    if not (spare / _STATE).is_file() or _version_of(spare) != _version_of(root):
        _say(_text("en", "no_spare"))
        return
    handle_, said = tempfile.mkstemp(prefix="localm-repair-", suffix=".json")
    os.close(handle_)
    task = {"root": str(root), "error": describe(error), "asking": _tried == "fixed",
            "person": _person(), "server": sys.argv[1:2] in (["gui"], ["serve"]), "said": said}
    env = {**os.environ, _TASK_ENV: json.dumps(task),
           "PYTHONPATH": os.pathsep.join([str(spare), str(spare / "packages")])}
    status = subprocess.call(
        [sys.executable, "-P", "-c", "from localm.start_repair import run; raise SystemExit(run())"],
        env=env)
    try:
        text = Path(said).read_text(encoding="utf-8")
        os.unlink(said)
    except OSError:
        text = ""
    if status != RESTART:
        return
    again = {**os.environ, TRIED_ENV: "asked" if _tried == "fixed" else "fixed", SAID_ENV: text}
    try:
        from localm import startnotes
        if not startnotes.typed():
            again[startnotes.NOT_TYPED_ENV] = "1"
    except Exception:
        again["LOCALM_NOT_TYPED"] = "1"
    _end(_command_again(again))


# ------------------------------------------------------ run from the spare copy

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
            json.loads(path.read_text(encoding="utf-8"))
        elif path.suffix == ".toml" or path.name == "uv.lock":
            import tomllib
            tomllib.loads(path.read_text(encoding="utf-8"))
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
        self.aside = self.home / "updates" / "replaced" / time.strftime("%Y%m%d-%H%M%S")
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
        """Keep the install's file *rel*, if it is there, before it is replaced."""
        source = self.root.joinpath(*rel.split("/"))
        if source.is_file():
            target = self.aside.joinpath(*rel.split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    def replace(self, paths: list) -> None:
        """Put the release's content at *paths*: from the spare copy where it has it,
        else from the signed build of this version."""
        from localm import integrity
        manifest, _reason = integrity.statement(self.root)
        planned, rest, failed = [], [], []
        for rel in paths:
            try:
                data = self.spare.joinpath(*rel.split("/")).read_bytes()
            except OSError:
                data = None
            if data is not None and hashlib.sha256(data).hexdigest() == manifest["files"][rel]["sha256"]:
                planned.append((rel, data, False))
            else:
                rest.append(rel)
            self.save(rel)
        if planned:
            self.files += integrity._write_planned(self.root, planned, failed, _say)
        if rest:
            self.download(rest)
        for item in failed:
            _say(f"{item['path']}: {item['reason']}")

    def download(self, paths: list) -> None:
        from localm import integrity
        from localm.bugreport import LocalmError
        from localm.netpolicy import network_mode
        names = ", ".join(paths)
        while True:
            try:
                done = integrity.repair(paths, root=self.root)
                self.files += done["repaired"]
                for item in done["failed"]:
                    _say(f"{item['path']}: {item['reason']}")
                return
            except (LocalmError, integrity.IntegrityError, OSError) as e:
                why = str(getattr(e, "reason", "") or e)
                if network_mode() == "off" or not (self.task["server"] or self.task["person"]):
                    self.say("no_download", names=names, why=why)
                    return
                self.say("download", names=names, why=why)
                time.sleep(_RETRY_S)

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
        return found["differ"], found["missing"]

    def damaged_packages(self) -> None:
        from localm import updater_components, updater_parts
        found = updater_parts.damaged(self.root, updater_components)
        if found["names"]:
            before = _installed_versions(self.root)
            self.locked(lambda: updater_parts._reinstall_deps(
                self.root, runner=None, say=_say, found=found))
            self.packages += _changes(before, _installed_versions(self.root)) or found["names"]

    def missing_package(self) -> None:
        """Install the package of the module the start lacked, when the install had it
        at the last start that came up; the whole set from the lock only when that does
        not bring it."""
        from localm import updater_parts
        module = (self.task["error"].get("module") or "").split(".")[0]
        if self.task["error"].get("type") != "ModuleNotFoundError" or module in ("", "localm"):
            return
        known = json.loads((self.spare / _STATE).read_text(encoding="utf-8"))["modules"].get(module)
        if not known or _importable(self.root, module):
            return
        before = _installed_versions(self.root)
        found = {"packages": [tuple(p) for p in known], "names": [p[0] for p in known],
                 "folders": [], "partial": [], "clear": [], "foreign": []}
        self.locked(lambda: updater_parts._reinstall_deps(self.root, runner=None, say=_say, found=found))
        if not _importable(self.root, module):
            self.locked(lambda: updater_parts._reinstall_deps(self.root, runner=None, say=_say))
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
    task = json.loads(os.environ.pop(_TASK_ENV))
    from localm.update_mechanism import restoring
    os.environ["LOCALM_HOME"] = str(restoring.data_folder(task["root"]))
    repair = _Repair(task)
    repair.say("looking")
    changed = False if task["asking"] else repair.fix()
    if not changed:
        changed = repair.ask()
    repair.report()
    if changed:
        repair.say("again")
    return RESTART if changed else 0
