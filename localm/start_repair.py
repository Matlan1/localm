# SPDX-License-Identifier: AGPL-3.0-or-later
"""The repair of a start that failed over a damaged file or package.

A server start that came up keeps a spare copy of LocaLM's own code under
``<install>/.localm-update/spare`` (:func:`write_spare`). When a later start fails,
:func:`handle` runs :mod:`localm.start_repair_run` from that copy against the install
and, when it changed something, runs the same command again.

Everything here runs in the process whose start failed and imports the standard library
only, plus :mod:`localm.startnotes` inside its functions."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import signal
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

#: ``fixed`` or ``asked``: what the process before this one has done for this start.
TRIED_ENV = "LOCALM_START_REPAIRED"
#: What that process replaced, as JSON, for the page of this one.
SAID_ENV = "LOCALM_START_REPAIR_SAID"
#: Set in the process that runs a command again after its update was rolled back.
ROLLED_BACK_ENV = "LOCALM_START_AFTER_ROLLBACK"
_TASK_ENV = "LOCALM_START_REPAIR"
#: Exit status of the repair: something changed, run the command again.
RESTART = 75

_SPARE = (".localm-update", "spare")
_LIST = "update-package.json"
_ROOT_FILES = ("VERSION", "pyproject.toml", "uv.lock", _LIST)
#: The packages the repair itself imports, kept with the spare copy.
_PACKAGES = ("rich", "pygments", "markdown_it", "mdurl")
_STATE = "spare.json"
_RETRY_S = 60.0

_tried: str | None = None
_said = ""
_rolled_back = False
_listening = False
#: The variables of LocaLM this process was started with, less those of this module and the
#: record of the restart it came from, which this process deletes once its server is armed.
_given: dict | None = None
_RESTART_RECORD_ENV = "LOCALM_RESTART_RECORD"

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
        "waiting": "Ein anderes LocaLM repariert diese Installation. LocaLM wartet.",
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
        "waiting": "Un autre LocaLM répare cette installation. LocaLM attend.",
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
    except (OSError, ValueError, LookupError, TypeError, RecursionError):
        return "en"


def _home(root: Path) -> Path:
    """The data folder of the install at *root*, ``<root>/home`` when it cannot be found."""
    named = os.environ.get("LOCALM_HOME", "").strip()
    if named:
        return Path(named).expanduser()
    try:
        from localm.update_mechanism import restoring
        return restoring.data_folder(root)
    except Exception:
        return root / "home"


def listening() -> None:
    """Record that this process's server came up: a later error is no failed start."""
    global _listening
    _listening = True


def started() -> bool:
    return _listening


def take_marker() -> None:
    """Remove what the process before this one left in the environment for this one, so
    that nothing this process starts gets it; :func:`handle`, :func:`tell_page` and
    :func:`after_rollback` still know it."""
    global _tried, _said, _rolled_back, _given
    _tried = os.environ.pop(TRIED_ENV, None) or _tried
    _said = os.environ.pop(SAID_ENV, None) or _said
    _rolled_back = bool(os.environ.pop(ROLLED_BACK_ENV, None)) or _rolled_back
    if _given is None:
        _given = {name: value for name, value in os.environ.items()
                  if name.startswith("LOCALM_") and name != _RESTART_RECORD_ENV}


def after_rollback() -> bool:
    """Whether this process is the second run of a command whose update was rolled back."""
    take_marker()
    return _rolled_back


def hook() -> None:
    """Give a process that is a command of LocaLM the repair for an error nothing
    catches."""
    called = Path(sys.argv[0] if sys.argv and sys.argv[0] else ".")
    name = called.name.lower()
    if not (name.startswith(("localm", "localcoder")) or name == "-m"
            or name == "__main__.py" and called.parent.name == "localm"):
        return

    def after_error(kind, value, trace, before=sys.excepthook):
        before(kind, value, trace)
        handle(value)

    sys.excepthook = after_error


def tell_page() -> None:
    """Record as start notes what the process before this one repaired."""
    from localm import startnotes
    global _said
    take_marker()
    try:
        said, _said = json.loads(_said or "{}"), ""
        if said.get("files"):
            startnotes.note("files_repaired", f"replaced damaged files: {said['files']}",
                            names=said["files"], folder=said["folder"])
        if said.get("packages"):
            startnotes.note("packages_repaired", f"installed packages: {said['packages']}",
                            names=said["packages"])
    except (ValueError, LookupError, AttributeError, RecursionError) as e:
        _say(f"what the repair did cannot be shown on the page: {e}")


# ------------------------------------------------------------------ the spare

def _listed(root: Path) -> dict:
    """``{path: {"size", "sha256"}}`` of the release list in *root*, empty without one."""
    try:
        data = json.loads((root / _LIST).read_text(encoding="utf-8"))
        return data["files"] if isinstance(data["files"], dict) else {}
    except (OSError, ValueError, LookupError, TypeError, RecursionError):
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


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources(root: Path, spare: Path, files: dict) -> dict:
    """``{path: (file to copy, its sha256)}`` for a spare copy of *root*: the install's
    file, or the one the spare *spare* already holds where only that one has the release's
    content."""
    out: dict = {}
    for rel in [*(r for r in files if _kept_in_spare(r)), *_ROOT_FILES]:
        source = root.joinpath(*rel.split("/"))
        stated = (files.get(rel) or {}).get("sha256")
        digest = _sha(source) if source.is_file() else None
        if stated and digest != stated:
            prior = spare.joinpath(*rel.split("/"))
            if prior.is_file() and _sha(prior) == stated:
                source, digest = prior, stated
        if digest is not None:
            out[rel] = (source, digest)
    return out


def write_spare(root: Path | None = None) -> bool:
    """Write the spare copy of the release install at *root* (default the running one)
    when it has none, or one that differs from what it would write now: built beside, then
    renamed into place. Returns whether it wrote. Never raises; a failure is logged."""
    root = root or install_root()
    try:
        files = _listed(root)
        if not files:
            return False
        spare = spare_dir(root)
        sources = _sources(root, spare, files)
        state = {"version": _version_of(root), "files": {r: d for r, (_s, d) in sources.items()},
                 "modules": _modules()}
        try:
            if json.loads((spare / _STATE).read_text(encoding="utf-8")) == state:
                return False
        except (OSError, ValueError):
            pass
        new = spare.with_name(f"spare.new-{os.getpid()}")
        shutil.rmtree(new, ignore_errors=True)
        for rel, (source, _digest) in sources.items():
            target = new.joinpath(*rel.split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        for name in _PACKAGES:
            found = importlib.util.find_spec(name)
            if found is not None and found.submodule_search_locations:
                shutil.copytree(list(found.submodule_search_locations)[0], new / "packages" / name,
                                ignore=shutil.ignore_patterns("__pycache__"))
        (new / _STATE).write_text(json.dumps(state), encoding="utf-8")
        before = spare.with_name(f"spare.old-{os.getpid()}")
        if spare.exists():
            os.replace(spare, before)
        os.replace(new, spare)
        shutil.rmtree(before, ignore_errors=True)
        return True
    except Exception as e:
        logging.getLogger("localm").warning("the spare copy for repairs could not be written: %s", e)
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
        if isinstance(holder, types.ModuleType):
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
    """Run this command once more, in a new process with *env* and what this process was
    started with and has taken out of its environment since (the model to load again after
    a restart, for one), and return its exit status."""
    env = {**(_given or {}), **env}
    called = Path(sys.argv[0] or "").stem.lower()
    argv = [sys.executable, "-P", "-m", "localm",
            *(["coder"] if called == "localcoder" else []), *sys.argv[1:]]
    if sys.platform != "win32":
        if env.get(_RESTART_RECORD_ENV):
            # Held back until the next process has its handlers (localm.restart_record).
            signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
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
        _say(_text(_language(_home(install_root())), "failed", why=f"{type(e).__name__}: {e}"))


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
        _say(_text(_language(_home(root)), "no_spare"))
        return
    _say(f"{type(error).__name__}: {error}")
    handle_, said = tempfile.mkstemp(prefix="localm-repair-", suffix=".json")
    os.close(handle_)
    task = {"root": str(root), "error": describe(error), "asking": _tried == "fixed",
            "person": _person(), "server": sys.argv[1:2] in (["gui"], ["serve"]), "said": said}
    env = {**os.environ, _TASK_ENV: json.dumps(task),
           "PYTHONPATH": os.pathsep.join([str(spare), str(spare / "packages")])}
    status = subprocess.call(
        [sys.executable, "-P", "-c",
         "from localm.start_repair_run import run; raise SystemExit(run())"],
        env=env)
    try:
        text = Path(said).read_text(encoding="utf-8")
        os.unlink(said)
    except OSError:
        text = ""
    if status != RESTART:
        if status:
            _say(_text(_language(_home(root)), "failed", why=f"exit status {status}"))
        return
    again = {**os.environ, TRIED_ENV: "asked" if _tried == "fixed" else "fixed", SAID_ENV: text}
    try:
        from localm import startnotes
        if not startnotes.typed():
            again[startnotes.NOT_TYPED_ENV] = "1"
    except Exception:
        again["LOCALM_NOT_TYPED"] = "1"
    _end(_command_again(again))
