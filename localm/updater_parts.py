# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which version each part of an install is at, and the repair that brings every
part to the installed localm version.

The parts are the code (``VERSION``), the install record of localm in the venv
(its ``localm-<version>.dist-info``) and the dependencies the code declares,
the native llama.cpp runtime (against the build this version pins for the
installed backend, ``updater_runtime.plan``) and the provisioned components
(against this version's pins, ``updater_components.plan``). :func:`installed_parts`
reports them; :func:`repair` reinstalls the dependencies when they disagree and
records the runtime and component updates this version needs, carried out now
or, in a server, during its restart.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

REPAIR_SNAPSHOT = "repair-venv"
#: The folder in the data folder's updates folder of the copy of uv a repair runs.
REPAIR_UV = "repair-uv"
#: The file there with what a repair has to say after the restart (:func:`_last_steps`).
REPAIR_STATUS = "repair-status.json"
#: In the copy of the venv: what a repair took away before it installed a package again.
_CLEARED = "cleared"
# Which localm versions run on which install record because an update kept the
# dependencies and so did not rewrite it: {version: record version}.
KEPT_RECORD_FILE = "kept-install-record.json"


def _norm_version(v: Optional[str]) -> Optional[str]:
    if not v:
        return v
    try:
        from packaging.version import Version
        return str(Version(v))
    except Exception:
        return v.strip()


def _kept_records() -> dict:
    from localm import updater
    try:
        data = json.loads((updater._updates_dir(create=False) / KEPT_RECORD_FILE)
                          .read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def note_kept_record(root, previous: Optional[str], version: str) -> None:
    """Record that *version* runs on the install record in the venv of the install
    at *root* because an update from *previous* kept the dependencies and did not
    rewrite it (:func:`installed_parts` does not count that pair as a problem).
    Nothing is recorded when the record was already not *previous*'s (a real
    mismatch stays visible). A failure is logged."""
    from localm import updater, updater_components as uc
    site = uc.site_packages(Path(root) / ".venv")
    record = (uc.dists(site).get("localm") or {}).get("version") if site else None
    if record is None:
        return
    data = _kept_records()
    if _norm_version(record) != _norm_version(previous) and data.get(previous) != record:
        return
    data[str(version)] = record
    try:
        updater._write_json_atomic(updater._updates_dir() / KEPT_RECORD_FILE, data)
    except OSError as e:
        updater._apply_warn("could not record the kept install record: %s", e)


def _deps_extras() -> list:
    """The extras the dependency step installs (``_apply_update.DEPS_EXTRAS``)."""
    from localm import _apply_update as au
    return list(au.DEPS_EXTRAS)


def _editable_here(site: Path, root: Path) -> bool:
    """True when localm's install record in *site* is an editable install of
    *root* (its ``direct_url.json`` names *root* with ``editable`` true).
    False when there is no such record or it cannot be read."""
    import json
    from urllib.parse import unquote, urlparse
    from urllib.request import url2pathname
    for info in site.glob("localm-*.dist-info"):
        try:
            data = json.loads((info / "direct_url.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        if not (isinstance(data, dict) and isinstance(data.get("dir_info"), dict)
                and data["dir_info"].get("editable") is True):
            continue
        url = urlparse(str(data.get("url", "")))
        if url.scheme != "file":
            continue
        try:
            here = Path(url2pathname(unquote(url.netloc + url.path))).resolve()
            if here == Path(root).resolve():
                return True
        except (OSError, ValueError):
            continue
    return False


def _venv_dir(root: Path) -> Path:
    """The venv of the install at *root*: ``<root>/.venv``, or, inside the localm
    container image (``updater.in_container_image``) for the running install
    when that folder does not exist, the venv this process runs from
    (``sys.prefix``)."""
    import sys

    from localm import updater
    venv = root / ".venv"
    if (updater.in_container_image() and not venv.exists()
            and root.resolve() == updater.repo_root().resolve()):
        return Path(sys.prefix)
    return venv


def _deps(root: Path) -> dict:
    """The venv half: ``{"venv", "record", "editable_here", "problems"}``.
    ``venv`` is whether the install has a venv, ``record`` the version of
    localm's install record in it (None when there is none), ``editable_here``
    whether that record is an editable install of *root*
    (:func:`_editable_here`), ``problems`` each dependency the venv does not
    satisfy, of the declared ones and of the extras the dependency step
    installs. The venv is :func:`_venv_dir`."""
    from localm import updater, updater_components as uc
    site = uc.site_packages(_venv_dir(root))
    if site is None:
        return {"venv": False, "record": None, "editable_here": False, "problems": []}
    installed = uc.dists(site)
    record = (installed.get("localm") or {}).get("version")
    data = updater._read_toml(root / "pyproject.toml")
    proj = data.get("project", {}) if isinstance(data, dict) else {}
    reqs = [str(r) for r in proj.get("dependencies", []) or []]
    extras = proj.get("optional-dependencies", {}) or {}
    for extra in _deps_extras():
        reqs += [str(r) for r in extras.get(extra, []) or []
                 if not str(r).startswith("localm")]
    return {"venv": True, "record": record, "editable_here": _editable_here(site, root),
            "problems": uc.unsatisfied(reqs, installed)}


_LOOK = threading.Lock()
_FOUND: dict = {}


def damaged(root: Path, uc, *, kept: bool = False) -> dict:
    """The packages in the venv of *root* that are only partly there, by setup's rule
    (``scripts/setup_failure.py``, names and sizes only, run as a process of its own: beside
    a busy thread of this one it takes minutes): ``packages`` to fetch again, each
    ``(name, version)``, ``partial`` those of them with a readable list of files, ``clear`` what
    is taken away first (paths in site-packages: a list that says nothing, the leftover folder
    of a package that is there whole), ``names`` all of these, ``foreign`` the user's own, which
    are left alone. *uc* is the module ``updater_components``. *kept*: the answer of an earlier
    call will do, until a repair."""
    from localm.update_mechanism import steps_packages
    with _LOOK:
        if kept and root in _FOUND:
            return _FOUND[root]
        out: dict = {k: [] for k in ("packages", "folders", "partial", "clear", "names", "foreign")}
        script, site = root / "scripts" / "setup_failure.py", uc.site_packages(root / ".venv")
        if site is not None and script.is_file():
            done = subprocess.run([sys.executable, "-I", "-S", "-X", "utf8", str(script), "packages",
                                   "--site", str(site)],
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
            if done.returncode:
                raise OSError(done.stderr.strip().rpartition("\n")[2])
            found = [line.split("\t") for line in done.stdout.splitlines()]
            locked = steps_packages._locked(root)
            real = {name: folder for folder, name, _v, _s in sorted(
                found, key=lambda f: (f[3] == "whole", (uc._canon(f[1]), f[2]) in locked))}
            for folder, name, version, state in found:
                info = site / folder
                if not name or state == "whole":
                    continue
                source = (locked.get((uc._canon(name), version)) or {}).get("source") or {}
                known = (uc._canon(name) in {n for n, _v in locked} or name.startswith("rocm")
                         or steps_packages._TORCH_BUILD.search(f"=={version}"))
                by_hand = (info / "direct_url.json").exists() and not source.get("url")
                if name != "localm" and (by_hand or not known):
                    out["foreign"].append(name)
                    continue
                out["names"].append(name)
                if real[name] != folder:
                    out["clear"].append(folder)
                    continue
                out["packages"].append((name, version))
                out["folders"].append(folder)
                if state == "partial":
                    out["partial"].append((name, version))
                elif state == "no-record" and (info / "RECORD").exists():
                    out["clear"].append(f"{folder}/RECORD")
        _FOUND[root] = out
        return out


def _few(names: list) -> str:
    return ", ".join(names[:5]) + (f" (and {len(names) - 5} more)" if len(names) > 5 else "")


def venv_part(root: Path, app: str) -> dict:
    """The venv of the install at *root* against localm *app* (see
    :func:`installed_parts`): ``{"install_record", "install_record_matches",
    "install_record_problem", "deps_problems", "problems"}``, ``problems`` one
    user-facing line each. Nothing for a pip install. Never raises."""
    from localm import updater
    problems: list = []
    record, record_matches, deps_problems = None, None, []
    record_problem = False
    if not updater.is_site_packages_install(root):
        d = {"venv": False}
        try:
            d = _deps(root)
            record, deps_problems = d["record"], d["problems"]
        except Exception as e:
            problems.append(f"could not read the venv's packages: {e}")
        if d.get("venv") and record is None:
            record_matches, record_problem = False, True
            problems.append("the venv has no install record of localm, so localm is not "
                            "installed in it")
        elif record is not None:
            record_matches = _norm_version(record) == _norm_version(app)
            record_problem = not record_matches and _kept_records().get(app) != record
            if (record_problem and (root / ".git").exists() and d.get("editable_here")
                    and not deps_problems):
                record_problem = False
            if record_problem:
                problems.append(f"the venv's install record is localm {record}, but localm "
                                f"{app} is installed")
        if deps_problems:
            problems.append("the venv does not have the dependencies localm "
                            f"{app} needs: " + _few(deps_problems))
    return {"install_record": record, "install_record_matches": record_matches,
            "install_record_problem": record_problem, "deps_problems": deps_problems,
            "problems": problems}


def installed_parts(root=None, *, files: str = "") -> dict:
    """What each part of the install at *root* (default the running one) is
    at, against this localm version. Read-only, never raises.

    Returns ``{"app", "install_record", "install_record_matches",
    "install_record_problem", "deps_problems", "runtime", "components", "problems", "consistent",
    "last_steps", "runtime_to_update", "damaged"}``:
    ``app`` the code's version, ``install_record`` the venv's localm record
    version (None when there is none to compare: no venv, or a pip install;
    a git clone with a venv is compared like any install) and whether it is
    ``app`` (False also when the venv has
    no record at all). A record of another version is a problem
    (``install_record_problem``) unless an update that kept the dependencies
    left it (:func:`note_kept_record`), or *root* is a git clone (``.git``
    present) whose record is an editable install of *root* and whose
    dependencies are all satisfied,
    ``deps_problems`` each dependency the venv does not satisfy (a problem),
    ``runtime``
    ``{"backend", "current", "target", "matches"}`` (``matches`` None when it
    cannot be told), ``components`` ``[{"name", "label", "current",
    "target", "matches"}]`` for every installed component the shallow plan can
    compare, and ``problems`` one user-facing line per part that disagrees.
    ``consistent`` is True when ``problems`` is empty. ``last_steps`` holds
    the runtime and component update results of the last day for this version
    (:func:`_last_steps`). ``runtime_to_update`` is ``{"backend", "build"}`` of a runtime
    that an update kept because its graphics card was away, once a card for it is there,
    with ``"driver": True`` when that card had no driver, else None. ``damaged`` is what
    :func:`damaged` found, a problem too, or None when it was not asked: *files* is "" for
    not asked, "now" for asked, "kept" for the answer of an earlier call if there is one and
    "known" for that answer only; a look that failed is no problem of the install and stands
    in ``damaged`` as ``failed``."""
    from localm import _version, updater, updater_components as uc
    root = Path(root) if root else updater.repo_root()
    app = _version.read_version()
    venv = venv_part(root, app)
    record, record_matches = venv["install_record"], venv["install_record_matches"]
    record_problem, deps_problems = venv["install_record_problem"], venv["deps_problems"]
    problems: list = list(venv["problems"])
    broken = None
    if files and (files != "known" or root in _FOUND) and not updater.is_site_packages_install(root):
        try:
            broken = damaged(root, uc, kept=files != "now")
            if broken["names"]:
                problems.append("files of these packages are missing: " + _few(broken["names"]))
        except Exception as e:
            logging.getLogger("localm").warning("could not look for damaged packages: %s", e)
            broken = {"names": [], "foreign": [], "failed": str(e)}
    runtime: dict = {"backend": None, "current": None, "target": None, "matches": None}
    to_update = None
    try:
        from localm import updater_runtime
        p = updater_runtime.plan(root, root)
        to_update = {"backend": p["backend"], "build": p["current"]} if p.get("card_back") else None
        if to_update and p["card_back"] == updater_runtime.NO_DRIVER:
            to_update["driver"] = True
        runtime.update(backend=p.get("backend"), current=p.get("current"),
                       target=p.get("target"))
        if p.get("current") is not None and p.get("target"):
            runtime["matches"] = not p.get("reprovision")
            if p.get("reprovision"):
                problems.append(f"the {p.get('backend')} runtime is {p.get('current')}, but "
                                f"localm {app} uses {p.get('target')}")
    except Exception as e:
        problems.append(f"could not compare the native runtime with this version: {e}")
    components = []
    try:
        for p in uc.plan(root, root, deep=False):
            if not p.get("installed") or p.get("check"):
                continue
            components.append({"name": p["name"], "label": p["label"], "current": p["current"],
                               "target": p["target"], "matches": not p["update"]})
            if p["update"]:
                problems.append(f"the {p['label']} is {p['current']}, but localm {app} "
                                f"pins {p['target']}")
    except Exception as e:
        problems.append(f"could not compare the components with this version: {e}")
    return {"app": app, "install_record": record, "install_record_matches": record_matches,
            "install_record_problem": record_problem,
            "deps_problems": deps_problems, "last_steps": _last_steps(app, root),
            "runtime": runtime, "components": components, "problems": problems,
            "runtime_to_update": to_update, "damaged": broken, "consistent": not problems}


# Seconds a runtime or component update result stays in :func:`installed_parts`.
LAST_STEPS_S = 24 * 3600.0


def _same_root(a, b) -> bool:
    try:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except (OSError, ValueError, TypeError):
        return False


def _last_steps(version: Optional[str], root=None) -> list:
    """The results of the update carried out by the program a build ships
    (``updater.last_result``), the runtime and component updates of the last
    :data:`LAST_STEPS_S` seconds: ``[{"part", "state", "note", "at"}]``. A result
    recorded under another localm version than *version*, or naming another install
    than *root* (a data folder two installs share), is left out; one that names no
    version or no install (written by an older build) is kept. A note both parts
    recorded (a rollback) is listed once; the one about a runtime kept while its card was
    away goes with that runtime."""
    import time
    out = []
    try:
        from localm import updater, updater_components, updater_runtime
        update = updater.last_result()
        if update:
            kept = updater_runtime.kept_runtime(updater_runtime.runtime_lib(root or updater.repo_root()))
            away = bool(kept) and kept["why"] in updater_runtime.AWAY
            notes = [n for n in map(str, update.get("notes") or ()) if away or not any(
                w in n for w in updater_runtime.AWAY)]
            update = dict(update, note="\n".join([str(update.get("note") or ""),
                                                 *notes]).strip())
        for part, st in (("update", update),
                         ("runtime", updater_runtime.last_status()),
                         ("components", updater_components.last_status()),
                         ("repair", updater_components._read_json(
                             updater._updates_dir(create=False) / REPAIR_STATUS))):
            if not st or not st.get("note"):
                continue
            if st.get("version") and _norm_version(st["version"]) != _norm_version(version):
                continue
            if root is not None and st.get("root") and not _same_root(st["root"], root):
                continue
            try:
                at = float(st.get("at") or 0)
            except (TypeError, ValueError):
                continue
            if time.time() - at < LAST_STEPS_S and st["note"] not in [s["note"] for s in out]:
                out.append({"part": part, "state": st.get("state"), "note": st["note"],
                            "at": at})
    except Exception:
        return out
    return out


def _move_loaded_aside(root: Path, cmd: list, env: dict, say: Callable, uc) -> list:
    """Move the native files of the packages ``uv`` would replace or remove, as a dry run
    of *cmd* run in *env* names them, out of the venv of *root* with *uc*, the module
    ``updater_components`` (``move_replaced_aside``). Returns the journal. A dry run that fails or cannot be read
    is said through *say* and moves nothing. Raises OSError when a file cannot be moved."""
    if os.name != "nt":
        return []
    from localm.update_mechanism import packages
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW}
    try:
        done = subprocess.run([*cmd, "--dry-run"], cwd=str(root),
                              env={**env, "NO_COLOR": "1"},
                              stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=900, **flags)
        if done.returncode != 0:
            raise packages.Refused(f"uv exited {done.returncode}: {packages._last(done.stderr)}")
        removed = packages.changes(done.stderr + "\n" + done.stdout)[0]
    except (OSError, subprocess.SubprocessError, packages.Refused) as e:
        say(f"Could not tell which packages uv replaces ({e}); reinstalling without moving "
            "loaded files aside.")
        return []
    return uc.move_replaced_aside(root / ".venv", removed)


@contextlib.contextmanager
def _repair_record(root: Path, uc, copy: Path):
    """Hold the update lock of *root* and keep the record of an unfinished update, in
    phase ``repair``, while the body runs: a start of localm that finds the record with
    nobody holding the lock puts back the files the repair moved aside
    (``restoring``); it names the kept copy of the venv *copy*. The record is deleted when
    the body ends with nothing moved aside that is not put back or replaced
    (``uc.aside_open``). Raises LocalmError when
    another process updates this install or an update of it is not finished."""
    from localm.bugreport import LocalmError
    from localm.update_mechanism import disk, job, restoring
    record = job.record_path(root)
    try:
        with job.Lock(root):
            if disk.lstat(record) is not None:
                raise LocalmError("an update of this install is not finished, so nothing was "
                                  "repaired", reason="start localm again to finish it")
            disk.write_json(record, {"id": "0" * 32, "phase": restoring.REPAIR, "copy": str(copy)})
            try:
                yield
            finally:
                try:
                    pending = uc.aside_open(root / ".venv")
                except OSError:
                    pending = True
                if not pending:
                    disk.unlink(record)
    except job.Busy as e:
        raise LocalmError("another process is updating this install, so nothing was repaired",
                          reason=str(e)) from None
    except (OSError, disk.Held, disk.Unsafe) as e:
        raise LocalmError("the update lock of this install could not be taken, so nothing was "
                          "repaired", reason=str(e)) from None


def _drop_uv_copy(say: Callable) -> None:
    """Delete the copy of uv a repair runs (:func:`_uv_outside`), also one a killed run
    left. One that cannot be deleted is said through *say* and logged."""
    from localm import updater
    folder = updater._updates_dir() / REPAIR_UV
    try:
        shutil.rmtree(folder)
    except FileNotFoundError:
        pass
    except OSError as e:
        line = f"The copy of uv in {folder} could not be deleted: {e}"
        logging.getLogger("localm").warning(line)
        say(line)


@contextlib.contextmanager
def _uv_outside(cmd: list, venv: Path, say: Callable):
    """Yields the command *cmd* for a run that moves and replaces the files of *venv*.
    On Windows, when the program of *cmd* is inside *venv*, a copy of it outside *venv*
    takes its place and is deleted at the end of the block; else *cmd* as it is. Raises
    LocalmError, with nothing changed, when the copy cannot be made."""
    from localm import updater
    from localm.bugreport import LocalmError
    program = Path(os.path.realpath(cmd[0]))
    if os.name != "nt" or not program.is_relative_to(os.path.realpath(venv)):
        yield cmd
        return
    _drop_uv_copy(say)
    try:
        try:
            folder = updater._updates_dir() / REPAIR_UV
            folder.mkdir()
            shutil.copy2(program, folder / program.name)
        except OSError as e:
            raise LocalmError("could not copy uv out of the venv, so nothing was repaired",
                              reason=str(e)) from None
        yield [str(folder / program.name), *cmd[1:]]
    finally:
        _drop_uv_copy(say)


def _differing(venv: Path, names, uc):
    """Each file (its path from *venv*) of the packages *names* in *venv* that is not the one
    its package lists, a missing one too, those an installer writes itself aside; the folder
    of a package without a usable list."""
    from localm.update_mechanism import disk, mover, packages
    site = uc.site_packages(venv)
    for name, folder in sorted(packages._infos(site, {uc._canon(n) for n, _v in names})):
        try:
            listed = packages._records(site, venv, folder, name)
        except mover.Refused:
            yield folder
            continue
        for rel, row in listed.items():
            stated = packages._stated(row)
            if stated and not mover.by_installer(rel) and not disk.same(uc._long(venv / rel), stated):
                yield rel


def _fetch_again(root: Path, uv: str, found: dict, env: dict, copy: Path, say: Callable, uc) -> None:
    """Install the packages *found* (:func:`damaged`) again in the version they have, and
    nothing else: from uv's store, and those that are not whole then past it, since a file
    of the venv changed in place is the same file in the store. They leave the store. What is
    taken away first goes to *copy*. Raises ``steps.STEP_ERRORS``."""
    from localm.update_mechanism import mover, packages, steps, steps_packages
    venv = root / ".venv"
    site, was = uc.site_packages(venv), uc.site_packages(copy)
    for name in found["clear"]:
        (copy / _CLEARED / name).parent.mkdir(parents=True, exist_ok=True)
        os.replace(site / name, copy / _CLEARED / name)
        shutil.rmtree(was / name) if (was / name).is_dir() else (was / name).unlink()
    uc.move_replaced_aside(venv, [(uc._canon(n), v, "") for n, v in found["partial"]])
    work, left = mover.work_folder(root, "0" * 32), found["packages"]
    work.mkdir(parents=True, exist_ok=True)
    try:
        for store in (env, {**env, "UV_CACHE_DIR": str(work / "store")}) if left else ():
            failed, wanted = None, left
            try:
                steps_packages.reinstall(root, work.name, mover.PACKAGES, wanted, uv, env=store,
                                         network=store is not env)
            except steps.STEP_ERRORS as e:
                failed = e
            left = [w for w in wanted if any(_differing(venv, [w], uc))
                    or not packages._infos(site, {uc._canon(w[0])})]
            if store is env and left:
                say(f"uv's own copy of {_few([n for n, _v in left])} is damaged too or not there; "
                    "fetching from the network...")
            elif store is env:
                break
            elif failed:
                raise failed
            else:
                code, said = packages.run_hidden([uv, "cache", "clean", *(n for n, _v in wanted)],
                                                 str(root), env)
                if code:
                    logging.getLogger("localm").warning("uv's copy of %s stays damaged: %s", wanted, said)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _keep_different(venv: Path, copy: Path, found: dict, uc) -> str:
    """Copy the files of the packages *found* that differ in *copy* from the ones their
    package lists, emptied ones aside, into *venv*'s folder for kept files: the user or the
    damage changed them. Returns the line that names them, "" for none."""
    from localm.update_mechanism import mover
    kept, names = venv / mover.VENV_KEPT / uuid.uuid4().hex, []
    for rel in _differing(copy, found["partial"], uc):
        path = uc._long(copy / rel)
        if path.is_file() and path.stat().st_size:
            uc._long(kept / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, uc._long(kept / rel))
            names.append(rel.rpartition("site-packages/")[2])
    return (f"{', '.join(names[:5] + ['...'] * (len(names) > 5))}: not as in the package. "
            f"If you changed these files, your copies are in {kept}") if names else ""


def _put_back(venv: Path, copy: Path, found: dict, uc) -> list:
    """Bring the packages *found* back as they were before :func:`_fetch_again` failed, from
    *copy*. Returns the failures."""
    errors = uc._restore_venv(copy, venv, own=True, force=True,
                              only=[n for n, _v in found["partial"]])
    site, was = uc.site_packages(venv), uc.site_packages(copy)
    lost = [(was / rel, site / rel) for folder in found["folders"] for rel in dict.fromkeys(
        [*uc._record(was, folder), *(f"{folder}/{p.name}" for p in (was / folder).iterdir())])]
    for kept, path in [*lost, *((copy / _CLEARED / name, site / name) for name in found["clear"])]:
        try:
            if kept.exists() and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(kept, path)
        except OSError as e:
            errors.append(f"restore {path.name}: {e}")
    return errors


def _reinstall_deps(root: Path, *, runner: Optional[Callable], say: Callable,
                    found: Optional[dict] = None) -> str:
    """Reinstall localm and its dependencies into the venv of *root* with the
    install's own uv from its ``uv.lock``, keeping a copy of the venv first
    and putting it back when the step fails. On Windows the files of the packages uv
    replaces are first moved out of the venv, and put back when the step fails
    (``uc.move_replaced_aside``), and a uv that is inside the venv runs from a copy
    (:func:`_uv_outside`); the snapshot stays when any file is not back. With *found*
    (:func:`damaged`) only those packages, in the version they have. Returns a
    one-line note. Raises LocalmError."""
    from localm import _apply_update as au
    from localm import updater, updater_components as uc
    from localm.bugreport import LocalmError
    cmd = list(au.post_swap_command("deps", uv=updater._uv_for_deps(root)) or [])
    updater._require_runnable(cmd, "deps")
    updater._require_deps_source(root)
    venv = root / ".venv"
    left = uc.replay_aside(venv)
    if left:
        raise LocalmError("an earlier repair that did not end could not be undone, so "
                          "nothing was repaired",
                          reason="; ".join(left[:5]) + f". They are in "
                          f"{uc._move_aside_dir(venv)}: close the programs that use them, "
                          "then run the repair again")
    with _uv_outside(cmd, venv, say) as cmd:
        return _swap_deps(root, cmd, uc, runner=runner, say=say, found=found)


def _swap_deps(root: Path, cmd: list, uc, *, runner: Optional[Callable], say: Callable,
               found: Optional[dict] = None) -> str:
    """The step of :func:`_reinstall_deps` that changes the venv of *root*, with the
    uv command *cmd* and *uc*, the module ``updater_components``."""
    from localm import _version, updater
    from localm.bugreport import LocalmError
    venv = root / ".venv"
    snap = updater._updates_dir() / REPAIR_SNAPSHOT
    try:
        uc.snapshot([uc.DEPS], snap, root=root)
    except OSError as e:
        raise LocalmError("could not keep a copy of the venv, so nothing was repaired",
                          reason=str(e)) from None
    copy = uc._venv_copy_path(venv, snap, "deps")
    what = _few(found["names"]) if found else "localm and its dependencies"
    say(f"Reinstalling {what}...")
    env = updater._deps_env(root)
    if os.name == "nt":
        env["UV_LINK_MODE"] = "copy"
    run = runner or (lambda c: subprocess.run(c, cwd=str(root), env=env).returncode)
    kept, different = False, ""
    try:
        with _repair_record(root, uc, copy):
            try:
                uc.aside_note(venv, copy, snap)
                rc = 0
                if found:
                    _fetch_again(root, cmd[0], found, env, copy, say, uc)
                    different = _keep_different(venv, copy, found, uc)
                else:
                    _move_loaded_aside(root, cmd, env, say, uc)
                    rc = int(run(cmd))
                problem = None if rc == 0 else f"{Path(str(cmd[0])).name} exited {rc}"
            except Exception as e:
                problem = f"{type(e).__name__}: {e}"
            if problem is None:
                for line in uc.settle_aside(venv):
                    say(f"The files the repair replaced could not be deleted: {line}")
                if different:
                    say(different)
                    try:
                        updater._write_json_atomic(snap.parent / REPAIR_STATUS, {
                            "state": "updated", "note": different, "at": time.time(),
                            "root": str(root), "version": _version.read_version()})
                    except OSError as e:
                        updater._apply_warn("could not record the repair result: %s", e)
                return f"reinstalled {what}"
            errors = uc.replay_aside(venv, discard_snapshot=False)
            try:
                errors += (_put_back(venv, copy, found, uc) if found
                           else uc.restore(snap, root=root, say=say))
            except Exception as e:
                errors.append(f"the venv could not be restored: {type(e).__name__}: {e}")
            if errors:
                kept = True
                raise LocalmError(
                    "the dependencies could not be reinstalled AND putting the previous ones "
                    "back failed",
                    reason=f"{problem}; " + "; ".join(errors[:5]) + f". The files moved aside "
                    f"are in {uc._move_aside_dir(venv)} and the copy of the venv in {snap}; "
                    "keep both and run `localm update --repair` again once the programs that "
                    "use the files are closed")
            raise LocalmError("the dependencies could not be reinstalled; the previous ones "
                              "were put back",
                              reason=updater.with_retry_hint(problem, root, "update --repair"))
    finally:
        try:
            kept = kept or uc.aside_open(venv)
        except OSError:
            kept = True
        if not kept:
            # The venv copy is discarded before the aside folder is cleared. See
            # test_a_repair_run_while_its_command_program_runs_leaves_no_copy_of_the_venv.
            uc.discard(snap)
            uc._clear_moved_aside(venv)


def repair(*, installed=None, defer: bool = False, runner: Optional[Callable] = None,
           say: Optional[Callable] = None) -> dict:
    """Bring every part of the install at *installed* (default the running one)
    to the installed localm version (:func:`installed_parts`): reinstall the
    dependencies when the install record or a dependency disagrees, then
    record the runtime re-provision and the component update this version
    needs and carry them out now, or with *defer* (a server) leave them to its
    restart. Holds the update lock. Returns ``{"parts", "notes",
    "restart_needed"}``: the parts before the repair, one line per step taken,
    and whether a restart must carry out or load what was changed. Raises
    LocalmError when a step fails (the dependencies are put back as they
    were), and, with *installed* None, inside the localm container image
    before anything (``updater.refuse_in_container_image``)."""
    from localm import _version, updater, updater_components as uc, updater_runtime
    from localm.bugreport import LocalmError
    say = say or (lambda _m: None)
    if installed is None:
        updater.refuse_in_container_image("repair")
    root = Path(installed) if installed else updater.repo_root()
    if updater.is_site_packages_install(root):
        raise LocalmError("this localm was installed with pip, so it cannot repair itself",
                          reason="run 'pip install --force-reinstall localm' instead")
    notes: list = []
    restart = False
    with updater._apply_lock("repair"):
        _drop_uv_copy(say)
        parts = installed_parts(root, files="now")
        version = _version.read_version()
        _FOUND.clear()
        if parts["damaged"] and parts["damaged"]["names"]:
            notes.append(_reinstall_deps(root, runner=runner, say=say, found=parts["damaged"]))
            restart = True
        if parts["install_record_matches"] is False or parts["deps_problems"]:
            notes.append(_reinstall_deps(root, runner=runner, say=say))
            restart = True
        rt = updater_runtime.plan(root, root)
        if rt.get("reprovision"):
            updater_runtime.write_pending(rt, root=root, version=version, repair=True)
            restart = True
            if defer:
                notes.append(f"{rt['note']} while localm restarts")
            else:
                status = updater_runtime.finish_pending(root=root, runner=runner, say=say)
                if status is not None:
                    notes.append(status["note"])
                    if updater_runtime.failed(status):
                        raise LocalmError("the native runtime could not be repaired",
                                          reason=status["note"])
        plans = uc.plan(root, root, deep=not defer)
        if uc.needs_finish(plans) and (any(p["update"] for p in plans) or defer):
            uc.write_pending(plans, root=root, version=version, repair=True)
            restart = True
            if defer:
                notes.append("checks the components while localm restarts")
            else:
                status = uc.finish_pending(root=root, runner=runner, say=say)
                if status is not None:
                    notes.append(status["note"] or "the components are at this version's pins")
                    if status["state"] not in ("updated", "current"):
                        raise LocalmError("the components could not be repaired",
                                          reason=status["note"])
    return {"parts": parts, "notes": notes, "restart_needed": restart}
