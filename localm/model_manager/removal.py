# SPDX-License-Identifier: AGPL-3.0-or-later
"""Taking models off the list, and deleting their files.

Every surface (``localm rm``, the GUI, the HTTP routes, the MCP tool) asks
:func:`plan` what would happen and has :func:`remove` do it. Without *delete_files* only
the list changes. With it, exactly the files of the model are deleted, and only when
they lie in localm's own data folder (:func:`deletable`); a model elsewhere just leaves
the list. While a name outside the selection still uses the files, they stay.

LOCK ORDER: the pull locks of the names, the open handles of the files, the registry
lock, the lock of :mod:`model_store`."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import localm.model_manager as _mm  # read package-patchable names at call time

from ..debuglog import logger
from . import model_files, model_store, placing

LINKED_KEY = "linked_models_delete"
LINKED_PLACED, LINKED_ALL, LINKED_NONE = "placed", "all", "none"

DELETE = "delete"        # the files are in localm's folder and can be deleted
SHARED = "shared"        # another name uses them: only this name goes
OUTSIDE = "outside"      # they lie outside localm's folder: only the name goes
LINKED = "linked"        # they lie in a linked models folder the setting protects
MISSING = "missing"      # there is no file any more
CORRUPT = "corrupt"      # the entry names no usable path

_MODEL_SUFFIXES = frozenset({".gguf", ".safetensors", ".sft", ".bin", ".pt", ".pth", ".ckpt",
                             ".onnx", ".llamafile"})


class RemovalError(RuntimeError):
    """The model was not removed; ``str()`` says why, ready to show. *deleted* are files
    that are gone all the same."""

    def __init__(self, text: str, deleted: Iterable[Path] = ()) -> None:
        super().__init__(text)
        self.deleted = list(deleted)


class PlanChanged(RemovalError):
    """What would be deleted is not what was shown."""


@dataclass(frozen=True)
class FileItem:
    path: Path
    size: int
    mtime_ns: int
    frees: bool = True        # False when the file has another name elsewhere


@dataclass
class ModelPlan:
    """What removing one model does. *files* are deleted with ``delete_files``.
    *projector_of* names other models that use this projector. *kept_key* is set for a
    model that is kept off the list (:mod:`model_store`)."""
    name: str
    outcome: str
    path: Optional[Path] = None
    files: list = field(default_factory=list)
    used_by: list = field(default_factory=list)
    unknown: list = field(default_factory=list)
    projector: Optional[Path] = None
    projector_used_by: list = field(default_factory=list)
    projector_names: list = field(default_factory=list)
    projector_of: list = field(default_factory=list)
    listed: bool = True
    entry: dict = field(default_factory=dict)
    kept_key: Optional[str] = None

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def target(self) -> tuple:
        """Which model this is, whatever other model has its name: ``(name, None)`` on
        the list, ``(None, key)`` off it."""
        return (self.name, None) if self.kept_key is None else (None, self.kept_key)


@dataclass
class RemovalPlan:
    models: list
    projectors: dict = field(default_factory=dict)     # path -> [FileItem, ...]

    @property
    def id(self) -> str:
        """Changes when a file, a name or an outcome of the plan does."""
        rows = [[m.name, m.outcome, str(m.path), m.used_by,
                 [[str(f.path), f.size, f.mtime_ns] for f in m.files]] for m in self.models]
        rows.append([[str(p), [[f.size, f.mtime_ns] for f in items]]
                     for p, items in sorted(self.projectors.items(), key=lambda x: str(x[0]))])
        return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()[:32]

    @property
    def size(self) -> int:
        return (sum(m.size for m in self.models)
                + sum(f.size for items in self.projectors.values() for f in items))


@dataclass
class Removed:
    names: list = field(default_factory=list)          # off the list
    deleted: list = field(default_factory=list)        # paths
    kept: list = field(default_factory=list)           # (name, path) whose files stay
    used_by: dict = field(default_factory=dict)        # name -> the names still using its files
    renamed: dict = field(default_factory=dict)        # name -> the one it is kept under
    failed: list = field(default_factory=list)         # (name, why): still listed
    freed: int = 0


# --------------------------------------------------------------- whose files

def _home() -> Path:
    return _mm.MODELS_DIR.parent.resolve()


def linked_models_folder() -> Optional[Path]:
    """The folder the models folder really is when it is a link, else None."""
    real, plain = _mm.MODELS_DIR.resolve(), _home() / _mm.MODELS_DIR.name
    return None if os.path.normcase(str(real)) == os.path.normcase(str(plain)) else real


def linked_setting() -> str:
    value = str(_mm.load_config().get(LINKED_KEY) or LINKED_PLACED)
    return value if value in (LINKED_PLACED, LINKED_ALL, LINKED_NONE) else LINKED_PLACED


_DOWNLOADED = ("hf:", "civitai:", "http://", "https://", "setup-embeddings")


def is_ours(path: Path, reg: Optional[dict] = None) -> bool:
    """Whether localm put the model *path* into the models folder, by what the list says:
    an entry (also of a kept model) names a download as its source or carries ``placed``.
    ``placed`` False says that localm did not write what is there: a pull found it, or the
    entry was pointed at it.
    A projector counts too when localm brought it in with its model or recorded where it
    downloaded it from. A model the
    scan only found there is not."""
    from .pull import _mmproj_origin_path
    reg = reg if reg is not None else _mm.load_registry()
    want = _norm(Path(path).resolve())
    for entry in [*reg.values(), *(r["entry"] for r in model_store.kept_models(reg).values())]:
        if not isinstance(entry, dict):
            continue
        loaded = (entry.get("placed") is not False
                  and str(entry.get("source", "")).startswith(_DOWNLOADED))
        for key, ours in (("path", loaded or entry.get("placed") is True),
                          ("mmproj_placed", True)):
            there = _mm._entry_path(entry, key) if ours else None
            with suppress(OSError, ValueError):
                if there is not None and _norm(Path(there).resolve()) == want:
                    return True
    return "mmproj" in Path(path).name.lower() and _mmproj_origin_path(Path(path)).is_file()


def mark_all_ours() -> tuple[int, int]:
    """Mark every model that is in the models folder now, listed or kept off the list, as
    localm's own (``placed`` in its entry). Files not listed yet are listed first; a model
    that comes later is not marked. Returns ``(newly marked, models in the folder)``."""
    _mm.sync_models_dir(backfill_mmproj=False)
    root = _mm.MODELS_DIR.resolve()
    found = [0, 0]

    def _mark(entry: dict, path: Path | str | None) -> None:
        with suppress(OSError, ValueError):
            if path is None or root not in Path(path).resolve().parents or not Path(path).exists():
                return
            found[1] += 1
            if entry.get("placed") is not True:
                entry["placed"] = True
                found[0] += 1

    def _apply(reg: dict) -> None:
        found[:] = [0, 0]
        for entry in reg.values():
            if isinstance(entry, dict):
                _mark(entry, _mm._entry_path(entry))
        off_list = model_store.kept_models(reg)

        def _kept(d: dict) -> None:
            for k in off_list:
                if k in d["kept"]:
                    row = {**d["kept"][k], "entry": dict(d["kept"][k]["entry"])}
                    _mark(row["entry"], model_store.kept_path(k, row))
                    d["kept"][k] = row
        if off_list:
            model_store.update(_kept)
    _mm.update_registry(_apply)
    return found[0], found[1]


def deletable(path: Path, reg: Optional[dict] = None) -> str:
    """:data:`DELETE`, :data:`OUTSIDE` or :data:`LINKED` for the model *path*. Where a file
    really lies decides, so a link that leads out of the data folder is outside. In a
    linked models folder the setting :data:`LINKED_KEY` decides, with :func:`is_ours`."""
    try:
        real = Path(path).resolve()
        linked = linked_models_folder()
        if linked is not None and linked in real.parents:
            setting = linked_setting()
            if setting == LINKED_ALL or setting == LINKED_PLACED and is_ours(real, reg):
                return DELETE
            return LINKED
        home = _home()
        if home not in real.parents:
            return OUTSIDE
        if real.is_dir():
            return OUTSIDE if _norm(real) in placing.own_folders(home) else DELETE
        if not _in_model_folders(real) and (real.parent == home
                                            or real.suffix.lower() not in _MODEL_SUFFIXES):
            return OUTSIDE
        return DELETE
    except (OSError, ValueError):
        return OUTSIDE


def _in_model_folders(real: Path) -> bool:
    from ..media.managed_comfy import _MODELS_DIRNAME
    return bool({_mm.MODELS_DIR.resolve(), _home() / _MODELS_DIRNAME} & set(real.parents))


def may_rewrite(path: Path) -> bool:
    """True when localm may change the model file *path* in place."""
    return deletable(path) == DELETE


def entry_files(entry: dict, path: Path) -> list[Path]:
    """The files of the model *entry* at *path* that exist: the GGUF with its split parts,
    or what belongs to the model in a folder (:func:`model_files.model_files`). The list
    recorded in the entry counts only in the folders that hold models; for a model that is
    no download of a repository, the files recognised now count as well."""
    if path.is_dir():
        recorded = entry.get("files") if _in_model_folders(path) else None
        if not isinstance(recorded, list):
            recorded = None
        elif not str(entry.get("source", "")).startswith("hf:"):
            recorded = [*recorded, *model_files.recognised(path)]
        return [path / rel for rel in model_files.model_files(path, recorded)]
    parts = _mm.split_gguf_parts(path.name) or [path.name]
    return [path.parent / p for p in parts if os.path.lexists(path.parent / p)]


def _item(path: Path) -> Optional[FileItem]:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return FileItem(path, 0 if model_files.is_link(path) else st.st_size, st.st_mtime_ns,
                    st.st_nlink <= 1)


def _items(paths: Iterable[Path]) -> list[FileItem]:
    return [i for i in map(_item, paths) if i is not None]


def _norm(path: Path) -> str:
    return os.path.normcase(str(path))


class _Others:
    """The models that are not being removed: which files they use. *gone* holds the
    :attr:`ModelPlan.target` of those that are."""

    def __init__(self, reg: dict, gone: set) -> None:
        self._paths: list = []
        rows = [(n, e, _mm._entry_path(e), True) for n, e in reg.items() if (n, None) not in gone]
        rows += [(r["name"], r["entry"], model_store.kept_path(k, r), False)
                 for k, r in model_store.kept_models(reg).items() if (None, k) not in gone]
        for name, entry, epath, listed in rows:
            if epath is None:
                continue
            with suppress(OSError, ValueError):
                self._paths.append((name, entry, Path(epath).resolve(), listed))

    def same_path(self, real: Path) -> list[str]:
        return sorted(n for n, _e, p, listed in self._paths
                      if listed and (_norm(p) == _norm(real) or placing.same_entry(p, real)))

    def files_in(self, folder: Path) -> dict:
        """``{file: name}`` for the files other models have in *folder*, their vision
        projectors among them."""
        out: dict = {}
        for name, entry, p, _listed in self._paths:
            used = entry_files(entry, p) if folder in p.parents else []
            projector = _projector(entry, p)
            for f in [*used, *([projector] if projector is not None else [])]:
                if folder in f.parents:
                    out[_norm(f)] = name
        return out

    def using_file(self, real: Path) -> list[str]:
        """The folder models that count the file *real* among their own."""
        return sorted(name for name, entry, p, _listed in self._paths
                      if p in real.parents and p.is_dir()
                      and _norm(real) in {_norm(f) for f in entry_files(entry, p)})

    def using_projector(self, proj: Path) -> list[str]:
        out = []
        for name, entry, p, _listed in self._paths:
            used = _projector(entry, p)
            if used is not None and _norm(used) == _norm(proj):
                out.append(name)
        return sorted(out)


def _projector(entry: dict, path: Path) -> Optional[Path]:
    """The vision projector the model *entry* at *path* uses: the recorded one, else the
    one that is paired with it by its folder when it is loaded."""
    recorded = _mm._entry_path(entry, "mmproj")
    with suppress(OSError, ValueError):
        if recorded is not None:
            return Path(recorded).resolve()
        if (path.suffix.lower() == ".gguf" and entry.get("model_type", "llm") in ("llm", "tts")
                and path.exists()):
            found = _mm.find_sibling_mmproj(path)
            return Path(found).resolve() if found else None
    return None


# --------------------------------------------------------------- the plan

def _targets(names: Iterable[str], reg: dict) -> list[tuple]:
    """``[(name, kept key or None)]`` for *names*. A kept model never has the name of a
    listed one (:func:`model_store.kept_models`)."""
    kept = {r["name"]: k for k, r in model_store.kept_models(reg).items()}
    out = []
    for name in dict.fromkeys(names):
        if name not in reg and name not in kept:
            raise RemovalError(f"Model not found: {name}")
        out.append((name, None if name in reg else kept[name]))
    return out


def _entry_of(name: str, key: Optional[str], reg: dict) -> tuple:
    """``(entry, path or None)`` of a target of :func:`_targets`."""
    if key is None:
        if name not in reg:
            raise RemovalError(f"Model not found: {name}")
        return reg[name], _mm._entry_path(reg[name])
    row = model_store.read()["kept"].get(key)
    if not isinstance(row, dict) or not isinstance(row.get("entry"), dict):
        raise RemovalError(f"Model not found: {name}")
    return row["entry"], model_store.kept_path(key, row)


def plan(names: Iterable[str], reg: Optional[dict] = None) -> RemovalPlan:
    """What removing the models *names* (from the list, or kept off it) does. Reads
    only. Raises :class:`RemovalError` for an unknown name."""
    reg = reg if reg is not None else _mm.load_registry()
    return _plan(_targets(names, reg), reg, set())


def _plan(targets: list[tuple], reg: dict, also: set) -> RemovalPlan:
    """The plan for *targets* (:func:`_targets`). *also* are the ``ModelPlan.target`` of
    models removed in the same step, which count as gone."""
    others = _Others(reg, also | {(n, None) if k is None else (None, k) for n, k in targets})
    out = RemovalPlan([])
    seen: set = set()          # files an earlier model of the selection has
    wants: dict = {}           # projector -> the plans of its models
    for name, key in targets:
        entry, epath = _entry_of(name, key, reg)
        m = ModelPlan(name, CORRUPT, listed=key is None, kept_key=key,
                      entry=entry if isinstance(entry, dict) else {})
        out.models.append(m)
        if epath is None:
            continue
        m.path = Path(epath)
        try:
            real = m.path.resolve()
        except (OSError, ValueError):
            m.outcome = OUTSIDE
            continue
        m.used_by = others.same_path(real)
        if not m.used_by and not real.is_dir():
            m.used_by = others.using_file(real)
        if m.used_by:
            m.outcome = SHARED
            continue
        paths = entry_files(m.entry, real)
        if real.is_dir():
            foreign = others.files_in(real)
            m.projector_used_by = sorted({foreign[_norm(p)] for p in paths if _norm(p) in foreign
                                          and "mmproj" in p.name.lower()})
            paths = [p for p in paths if _norm(p) not in foreign]
            m.unknown = [r for r in model_files.unknown_weights(
                real, [p.relative_to(real).as_posix() for p in paths])
                if _norm(real / r) not in foreign]
        m.outcome = MISSING if not paths and not real.exists() else deletable(real, reg)
        if m.entry.get("model_type") == "mmproj":
            m.projector_of = others.using_projector(real)
        if m.outcome == DELETE:
            m.files = _items(f for f in paths if _norm(f) not in seen)
            seen.update(map(_norm, paths))
        proj = _projector(m.entry, real)
        if proj is not None and _norm(proj) != _norm(real) and proj.is_file():
            m.projector = proj
            wants.setdefault(_norm(proj), []).append(m)
    for models in wants.values():
        _plan_projector(out, models, others, reg)
    return out


def _plan_projector(out: RemovalPlan, models: list, others: _Others, reg: dict) -> None:
    proj = models[0].projector
    users = others.using_projector(proj)
    from .pull import _mmproj_origin_path
    origin = _mmproj_origin_path(proj)
    fetched = origin.is_file()
    goes = (deletable(proj, reg) == DELETE and not users
            and all(m.outcome in (DELETE, MISSING) or fetched for m in models))
    names = others.same_path(proj)
    for m in models:
        m.projector_used_by = users
        m.projector_names = names if goes else []
    if not goes:
        return
    for m in out.models:
        if m.path is not None and _norm(m.path) == _norm(proj):
            m.files = []
    out.projectors[proj] = _items([proj, *([origin] if fetched else [])])


# --------------------------------------------------------------- doing it

def _locks(paths: Iterable[Path], stack: ExitStack) -> None:
    """Take the locks a pull of the models *paths* takes."""
    from .pull import PullInFlight, _holds_part_lock, _part_lock, _snapshot_dest_lock
    root = _mm.MODELS_DIR.resolve()
    for path in sorted(set(paths)):
        if root not in path.parents:
            continue
        try:
            if path.is_dir():
                if path.parent == root:
                    stack.enter_context(_snapshot_dest_lock(path.name))
            elif not _holds_part_lock(path.name):
                stack.enter_context(_part_lock(path.name))
        except PullInFlight as e:
            raise RemovalError(f"{path.name} is being downloaded or changed: {e}") from e


def _drop_names(reg: dict, names: Iterable[str]) -> None:
    from .registry import _pop_model_entry
    for n in names:
        _pop_model_entry(reg, n)


def _drop_projector_references(reg: dict, proj: Path) -> None:
    for entry in reg.values():
        value = _mm._entry_path(entry, "mmproj")
        with suppress(OSError, ValueError):
            if value is not None and _norm(Path(value).resolve()) == _norm(proj):
                entry.pop("mmproj", None)


def _delete(items: list, model: Path, check, commit) -> int:
    """Delete the files *items* of the model at *model* and then have *commit* change the
    list, both under the registry lock and only when *check* still agrees. What is
    remembered about the model goes first and comes back when a file stays. Returns the
    bytes freed."""
    paths = [i.path for i in items]
    gone: list[Path] = []
    try:
        with placing.HeldForDelete(paths) as held:
            def _apply(reg: dict) -> None:
                check(reg)
                forgotten = model_store.forget([model, *paths])
                deleted, left = held.delete()
                gone.extend(deleted)
                if left:
                    model_store.restore(forgotten)
                    raise RemovalError(
                        "Not all files could be deleted. Still there: "
                        + "; ".join(f"{p} ({why})" for p, why in left)
                        + ("." if not gone else
                           ". Deleted: " + ", ".join(str(p) for p in gone) + "."), gone)
                commit(reg)
            try:
                _mm.update_registry(_apply)
            except OSError as e:
                if not gone:
                    raise
                raise RemovalError(
                    "The files were deleted, but the model list could not be saved "
                    f"({e.strerror or e}). The model is shown as missing until it is removed "
                    "again.", gone) from e
    except FileNotFoundError as e:
        raise PlanChanged(f"{e.filename} is not there any more.") from e
    except placing.FileInUse as e:
        raise RemovalError(f"Nothing was deleted: {e.filename} is in use or protected "
                           f"({e.strerror}).") from e
    return sum(i.size for i in items if i.frees)


def _clean_folder(real: Path, was_folder: bool) -> None:
    """Remove the folder the deleted model leaves empty."""
    folder = real if was_folder else real.parent
    keep = placing.own_folders(_home()) | {_norm(_mm.MODELS_DIR.resolve())}
    if _norm(folder) in keep or not folder.is_dir():
        return
    placing.remove_empty_folders(folder, keep)


def _drop_copies(path: Path) -> None:
    from .gguf_scale_repair import remove_repaired_copy
    remove_repaired_copy(path)


def prune_music_conversions() -> list[Path]:
    """Remove the ACE-Step 1.5 conversions whose source is neither listed nor kept in
    localm's folder."""
    from ..media.koboldcpp import convert15
    reg = _mm.load_registry()
    entries = [*reg.values(), *(r["entry"] for k, r in model_store.kept_models(reg).items()
                                if _home() in model_store.kept_path(k).resolve().parents)]
    return convert15.prune([str(e.get("path")) for e in entries
                            if isinstance(e, dict) and e.get("path")])


def remove(names: Iterable[str], *, delete_files: bool = False,
           expect: Optional[str] = None) -> Removed:
    """Take the models *names* off the list and, with *delete_files*, delete the files of
    those whose outcome is :data:`DELETE`. *expect* is the ``id`` of the plan the user
    saw: with another one nothing happens and :class:`PlanChanged` is raised. A model
    that cannot be deleted stays listed and is named in ``failed``; the others go on."""
    names = list(dict.fromkeys(names))
    try:
        model_store.fix_names(_mm.load_registry())
    except OSError as e:
        raise RemovalError(f"Not removed: {', '.join(names)}. {e}") from e
    p = plan(names)
    if expect is not None and p.id != expect:
        raise PlanChanged("The model files or names changed since this was shown. Nothing was "
                          "removed; look at it again.")
    refused = _settle_replacements(p) if delete_files else {}
    if delete_files:
        shown, p = p, plan(names)
        if expect is not None and p.id != shown.id:
            raise PlanChanged("A replacement of the model files that was cut off is undone now. "
                              "Nothing was removed; look at it again.")
    done = Removed()
    going = [proj for proj in p.projectors if _projector_goes(p, proj, delete_files)]
    units: dict = {}
    for m in p.models:
        if m.path is not None and any(_norm(m.path.resolve()) == _norm(proj) for proj in going):
            continue
        k = _norm(m.path) if m.path is not None else f"\\0{m.name}"
        units.setdefault(k, []).append(m)
    for models in units.values():
        try:
            if any(m.name in refused for m in models):
                raise RemovalError(next(refused[m.name] for m in models if m.name in refused))
            if delete_files and models[0].outcome == DELETE:
                _delete_unit(models, done, p)
            else:
                _unlist_unit(models, done)
        except (RemovalError, OSError, TimeoutError) as e:
            done.failed.extend((m.name, str(e)) for m in models)
            done.deleted.extend(getattr(e, "deleted", ()))
    for proj in going:
        _delete_projector(proj, p, done)
    return done


def _settle_replacements(p: RemovalPlan) -> dict:
    """Finish or undo a replacement of the files of *p* that was cut off, before they are
    deleted. ``{name: why}`` for the models where that is not possible."""
    from .registry import _removal_refused
    root = _mm.MODELS_DIR.resolve()
    refused = {}
    for m in p.models:
        if m.outcome == DELETE and root in m.path.resolve().parents:
            try:
                why = _removal_refused(m.path.resolve())
            except OSError as e:
                why = str(e)
            if why is not None:
                refused[m.name] = why
    return refused


def _delete_unit(models: list, done: Removed, whole: RemovalPlan) -> None:
    real = models[0].path.resolve()
    was_folder = real.is_dir()
    names = {m.name for m in models}
    listed = [m.name for m in models if m.listed]
    items = [f for m in models for f in m.files]
    elsewhere = {_norm(f.path) for m in whole.models if m not in models for f in m.files}
    selected = {m.target for m in whole.models}

    with ExitStack() as locks:
        _locks([real, *(i.path for i in items if not was_folder)], locks)

        def _check(reg: dict) -> None:
            now = _plan([(m.name, m.kept_key) for m in models], reg, selected)
            there = {(_norm(f.path), f.size, f.mtime_ns) for m in now.models for f in m.files
                     if _norm(f.path) not in elsewhere}
            if (there != {(_norm(f.path), f.size, f.mtime_ns) for f in items}
                    or any(m.outcome not in ((DELETE,) if items else (DELETE, MISSING))
                           for m in now.models)):
                raise PlanChanged("The model files or names changed meanwhile. Nothing was deleted.")

        def _commit(reg: dict) -> None:
            _drop_names(reg, listed)
            if models[0].entry.get("model_type") == "mmproj":
                _drop_projector_references(reg, real)

        done.freed += _delete(items, real, _check, _commit)
        done.deleted.extend(i.path for i in items)
        done.names.extend(sorted(names))
        _clean_folder(real, was_folder)
    _drop_copies(models[0].path)


def _resolves(path: Optional[Path]) -> bool:
    try:
        return path is not None and bool(path.resolve())
    except (OSError, ValueError):
        return False


def _unlist_unit(models: list, done: Removed) -> None:
    first = models[0]
    if not first.listed:
        raise RemovalError(f"{first.name} is not on the list; its files are at {first.path}")
    stays = first.outcome in (DELETE, OUTSIDE, LINKED) and _resolves(first.path)

    kept_as: dict = {}

    def _apply(reg: dict) -> None:
        for m in models:
            if m.listed and m.name in reg and stays:
                kept_as[m.name] = model_store.keep(m.name, reg[m.name], Path(m.path), reg)
        _drop_names(reg, [m.name for m in models])

    _mm.update_registry(_apply)
    for m in models:
        done.names.append(m.name)
        if m.outcome != CORRUPT and m.outcome != MISSING:
            done.kept.append((m.name, m.path))
            if m.used_by:
                done.used_by[m.name] = m.used_by
            if kept_as.get(m.name, m.name) != m.name:
                done.renamed[m.name] = kept_as[m.name]
    if first.outcome in (OUTSIDE, MISSING) and first.path is not None:
        _drop_copies(first.path)


def _users_in(p: RemovalPlan, proj: Path) -> list:
    return [m for m in p.models if m.projector is not None and _norm(m.projector) == _norm(proj)]


def _projector_goes(p: RemovalPlan, proj: Path, delete_files: bool) -> bool:
    """Whether the projector *proj* of *p* is deleted: with the files of its models, or,
    for models outside localm's folder, when they leave the list."""
    return all(delete_files if m.outcome in (DELETE, MISSING) else m.outcome == OUTSIDE
               for m in _users_in(p, proj))


def _delete_projector(proj: Path, p: RemovalPlan, done: Removed) -> None:
    """Delete the projector *proj* once every model of *p* that uses it is off the list,
    and take its own names off."""
    users = _users_in(p, proj)
    own = [m for m in p.models if m.path is not None and _norm(m.path.resolve()) == _norm(proj)]
    listed = {n for m in users for n in m.projector_names} | {m.name for m in own if m.listed}
    names = listed | {m.name for m in own}
    gone = {m.target for m in (*users, *own)} | {(n, None) for n in listed}
    failed = {n for n, _why in done.failed} & {m.name for m in users}
    if failed:
        done.failed.append((proj.name, "it stays with " + ", ".join(sorted(failed))))
        return
    items = [i for i in p.projectors[proj] if os.path.lexists(i.path)]

    def _check(reg: dict) -> None:
        if _Others(reg, gone).using_projector(proj):
            raise PlanChanged("another model uses it now")

    def _commit(reg: dict) -> None:
        _drop_names(reg, listed)
        _drop_projector_references(reg, proj)

    try:
        with ExitStack() as locks:
            _locks([proj], locks)
            done.freed += _delete(items, proj, _check, _commit)
        done.deleted.extend(i.path for i in items)
        done.names.extend(sorted(names))
        _clean_folder(proj, False)
    except (RemovalError, OSError, TimeoutError) as e:
        done.failed.append((proj.name, str(e)))
        done.deleted.extend(getattr(e, "deleted", ()))


def put_back(name: str) -> str:
    """List the kept model *name* again, with everything its entry held. Returns the
    name it has now, another one when *name* was taken meanwhile."""
    from .registry import _unique_registry_name
    reg = _mm.load_registry()
    found = next(((k, r) for k, r in model_store.kept_models(reg).items() if r["name"] == name), None)
    if found is None:
        raise RemovalError(f"No kept model is named {name}.")
    k, row = found
    path = model_store.kept_path(k, row)
    if not path.exists():
        raise RemovalError(f"The files of {name} are not there any more.")
    got: list = []

    def _apply(r: dict) -> None:
        new = row["was"] if row["was"] not in r else _unique_registry_name(r, row["was"])
        r[new] = {**row["entry"], "path": str(path)}
        r[new].pop("missing", None)
        got.append(new)
    _mm.update_registry(_apply)
    try:
        model_store.update(lambda d: d["kept"].pop(k, None))
    except OSError as e:
        logger.warning("%s is listed again, but %s could not be updated: %s", got[-1],
                       model_store.FILE_NAME, e)
    return got[-1]


def kept_list(reg: Optional[dict] = None) -> list[dict]:
    """The models off the list whose files are in localm's folder, as ``{"name",
    "path", "size", "deletable"}``."""
    reg = reg if reg is not None else _mm.load_registry()
    root = _mm.MODELS_DIR.resolve()
    out = []
    for k, row in model_store.kept_models(reg).items():
        path = model_store.kept_path(k, row)
        if not {root, _home()} & set(path.parents) or not path.exists():
            continue
        files = entry_files(row["entry"], path)
        out.append({"name": row["name"], "path": path, "size": sum(i.size for i in _items(files)),
                    "deletable": deletable(path, reg) == DELETE})
    return sorted(out, key=lambda r: r["name"].casefold())


# --------------------------------------------------------------- in use

def held_by(paths: Iterable[Path], resident: Iterable[tuple]):
    """The first of the loaded models *resident* (``(name, model path)``) that has one of
    *paths* (files, or the folder of a model) open, as a :class:`registry.ModelFileHold`;
    None when that is ruled out. A model without a path that can be told counts."""
    from .registry import ModelFileHold
    want = {_norm(p) for p in paths}
    unknown = None
    for name, mpath in resident:
        if not mpath:
            unknown = unknown or ModelFileHold(name, "it has no recorded model file path")
            continue
        try:
            real = Path(mpath).resolve()
        except (OSError, ValueError):
            unknown = unknown or ModelFileHold(name, "its model file path could not be resolved")
            continue
        if _norm(real) in want or any(_norm(p) in want for p in real.parents):
            return ModelFileHold(name)
    return unknown


def paths_of(name: str, reg: Optional[dict] = None) -> list[Path]:
    """The folder or files of the listed or kept model *name*, for :func:`held_by`."""
    reg = reg if reg is not None else _mm.load_registry()
    target, kept_key = _targets([name], reg)[0]
    entry, epath = _entry_of(target, kept_key, reg)
    if epath is None:
        return []
    real = Path(epath).resolve()
    out = [real] if real.is_dir() else entry_files(entry, real)
    proj = _projector(entry, real)
    return out + ([proj] if proj is not None else [])
