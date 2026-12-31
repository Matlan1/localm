# SPDX-License-Identifier: AGPL-3.0-or-later
"""Making a model from another one: converting a model whose weight types llama.cpp
cannot read (``gguf_repack``), in place or as a copy, and writing a sanitized copy. A
copy is written where localm may write (``registry.writable_folder``) and put on the
list. The CLI, the GUI and ``localm run`` all convert through here."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from ..debuglog import logger
from . import gguf_repack

# Registry keys that describe one file's contents, origin or adapter attachment, not
# carried to a copy.
_FILE_KEYS = ("sha256", "integrity", "integrity_ack", "copy_of", "mmproj", "base", "scale")
# Read from the chat template, which a sanitized copy can replace.
TEMPLATE_KEYS = ("tool_use", "context_length")


def _copy_name(base: str, suffix: str, reg: dict) -> str:
    candidate, n = f"{base}-{suffix}", 2
    while candidate in reg:
        candidate, n = f"{base}-{suffix}-{n}", n + 1
    return candidate


def register_copy(source: Path, copy: Path, suffix: str, name: Optional[str] = None,
                  drop: tuple = ()) -> str:
    """Put *copy*, made from the model file *source*, on the list as ``<name>-<suffix>``
    and return that name. The entry is that of *name*, else of a listed model with the
    file *source*, else what *copy* itself shows; the keys in *drop* are left out. It
    records the vision file *source* uses, also one only found beside it, and *source*
    as ``copy_of``. A *copy* that is on the list already keeps its name."""
    from localm.config import load_registry, update_registry

    from .. import models_folder
    from . import _entry_path
    from .registry import (_PROJECTOR_TYPES, _data_folder, _detect_local_model_type,
                           _gguf_model_stem, _sanitize_name, find_aliases_by_path,
                           find_sibling_mmproj, get_model_mmproj, logical_model_path)

    reg = load_registry()
    if name not in reg:
        known = find_aliases_by_path(source, reg)
        name = known[0] if known else None
    if name is not None:
        entry = {k: v for k, v in reg[name].items() if k not in _FILE_KEYS + tuple(drop)}
        base, vision = name, get_model_mmproj(name, reg=reg)
    else:
        model_type, meta = _detect_local_model_type(copy, is_gguf=True, is_hf=False)
        entry = {"model_type": model_type, **{k: v for k, v in meta.items() if v is not None}}
        base, vision = _sanitize_name(_gguf_model_stem(source)), find_sibling_mmproj(source)
    extra = {"copy_of": str(logical_model_path(source))}
    if vision and entry.get("model_type") in _PROJECTOR_TYPES:
        extra["mmproj"] = str(logical_model_path(Path(vision)))
    for other, data in reg.items():
        path = _entry_path(data)
        if path and Path(path).resolve() == copy.resolve():
            def _complete(current: dict, listed: str = other) -> None:
                for key, value in extra.items():
                    current[listed].setdefault(key, value)

            update_registry(_complete)
            return other
    added = {}

    def _add(reg: dict) -> None:
        new = _copy_name(base, suffix, reg)
        reg[new] = {**entry, **extra, "path": str(logical_model_path(copy)), "source": "local"}
        added["name"] = new

    update_registry(_add)
    models_folder.forget(_data_folder(), copy)
    return added["name"]


def _scan(name: str) -> None:
    from . import model_scan

    try:
        model_scan.scan_registered([name])
    except Exception:  # noqa: BLE001 - the conversion succeeded; the scan is reported as not done.
        logger.warning("the integrity scan of %s did not run", name, exc_info=True)


def convert_registered(name: str, mode: str, cancel=None,
                       announce: Optional[Callable[[str], None]] = None,
                       progress: Optional[Callable[[int, int], None]] = None) -> str:
    """Convert the registered model *name* and return the name of the model that
    can be loaded: *name* itself for *mode* ``in_place``, the registered copy
    for ``copy``. The result is scanned like a newly added file.

    The other arguments and what it raises are
    :func:`gguf_repack.convert_to_copy`'s; ConversionImpossible also when *name*
    has no file."""
    from localm.config import load_registry

    from . import _entry_path, placing
    from .registry import forget_stored_digest, may_delete

    if mode not in gguf_repack.MODES:
        raise ValueError(f"mode must be one of {', '.join(gguf_repack.MODES)}")
    entry = load_registry().get(name)
    path = _entry_path(entry) if isinstance(entry, dict) else None
    if not isinstance(entry, dict) or not path:
        raise gguf_repack.ConversionImpossible(f"{name} has no model file")
    source = Path(path)
    if mode == "in_place":
        own = may_delete(source)
        gguf_repack.convert_in_place(source, cancel, announce, progress)
        for part in gguf_repack._parts(source):
            forget_stored_digest(part)
            if own:
                placing.note_own(part)
        result = name
    else:
        copy = gguf_repack.convert_to_copy(source, cancel, announce, progress)
        result = register_copy(source, copy, "Q2_0", name)
    _scan(result)
    return result


def convert_path_to_copy(source: Path, cancel=None,
                         announce: Optional[Callable[[str], None]] = None,
                         progress: Optional[Callable[[int, int], None]] = None) -> tuple[str, Path]:
    """Convert the GGUF file *source* that is named by its path into a copy, put that on
    the list and scan it; ``(name, path)`` of the copy. Arguments and what it raises are
    :func:`gguf_repack.convert_to_copy`'s."""
    copy = gguf_repack.convert_to_copy(source, cancel, announce, progress)
    name = register_copy(source, copy, "Q2_0")
    _scan(name)
    return name, copy


def sanitized_copy_path(source: Path, folder: Path, number: int = 1) -> Path:
    """The name of the sanitized copy of *source* in *folder*; *number* 2 and up adds
    ``-<number>``."""
    mark = ".sanitized" if number == 1 else f".sanitized-{number}"
    return folder / (source.stem + mark + ".gguf")


def write_sanitized_copy(source: Path, chat_template: Optional[str],
                         replace_template: bool) -> Path:
    """Write the sanitized copy of the single-file GGUF *source* where localm may write,
    under the first name no file and no listed model has, note it as localm's and return
    its path. A sanitized copy that is already there, or beside *source*, with the same
    content and not listed as made from another file is returned instead. Raises what :func:`~.gguf.write_gguf_sanitized`
    raises."""
    import filecmp
    import os

    from localm.config import load_registry

    import localm.model_manager as _mm

    from . import _entry_path, placing
    from .gguf import write_gguf_sanitized
    from .registry import logical_model_path, writable_folder

    source = Path(source)
    _mm.ensure_dirs()
    folder = writable_folder(source)
    listed = gguf_repack._listed_files()
    number = 0
    while True:
        number += 1
        target = sanitized_copy_path(source, folder, number)
        if gguf_repack._is_taken(target, listed):
            continue
        gguf_repack._remove_unfinished(folder, [target.name])
        try:
            write_gguf_sanitized(source, target, chat_template=chat_template,
                                 replace_template=replace_template)
        except (FileExistsError, ValueError):
            if os.path.lexists(target):
                continue
            raise
        earlier = [sanitized_copy_path(source, folder, n) for n in range(1, number)]
        if folder.resolve() != source.parent.resolve():
            n = 1
            while (beside := sanitized_copy_path(source, source.parent, n)).is_file():
                earlier.append(beside)
                n += 1
        made_from = str(logical_model_path(source))
        of_others = {Path(p).resolve() for e in load_registry().values()
                     if isinstance(e, dict) and e.get("copy_of") not in (None, made_from)
                     and (p := _entry_path(e))}
        for copy in earlier:
            if (copy.is_file() and copy.resolve() not in of_others
                    and filecmp.cmp(copy, target, shallow=False)):
                target.unlink()
                return copy
        placing.note_own(target)
        return target
