# SPDX-License-Identifier: AGPL-3.0-or-later
"""The link localm puts into a ComfyUI of the person's own: the folder
``custom_nodes/localm_model_paths``, whose start file has ComfyUI load
``<data>/localm_model_paths.yaml`` at every start, and ``<data>/comfy-own.json``, which
keeps where such links are, what was downloaded for that ComfyUI and whether localm has
started it with its model folders.

When a link is wanted is decided in :mod:`localm.media.comfy_own`; the uninstaller takes
the links away through this module.

Stdlib, :mod:`localm.models_folder` and :mod:`localm.storekit` only."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
from pathlib import Path
from typing import Optional

from localm.models_folder import COMFY_OWN_FILE, COMFY_PATHS_FILE
from localm.storekit import atomic_write, read_json_state

_INIT_FILE, _START_FILE = "__init__.py", "prestartup_script.py"
_INIT_TEXT = "# Written by LocaLM.\nNODE_CLASS_MAPPINGS = {}\n"
_START_TEXT = f"""# Written by LocaLM. Adds the model folders of LocaLM when this ComfyUI starts.
import os

DATA_FOLDER = {{folder}}
PATHS_FILE = os.path.join(DATA_FOLDER, "{COMFY_PATHS_FILE}")

if os.path.isfile(PATHS_FILE):
    from utils.extra_config import load_extra_path_config
    load_extra_path_config(PATHS_FILE)
"""
_DATA_FOLDER = re.compile(r"^DATA_FOLDER = (['\"].*['\"])$", re.M)


def same_path(a, b) -> bool:
    """Whether *a* and *b* are one path, by their spelling."""
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def same_folder(a, b) -> bool:
    """Whether *a* and *b* are one folder: by their spelling, or, when both are there, the
    same one reached through a link."""
    try:
        return same_path(a, b) or os.path.samefile(a, b)
    except OSError:
        return False


def link_folder(comfy) -> Path:
    """Where the link of the ComfyUI folder *comfy* (the one with ``main.py``) lies."""
    return Path(comfy) / "custom_nodes" / "localm_model_paths"


def link_owner(comfy) -> Optional[str]:
    """The data folder the link in *comfy* belongs to, None without a link. Raises OSError
    when it cannot be read."""
    try:
        text = (link_folder(comfy) / _START_FILE).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    found = _DATA_FOLDER.search(text)
    if not found:
        return None
    try:
        owner = ast.literal_eval(found.group(1))
    except (SyntaxError, ValueError):
        owner = None
    if not isinstance(owner, str):
        raise OSError(f"the data folder in {link_folder(comfy) / _START_FILE} cannot be read")
    return owner


def write_link(comfy, home) -> None:
    """Write the link to the data folder *home* into *comfy*, each file whole or not at
    all. Raises OSError, and leaves no link then."""
    folder = link_folder(comfy)
    folder.mkdir(exist_ok=True)
    try:
        atomic_write(folder / _INIT_FILE, _INIT_TEXT)
        atomic_write(folder / _START_FILE, _START_TEXT.format(folder=ascii(str(home))))
    except OSError:
        _take_away(folder)
        raise


def remove_link(comfy, home) -> bool:
    """Take the link of the data folder *home* out of *comfy*. True when there was one; a
    link of another data folder stays. Raises OSError."""
    owner = link_owner(comfy)
    if owner is None or not same_folder(owner, home):
        return False
    _take_away(link_folder(comfy))
    return True


def _take_away(folder: Path) -> None:
    """Remove localm's two files in *folder*, what Python compiled there, and the folder
    once nothing else is in it."""
    shutil.rmtree(folder / "__pycache__", ignore_errors=True)
    for name in (_INIT_FILE, _START_FILE):
        (folder / name).unlink(missing_ok=True)
    if not any(folder.iterdir()):
        folder.rmdir()


def read_state(home) -> dict:
    """``{"links": [ComfyUI folder, ...], "downloads": [path below comfyui-models, ...],
    "started": [ComfyUI folder that localm has started with its model folders, ...]}``."""
    value = read_json_state(Path(home) / COMFY_OWN_FILE, {})[0]
    return {"links": [], "downloads": [], "started": [], **(value if isinstance(value, dict) else {})}


def write_state(home, state: dict) -> None:
    atomic_write(Path(home) / COMFY_OWN_FILE, json.dumps(state, indent=2) + "\n")
