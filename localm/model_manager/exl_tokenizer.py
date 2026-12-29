# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ``tokenizer.json`` files the ExLlama plugin builds for model folders that hold only a
``tokenizer.model``: where they lie, which model folders use each, and when it goes. They
lie in the plugin's own folder, which uninstalling the plugin removes."""

from __future__ import annotations

import shutil
from pathlib import Path

from localm import config
from localm.debuglog import logger

#: The file in a built folder that lists the model folders using it, one per line.
OWNERS = "models.txt"


def cache_root() -> Path:
    """A folder of the plugin's own environment folder (``own_env.env_root``)."""
    return config.home_dir() / "envs" / "exllama" / "tokenizers"


def _lock(root: Path):
    from filelock import FileLock
    return FileLock(str(root / ".lock"))


def _owners(folder: Path) -> list[str]:
    try:
        return [line for line in (folder / OWNERS).read_text(encoding="utf-8").splitlines() if line]
    except OSError:
        return []


def record(built: Path, model_folder) -> None:
    """Note that *model_folder* uses the built folder *built*."""
    model = str(Path(model_folder).resolve())
    with _lock(built.parent):
        owners = _owners(built)
        if model not in owners:
            (built / OWNERS).write_text("".join(f"{o}\n" for o in [*owners, model]), encoding="utf-8")


def forget(model_folder) -> None:
    """Drop what was built for *model_folder* and no other model uses. A folder that cannot
    be removed is logged."""
    root = cache_root()
    if not root.is_dir():
        return
    model = str(Path(model_folder).resolve())
    try:
        with _lock(root):
            for built in [p for p in root.iterdir() if p.is_dir()]:
                owners = _owners(built)
                if model not in owners:
                    continue
                left = [o for o in owners if o != model]
                if left:
                    (built / OWNERS).write_text("".join(f"{o}\n" for o in left), encoding="utf-8")
                else:
                    shutil.rmtree(built)
    except OSError as e:
        logger.warning("the built tokenizer of %s was not removed: %s", model, e)
