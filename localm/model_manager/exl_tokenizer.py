# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ``tokenizer.json`` files the ExLlama plugin builds for model folders that hold only a
``tokenizer.model``: where they lie and when they go. They lie in the plugin's own folder,
which uninstalling the plugin removes."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from localm import config
from localm.debuglog import logger

def cache_root() -> Path:
    """A folder of the plugin's own environment folder (``own_env.env_root``)."""
    return config.home_dir() / "envs" / "exllama" / "tokenizers"


def folder_of(model_folder) -> Path:
    """The folder holding what is built for *model_folder*, one folder per content of its
    source files."""
    return cache_root() / hashlib.sha256(str(Path(model_folder).resolve()).encode()).hexdigest()[:32]


def forget(model_folder) -> None:
    """Drop what was built for *model_folder*. A folder that cannot be removed is logged."""
    built = folder_of(model_folder)
    try:
        if built.is_dir():
            shutil.rmtree(built)
    except OSError as e:
        logger.warning("the built tokenizer of %s was not removed: %s", model_folder, e)
