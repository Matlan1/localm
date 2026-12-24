# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where the native llama.cpp runtime of this install lives.

One answer for everything that installs, replaces, checks or loads the runtime
(setup-llama, the updater, the loader, doctor, the settings route): the
``runtime/localm_llama_runtime/lib`` folder of the install root, the folder that
holds this ``localm`` package. A pip install has no ``runtime`` folder beside
its package; there the folder of the installed ``localm_llama_runtime`` wheel is
the answer. Imports nothing of localm.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple, Optional

PACKAGE = "localm_llama_runtime"
LOADABLE_LIBS = ("llama.dll", "libllama.so", "libllama.dylib")

#: The file in the runtime folder that records which backend is installed
#: (``setup_llama.runtime_dir`` writes it and documents its format).
BACKEND_MARKER = ".localm-backend"

#: The file beside it that records the backend the user chose while a different one
#: is installed (written and documented there too).
CHOICE_MARKER = ".localm-backend-choice"

# Whether a graphics card was there when the runtime was chosen (``card_family.read_cards``).
CARDS_RECORD = ".localm-backend-cards"


class Installed(NamedTuple):
    """The runtime installed here: its ``backend`` ("custom" for a build the user
    supplied), the card ``family`` it was made for, and the backend the user chose
    when that is another one (``choice``). "" for what is not recorded."""
    backend: str = ""
    family: str = ""
    choice: str = ""


def install_root() -> Path:
    """The folder that holds the ``localm`` package this process runs."""
    return Path(__file__).resolve().parents[1]


def runtime_lib_dir() -> Path:
    """The runtime folder of this install: ``<install root>/runtime/localm_llama_runtime/lib``
    when the install root holds that package folder, else the ``lib`` folder of the
    imported ``localm_llama_runtime`` package (a pip install). Raises ImportError
    when neither exists, and AttributeError or TypeError for a package without a
    usable ``LIB_DIR``. The folder need not exist yet."""
    own = install_root() / "runtime" / PACKAGE
    if own.is_dir():
        return own / "lib"
    import localm_llama_runtime
    return Path(localm_llama_runtime.LIB_DIR)


def provisioned_lib_dir() -> Optional[Path]:
    """:func:`runtime_lib_dir` when it holds a loadable llama library, else None
    (not set up yet). Raises as :func:`runtime_lib_dir` does."""
    d = runtime_lib_dir()
    return d if any((d / name).exists() for name in LOADABLE_LIBS) else None


def installed_record() -> Installed:
    """What the markers in the runtime folder say about the runtime installed here;
    an empty :class:`Installed` when none is installed or its marker cannot be read.
    Never raises."""
    try:
        folder = provisioned_lib_dir()
        if folder is None:
            return Installed()
        parts = (folder / BACKEND_MARKER).read_text(encoding="utf-8").split()
    except (OSError, ImportError, AttributeError, TypeError, ValueError):
        return Installed()
    if not parts:
        return Installed()
    family = next((p[4:] for p in parts[1:] if p.startswith("for=")), "")
    try:
        choice = json.loads((folder / CHOICE_MARKER).read_text(encoding="utf-8"))["requested"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        choice = ""
    if not isinstance(choice, str) or choice == parts[0]:
        choice = ""
    return Installed(parts[0], family, choice)
