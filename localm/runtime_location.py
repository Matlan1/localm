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

from pathlib import Path
from typing import Optional

PACKAGE = "localm_llama_runtime"
LOADABLE_LIBS = ("llama.dll", "libllama.so", "libllama.dylib")

#: The file in the runtime folder that records which backend is installed
#: (``setup_llama.runtime_dir`` writes it and documents its format).
BACKEND_MARKER = ".localm-backend"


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


def installed_record() -> tuple:
    """``(backend, family)`` of the runtime installed here, from its marker:
    ``("amd-rocm", "gfx120x")``. The family is "" when none is recorded; both are ""
    when no runtime is installed or its marker cannot be read. Never raises."""
    try:
        folder = provisioned_lib_dir()
        parts = (folder / BACKEND_MARKER).read_text(encoding="utf-8").split() if folder else []
    except (OSError, ImportError, AttributeError, TypeError, ValueError):
        return "", ""
    family = next((p[4:] for p in parts[1:] if p.startswith("for=")), "")
    return (parts[0], family) if parts else ("", "")
