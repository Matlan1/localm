# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where ROCm libraries lie on this machine, and whether the ones the Linux
``hip`` llama.cpp build links can be loaded. Standard library only: the runtime
loader, :mod:`localm.hwdetect` and the graphical installer (which runs on a Python
without localm's packages) share it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

#: The libraries the pinned Linux ``hip`` build links: AMD's ROCm 7 and newer ship
#: them under these names. See test_the_linux_hip_build_facts_name_the_pinned_tag.
HIP_LINUX_LIBRARIES = ("libamdhip64.so.7", "librocblas.so.5", "libhipblas.so.3")

OPT_ROCM = Path("/opt/rocm")  # hygiene-ok: generic ROCm system path

_LOAD_LIMIT_S = 10

_LOAD_CODE = """
import ctypes, os, sys
folders = sys.argv[1].split(os.pathsep) if sys.argv[1] else []
for name in sys.argv[2:]:
    for path in [name] + [os.path.join(d, name) for d in folders]:
        try:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            break
        except OSError:
            continue
    else:
        sys.exit(3)
"""


def _site_dirs(venv: Optional[Path]) -> list:
    """The package folders of the venv at *venv*, or, when None, the ones this interpreter
    imports from, in that order: also those a ``.pth`` file adds, as in the environment an
    update tries a new version in."""
    if venv is not None:
        return [Path(venv) / "Lib" / "site-packages",
                *Path(venv).glob("lib/python3.*/site-packages")]
    roots = []
    try:
        import site
        roots += [Path(p) for p in (*site.getsitepackages(), site.getusersitepackages()) if p]
    except Exception:
        pass
    roots.append(Path(sys.prefix) / "Lib" / "site-packages" if sys.platform == "win32"
                 else Path(sys.prefix) / "lib")
    return list(dict.fromkeys(roots + [Path(p) for p in sys.path if os.path.isabs(p)]))


def rocm_runtime_dirs(venv: Optional[Path] = None) -> list[Path]:
    """ROCm runtime library directories: the rocm-sdk wheels in the venv at *venv*
    (default: this interpreter's), plus ``/opt/rocm`` on Linux. These hold
    amdhip64/rocblas/hipblas and the other libraries a HIP-linked llama build needs
    at load time. Globbed (not hardcoded) so any gfx target's package is picked up; one in
    two package folders counts where it is imported from."""
    found: list[Path] = []
    named = set()
    subdirs = (("_rocm_sdk_*/bin",) if sys.platform == "win32"
               else ("_rocm_sdk_*/lib", "_rocm_sdk_*/lib64"))
    for root in _site_dirs(venv):
        for pat in subdirs:
            try:
                for d in sorted(root.glob(pat)):
                    if d.parts[-2:] not in named and d.is_dir():
                        named.add(d.parts[-2:])
                        found.append(d)
            except OSError:
                continue
    if sys.platform.startswith("linux"):
        for sys_dir in (OPT_ROCM / "lib", OPT_ROCM / "lib64"):
            try:
                if sys_dir.is_dir():
                    found.append(sys_dir)
            except OSError:
                continue
    return found


def open_libraries(folder: Path) -> list[str]:
    """On Linux, open those of AMD's libraries that the libraries in *folder* need and the
    system itself does not find, from :func:`rocm_runtime_dirs`: a program looks for the
    libraries of another one only in folders known when it was started, or among the open
    ones. Returns what could not be opened. Does nothing on another system."""
    if not sys.platform.startswith("linux"):
        return []
    import ctypes

    from localm.elf_deps import needed_libraries
    folders, failed = rocm_runtime_dirs(), []
    for name in dict.fromkeys(n for p in sorted(folder.glob("*.so*")) for n in needed_libraries(p)):
        path = next((d / name for d in folders if (d / name).is_file()), None)
        if path is None or (folder / name).exists():
            continue
        try:
            ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            try:
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
            except OSError as e:
                failed.append(str(e))
    return failed


def hip_libraries_load(venv: Optional[Path] = None) -> bool:
    """Whether every one of :data:`HIP_LINUX_LIBRARIES` loads, by its name or from
    :func:`rocm_runtime_dirs`, tried in a child interpreter. True as well when the
    child gives no answer within its time limit or cannot be started."""
    folders = ":".join(str(d) for d in rocm_runtime_dirs(venv))
    try:
        r = subprocess.run([sys.executable, "-I", "-c", _LOAD_CODE, folders, *HIP_LINUX_LIBRARIES],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=_LOAD_LIMIT_S)
    except (OSError, subprocess.SubprocessError):
        return True
    return r.returncode != 3


def installed_rocm_version() -> str:
    """The version of the ROCm in ``/opt/rocm`` as "major.minor" (``6.4``), or ""
    when its version file cannot be read."""
    try:
        text = (OPT_ROCM / ".info" / "version").read_text(encoding="ascii", errors="replace")
    except OSError:
        return ""
    parts = text.strip().split("-")[0].split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 and all(p.isdigit() for p in parts[:2]) else ""
