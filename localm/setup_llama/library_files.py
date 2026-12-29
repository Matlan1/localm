# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which files of an extracted build are installed into the runtime lib dir:
the llama/ggml libraries, the ROCm BLAS kernel data, and the license text.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

from localm.debuglog import logger

import localm.setup_llama as _sl

def _is_wanted(f: Path) -> bool:
    """Whether to copy *f*: the loadable library, its ggml deps, and the runtime
    libraries - matched by platform-appropriate naming (incl. versioned .so.N).

    LIBRARIES ONLY, NEVER EXECUTABLES. localm loads the native runtime in-process
    through ctypes and never shells out to a bundled binary, so the upstream
    archives' ~49 command-line tools (llama-cli, llama-server, llama-bench,
    ggml-rpc-server, ...) were dead weight in every Windows install.

    Verified before removing them, rather than inferred from their names:
      * no subprocess call anywhere in localm reaches the runtime binary dir -
        the only executables it ever runs are nvidia-smi, sys.executable and
        uv/pip;
      * no documented workflow in docs/ or README tells a user to run one;
      * nothing in setup-llama or doctor invokes one (both isolate via a plain
        python subprocess).

    THE DECIDING EVIDENCE IS THE PLATFORM ASYMMETRY: the darwin and Linux
    branches below have ALWAYS matched libraries only (.dylib / .so), so those
    archives' extensionless `llama-cli` and friends were never copied and those
    installs have never carried a single bundled executable. Windows was the
    lone outlier. Dropping .exe makes it agree with the platforms that already
    demonstrate the product does not need them.

    Libraries are kept WHOLESALE - a .dll may be an OS-resolved link dependency
    of ggml-hip/llama rather than something localm opens by name
    (amd_comgr, rocblas, hipblaslt, rocsolver, origami, rocm_kpack all are), so
    proving one unused would need a link-graph walk. Unproven means keep: a
    retained stray file costs disk, a removed dependency costs a broken install
    on hardware nobody here can test.

    Incidentally removes ggml-rpc-server.exe, which carries a critical
    unauthenticated-RCE advisory in its own component (CVE-2026-34159, fixed in
    the build we ship). localm never ran it, so this is not a vulnerability fix -
    but an unnecessary network daemon has no business in the install directory of
    an offline-first app.
    """
    n = f.name.lower()
    if sys.platform == "win32":
        return n.endswith(".dll")
    if sys.platform == "darwin":
        return n.endswith(".dylib")
    return ".so" in n          # libfoo.so and libfoo.so.1


# rocBLAS and hipBLASLt (ROCm's vendor BLAS libraries) resolve their GPU-arch-
# specific GEMM kernels ("Tensile" library) at RUNTIME from a "<name>/library/"
# data directory sitting next to their DLL - the kernels are NOT linked into the
# DLL itself. That data is pure .dat/.hsaco/.co files, so _is_wanted() (by
# design: it must not copy the source tree's .py/.md/etc) never matches them,
# and _copy_binaries' flat `target / f.name` copy would lose their required
# subdirectory layout even if it did. The result: every ROCm/HIP provision
# (amd-rocm auto-detect, or --from/--url pointed at the identical archive)
# silently shipped rocblas.dll/hipblaslt.dll with NO kernel data at all. Nothing
# failed at provision time - ggml's own hand-written HIP kernels cover ordinary
# chat decode - so this went undetected until a workload that dispatches a GEMM
# through Tensile (the embedder's non-causal batch encode) hit it: rocBLAS
# fails to init its Tensile host and hard-crashes the native process outright
# (uncatchable from Python - the whole reason the embedder load/embed calls run
# in an isolated child, see inference/embedder.py). The lemonade-sdk gfx103X
# archives ship a complete rocblas/library/ including gfx1030 kernels; the data
# was always in the archive, just dropped on the way in.
#
# The current gfx103X archive carries no hipblaslt/library/ at all, and that is
# not a regression to chase: the hipblaslt data an earlier archive carried held
# gfx1100 kernels only, so this target never had usable data. Both names stay
# listed because the same code provisions the gfx110X/gfx120X archives too, and
# a missing directory is already a no-op here.
#
# ".kpack" holds the ROCm kernel packs (blas_lib_<gfx>.kpack and friends) that
# rocm_kpack resolves from beside the libraries; it is copied and cleared the
# same way.
_BLAS_LIBRARY_DIRS = ("rocblas", "hipblaslt", ".kpack")


# The folder of a runtime that holds the ROCm libraries localm adds to the
# upstream Windows hip build (hip_libraries.py), in the layout of AMD's wheel:
# the DLLs in "<dir>/bin", rocBLAS's kernel data in "<dir>/bin/rocblas/library",
# the kernel packs in "<dir>/.kpack". rocBLAS reads its kernel packs from
# "../.kpack" relative to its own DLL, so its DLL stays in "<dir>/bin".
HIP_LIBRARIES_DIR = "rocm"

# Written into HIP_LIBRARIES_DIR last, once every file of the set is in place:
# which ROCm release and GPU kernels it holds. A folder without it is not used.
HIP_LIBRARIES_MARKER = ".localm-hip-libraries"


# Every subfolder of a runtime folder that belongs to the runtime: cleared with
# it, checked for files in use, and replaced as a whole by an update.
RUNTIME_SUBDIRS = (*_BLAS_LIBRARY_DIRS, HIP_LIBRARIES_DIR)


# Of those, the ones whose kernel data is genuinely REQUIRED by an install that
# ships the matching vendor library. Only rocblas:
#   * rocblas WITHOUT its Tensile data hard-crashes the native process on the
#     first GEMM dispatched through it (the embedder's batch encode) - the
#     uncatchable crash documented above.
#   * hipblaslt is present as a library and has NO kernel directory at all on
#     the shipped gfx103X archive, and that install is healthy. The hipblaslt
#     data an earlier archive carried held gfx1100 kernels only, so this target
#     never had usable data to lose.
# So requiring a hipblaslt directory would fire on every healthy gfx103X install:
# a check that cries wolf on the normal case is worse than no check, because it
# trains people to ignore it. If a gfx110X/gfx120X user ever reports a hipblaslt
# Tensile crash, add it here with that evidence.
_BLAS_DIRS_REQUIRING_KERNELS = ("rocblas",)


def _has_vendor_library(target: Path, name: str) -> bool:
    """True when *target* holds the shared library for BLAS vendor *name*.

    Matches both naming conventions because the archives use both, on the same
    platform: the b1307 Windows build ships `rocblas.dll` AND `libhipblaslt.dll`.
    Covers `.so` version suffixes (librocblas.so.4) the same way _is_wanted does."""
    for f in target.iterdir():
        if not f.is_file():
            continue
        stem = f.name.lower()
        if stem.startswith("lib"):
            stem = stem[3:]
        if stem.startswith(name + "."):
            return True
    return False


def blas_kernel_problems(target: Path) -> list[str]:
    """Human-readable problems with the BLAS kernel data in a provisioned runtime.

    Empty list means nothing to report, INCLUDING for every non-ROCm backend: the
    check is keyed on whether the install actually ships the vendor library, so a
    vulkan / cuda / cpu / metal install has nothing to match and is silently fine.
    No platform test and no backend marker is consulted - the marker is written
    last during a provision, so a half-finished install can be missing it exactly
    when this check matters most.

    Scope: this catches "the library is installed but its runtime
    kernel data is not", which is the SILENT failure - provisioning succeeds, chat
    works, and the crash arrives later on the first Tensile GEMM. It does not try
    to catch a missing library, because that one already fails loudly at load."""
    problems: list[str] = []
    try:
        if not target.is_dir():
            return problems
        hip_bin = target / HIP_LIBRARIES_DIR / "bin"
        for lib_dir in (target, hip_bin):
            if not lib_dir.is_dir():
                continue
            where = "" if lib_dir == target else f"{HIP_LIBRARIES_DIR}/bin/"
            for name in _BLAS_DIRS_REQUIRING_KERNELS:
                if not _sl._has_vendor_library(lib_dir, name):
                    continue
                d = lib_dir / name
                if not d.is_dir():
                    problems.append(f"{name} is installed but its {where}{name}/ kernel "
                                    f"directory is missing entirely")
                    continue
                n = sum(1 for p in d.rglob("*") if p.is_file())
                if n == 0:
                    problems.append(f"{name} is installed but its {where}{name}/ kernel "
                                    f"directory is empty")
        if _sl._has_vendor_library(target, "rocm_kpack"):
            # Kernel packs are read from beside the libraries that carry them:
            # the runtime folder's own, or the HIP_LIBRARIES_DIR tree's.
            hip_tree = hip_bin.is_dir()
            packs = target / HIP_LIBRARIES_DIR / ".kpack" if hip_tree else target / ".kpack"
            if not packs.is_dir() or not any(p.is_file() for p in packs.rglob("*.kpack")):
                where = f"{HIP_LIBRARIES_DIR}/" if hip_tree else ""
                problems.append(f"rocm_kpack is installed but its {where}.kpack/ kernel "
                                "pack directory is missing or empty")
    except OSError as e:
        # Cannot read the install: say so rather than returning "no problems",
        # which is what an unreadable directory would otherwise look like.
        problems.append(f"could not inspect BLAS kernel data: {e}")
    return problems


KERNEL_PACKS_MARKER = ".localm-kernel-packs"


def kernel_packs_missing(target: Path) -> bool:
    """True when *target* holds the rocm_kpack library but no ``.kpack/`` kernel
    pack, and was provisioned by a localm that did not copy kernel packs (no
    ``KERNEL_PACKS_MARKER``). False for every runtime without rocm_kpack and
    when *target* cannot be read. Never raises."""
    try:
        if not target.is_dir() or not _sl._has_vendor_library(target, "rocm_kpack"):
            return False
        if (target / KERNEL_PACKS_MARKER).is_file():
            return False
        packs = target / ".kpack"
        return not (packs.is_dir() and any(p.is_file() for p in packs.rglob("*.kpack")))
    except OSError:
        return False


def _copy_blas_library_dirs(src_dir: Path, target: Path) -> int:
    """Copy any of ``_BLAS_LIBRARY_DIRS`` found under *src_dir* into *target*,
    preserving their internal directory structure (unlike _copy_binaries' flat
    DLL copy - rocBLAS/hipBLASLt resolve this data by RELATIVE PATH, not by
    file name, so flattening it would be as useless as dropping it). Searches
    one level of nesting too, in case an archive wraps its contents in a single
    top-level folder. Returns the number of files copied."""
    n = 0
    for name in _BLAS_LIBRARY_DIRS:
        src = src_dir / name
        if not src.is_dir():
            nested = list(src_dir.glob(f"*/{name}"))
            src = nested[0] if nested else None
        if not src or not src.is_dir():
            continue
        dest_root = target / name
        for f in src.rglob("*"):
            if not f.is_file():
                continue
            out = dest_root / f.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out)
            n += 1
    return n


# Fallback notice written next to the bundled binaries when the upstream archive
# ships no LICENSE file, so a release never redistributes the MIT-licensed
# llama.cpp/ggml binaries without their license text (MIT requires it).
_LLAMA_CPP_MIT_NOTICE = """MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


_LICENSE_NAME_PREFIXES = ("license", "licence", "copying", "notice")

# The name of llama.cpp's own MIT license text in a runtime folder.
LLAMA_CPP_LICENSE = "LICENSE.llama-cpp"

_LICENSE_TEXT_SUFFIXES = (".txt", ".md", ".rst")


def _license_dest_name(name: str) -> str:
    """The name an upstream license file *name* gets in the runtime folder: a
    bare ``LICENSE`` / ``COPYING`` (any case, optionally ``.txt``/``.md``/``.rst``)
    is llama.cpp's own and becomes :data:`LLAMA_CPP_LICENSE`; a qualified one
    keeps its qualifier (``LICENSE-LLVM-OpenMP`` -> ``LICENSE.llvm-openmp``).
    ``NOTICE`` files become ``NOTICE.llama-cpp`` / ``NOTICE.<qualifier>``."""
    low = name.lower()
    kind = "NOTICE" if low.startswith("notice") else "LICENSE"
    for prefix in _LICENSE_NAME_PREFIXES:
        if low.startswith(prefix):
            low = low[len(prefix):]
            break
    for suffix in _LICENSE_TEXT_SUFFIXES:
        if low.endswith(suffix):
            low = low[:-len(suffix)]
            break
    qualifier = re.sub(r"[^a-z0-9]+", "-", low).strip("-")
    return f"{kind}.{qualifier or 'llama-cpp'}"


def _place_license_file(src: Path, target: Path, base: str) -> bool:
    """Copy *src* into *target* as *base*, or as ``<base>.1``, ``<base>.2`` ...
    when that name already holds a different text. A name that already holds the
    same bytes is left as it is. An existing file is never overwritten. Returns
    True when *src*'s text is in *target* afterwards. Raises ``OSError``."""
    data = src.read_bytes()
    i = 0
    while True:
        dest = target / (base if i == 0 else f"{base}.{i}")
        if not dest.exists():
            shutil.copy2(src, dest)
            return True
        if dest.is_file() and dest.read_bytes() == data:
            return True
        i += 1


def _copy_license_files(src_dir: Path, target: Path) -> int:
    """Copy the license and notice files of *src_dir* into *target*, each under
    the name :func:`_license_dest_name` gives it (a bare ``LICENSE`` deeper than
    the shallowest library is named after its folder instead, as it belongs to
    something vendored there), without overwriting a license
    file already in *target* (one placed by an earlier archive into the same
    folder). Then writes the bundled llama.cpp/ggml MIT notice as
    :data:`LLAMA_CPP_LICENSE` when *target* has no such file. Returns the number
    of files written."""
    files = [f for f in src_dir.rglob("*") if _safe_is_file(f)]
    found = sorted((f for f in files
                    if any(f.name.lower().startswith(k) for k in _LICENSE_NAME_PREFIXES)),
                   key=lambda f: (len(f.relative_to(src_dir).parts), str(f)))
    bin_depth = min((len(f.relative_to(src_dir).parts) for f in files if _is_wanted(f)),
                    default=None)
    written = 0
    for f in found:
        base = _license_dest_name(f.name)
        depth = len(f.relative_to(src_dir).parts)
        if (base.endswith(".llama-cpp") and bin_depth is not None and depth > bin_depth):
            folder = re.sub(r"[^a-z0-9]+", "-", f.parent.name.lower()).strip("-")
            base = f"{base.rsplit('.', 1)[0]}.{folder or 'vendor'}"
        try:
            if _place_license_file(f, target, base):
                written += 1
        except OSError as e:
            logger.warning("could not copy the license file %s into %s: %s", f, target, e)
    if not (target / LLAMA_CPP_LICENSE).exists():
        (target / LLAMA_CPP_LICENSE).write_text(_LLAMA_CPP_MIT_NOTICE, encoding="utf-8")
        written += 1
    return written


def _safe_is_file(f: Path) -> bool:
    try:
        return f.is_file()
    except OSError:
        return False


def _put_library(f: Path, dest: Path) -> None:
    """Put the library *f* down as *dest*. A link to a library beside it
    (``libllama.so -> libllama.so.1``) stays such a link; any other link, one on
    Windows and one the drive of *dest* cannot hold become a copy of the file they
    lead to. Raises ``OSError``."""
    dest.unlink(missing_ok=True)
    if f.is_symlink() and sys.platform != "win32":
        to = os.readlink(f)
        if to == os.path.basename(to) and _is_wanted(f.with_name(to)):
            try:
                os.symlink(to, dest)
                return
            except OSError as e:
                logger.debug("%s is put down as a copy: this drive holds no link (%s)", dest.name, e)
    shutil.copy2(f, dest)


def _copy_binaries(src_dir: Path, target: Path) -> int:
    """Copy the llama/ggml/runtime libraries from *src_dir* (recursively) into
    *target*, links as :func:`_put_library` says. Returns the number of files and
    links put down."""
    n = 0
    for f in src_dir.rglob("*"):
        if f.is_file() and _is_wanted(f):
            _put_library(f, target / f.name)
            n += 1
    # rocBLAS/hipBLASLt Tensile kernel data (see _BLAS_LIBRARY_DIRS) - a no-op
    # on every non-ROCm backend, since src_dir then has no rocblas/hipblaslt dir.
    n += _copy_blas_library_dirs(src_dir, target)
    if n and _sl._has_vendor_library(target, "rocm_kpack"):
        (target / KERNEL_PACKS_MARKER).write_text("1\n", encoding="utf-8")
    # MIT requires the license to accompany the binaries; capture it (or a
    # bundled fallback) alongside them whenever we actually placed binaries.
    if n:
        _copy_license_files(src_dir, target)
    return n
