# SPDX-License-Identifier: AGPL-3.0-or-later
"""Readies the ExLlama plugin's own packages (the folder ``localm.plugins.own_env``
builds) and the process that uses them. Imported from its file under a private module
name, so it uses absolute imports only.

:func:`finish` runs once at install: on a Linux with glibc older than 2.35 it gives
ExLlama's libraries the older names of two vector maths functions and builds a small
library that supplies them, and it puts a newer libstdc++ beside them where the system's
is too old. :func:`prepare` runs in the worker process before torch is imported.
Triton, which ExLlama's kernels use, compiles small C parts when it first runs them;
:func:`prepare` points it at the compiler the folder holds (zig), so the system needs none.
"""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
import sysconfig
from pathlib import Path

from localm.debuglog import logger

#: The folder inside the environment holding what an older Linux needs.
COMPAT = "localm-compat"
SHIM = "libexllama-mvec.so"
#: The glibc ExLlamaV3's ready-made library asks for, and the two functions it asks it for.
_WANTS_GLIBC = (2, 35)
_MVEC = ("_ZGVbN4v_tanhf", "_ZGVbN4v_erff")
_SHIM_SOURCE = "#include <math.h>\n#include <immintrin.h>\n" + "".join(
    f"__m128 {name}(__m128 x){{ float v[4]; _mm_storeu_ps(v, x); "
    f"for (int i = 0; i < 4; i++) v[i] = {name.rpartition('_')[2]}(v[i]); return _mm_loadu_ps(v); }}\n"
    for name in _MVEC)
_CHECK = ("import sys, importlib.util as u; s = u.spec_from_file_location('envsetup', sys.argv[1]); "
          "m = u.module_from_spec(s); s.loader.exec_module(m); m.prepare(sys.argv[2], sys.argv[3]); "
          "import torch, triton, exllamav2, exllamav3")


def _cache_dir() -> Path:
    from localm import config
    return config.cache_dir() / "exllama"


def _libcuda() -> str:
    """The 64-bit ``libcuda.so.1`` of the NVIDIA driver. Raises RuntimeError without one."""
    listed = subprocess.run(["/sbin/ldconfig", "-p"], capture_output=True, text=True, check=False).stdout
    for line in listed.splitlines():
        if line.strip().startswith("libcuda.so.1 ") and "x86-64" in line:
            return line.split("=>")[1].strip()
    raise RuntimeError("libcuda.so.1 of the NVIDIA driver was not found")


def _zig_command(folder: str) -> tuple[list, dict]:
    """The argv start and environment that run the zig compiler held in *folder*."""
    env = dict(os.environ)
    env["PYTHONPATH"] = folder
    env["ZIG_GLOBAL_CACHE_DIR"] = env["ZIG_LOCAL_CACHE_DIR"] = str(_cache_dir() / "zig")
    return [sys.executable, "-P", "-m", "ziglang", "cc"], env


def _triton_build(folder: str):
    """``triton.knobs.build.impl`` that compiles with the zig of *folder*."""
    def build(name, src, srcdir, library_dirs, include_dirs, libraries):
        target = os.path.join(srcdir, name + sysconfig.get_config_var("EXT_SUFFIX"))
        command, env = _zig_command(folder)
        command += [src, "-O3", "-shared", "-fPIC", "-Wno-psabi", "-o", target]
        command += [_libcuda() if lib == "cuda" else f"-l{lib}" for lib in libraries]
        command += [f"-L{path}" for path in library_dirs]
        command += [f"-I{path}" for path in (*include_dirs, srcdir, sysconfig.get_paths()["include"]) if path]
        done = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"compiling Triton's {name} failed: {done.stderr[-2000:]}")
        return target
    return build


def prepare(folder: str, cache: str = "") -> None:
    """Make this process import the packages of *folder*: it goes first on ``sys.path``,
    the libraries an older Linux needs are loaded, and Triton compiles with the folder's
    zig into *cache* (the data dir when empty). Call before torch is imported."""
    cache_dir = Path(cache) if cache else _cache_dir()
    sys.path.insert(0, folder)
    os.environ["TRITON_CACHE_DIR"] = str(cache_dir / "triton")
    compat = Path(folder) / COMPAT
    from localm import elf_deps
    for library in (compat / elf_deps.LIBSTDCXX, compat / SHIM):
        if library.is_file():
            ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
    from triton import knobs
    knobs.build.impl = _triton_build(folder)


def _older_than(version: str, limit: tuple) -> bool:
    try:
        return tuple(int(part) for part in version.split(".")[:2]) < limit
    except ValueError:
        return False


def finish(folder: Path, say) -> None:
    """Adapt the freshly installed *folder* to this system and check that torch and both
    ExLlama libraries import from it. Raises RuntimeError with the reason."""
    from localm.setup_llama import native_deps, older_glibc
    libraries = sorted(folder.glob("exllamav[23]_ext*.so"))
    if len(libraries) != 2:
        raise RuntimeError("the ExLlama libraries were not installed")
    compat = folder / COMPAT
    compat.mkdir(exist_ok=True)
    if _older_than(platform.libc_ver()[1], _WANTS_GLIBC):
        say("This Linux is older than ExLlama's libraries: adapting them...")
        for library in libraries:
            data = bytearray(library.read_bytes())
            older_glibc.adapt(data, older_glibc.OLDEST, also={name: (name, "GLIBC_2.22") for name in _MVEC})
            library.write_bytes(data)
        source = compat / "mvec.c"
        source.write_text(_SHIM_SOURCE, encoding="utf-8")
        command, env = _zig_command(str(folder))
        done = subprocess.run(command + ["-shared", "-fPIC", "-O2", str(source), "-o", str(compat / SHIM), "-lm"],
                              env=env, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"building the maths library for this Linux failed: {done.stderr[-2000:]}")
    native_deps._bundle_newer_libstdcxx(compat, libraries)
    say("Checking that PyTorch and ExLlama load...")
    done = subprocess.run([sys.executable, "-P", "-c", _CHECK, str(Path(__file__)), str(folder), str(_cache_dir())],
                          capture_output=True, text=True, check=False)
    if done.returncode != 0:
        logger.debug("exllama import check failed: %s", done.stderr[-4000:])
        raise RuntimeError(f"the installed packages do not load: {done.stderr.strip()[-600:]}")
