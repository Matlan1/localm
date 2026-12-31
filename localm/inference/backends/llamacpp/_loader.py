# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Native-library bootstrap for the llama.cpp backend.

Resolves the native binary directory from project-local locations only - an
explicit override, the config, or the ``localm-llama-runtime`` wheel installed
in this venv - never a sibling folder elsewhere on disk.

The loaded library is platform-specific: ``llama.dll`` on Windows,
``libllama.so`` on Linux, ``libllama.dylib`` on macOS. On Windows the ROCm/ggml
deps are made resolvable via the DLL search path; on POSIX the ggml deps are
pre-loaded by absolute path with ``RTLD_GLOBAL`` so the main library resolves
them, and the build's own runtime deps (ROCm/CUDA) are expected to be resolvable
via the build's rpath, the system linker (ldconfig), or ``LD_LIBRARY_PATH``.
``_add_to_search_path`` adds the runtime binary directory to ``LD_LIBRARY_PATH``
unconditionally, for every backend.

Provision the binaries with ``localm setup-llama``. ``LLAMA_CPP_LIB`` overrides
the path to the library file for one-off use.
"""

from __future__ import annotations

import ctypes
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable, Optional, Union

from localm.debuglog import logger
from localm.rocm_paths import rocm_runtime_dirs

_loaded_lib: Optional[ctypes.CDLL] = None
# The build recorded beside the library when this process loaded it, None when none was.
_loaded_build: Optional[str] = None
# Whether load_lib() saw at least one ggml COMPUTE BACKEND registered. None until
# load_lib() has run. A build can load cleanly yet register zero backends, so this
# is tracked separately from _loaded_lib and read by setup-llama's load-test,
# which treats a runtime that loads but cannot compute as a FAILED provision.
_compute_backends_ok: Optional[bool] = None


def native_lib_loaded() -> bool:
    """True once load_lib() has successfully loaded llama.cpp's native library
    IN THIS PROCESS.

    Lets a caller detect, AHEAD OF TIME, the one precondition under which a
    LATER ``import torch`` in this same process is unsafe: on the Windows + AMD
    ROCm build, torch's own separately-built ROCm wheel and llama.cpp's
    HIP-linked runtime resolve some of the same-named native DLLs (e.g.
    hipsolver.dll) to whichever copy the OS loader already has resident, which
    can be the wrong version for torch's own expected exports - an "entry point
    not found" failure at the OS loader level, which a retry does not fix.

    VramSizingMixin._free_total_vram_bytes (llamacpp/_sizing.py) is the
    consumer: once this is True it skips the torch attempt entirely.
    gpu_memory_isolated() is a torch-free substitute."""
    return _loaded_lib is not None


def build_in_use() -> Optional[str]:
    """The recorded build of the library this process has loaded, else of the one it would
    load now; None when the folder records none."""
    if _loaded_lib is not None:
        return _loaded_build
    from ._sizing import loaded_runtime_build
    return loaded_runtime_build()


def lib_filename() -> str:
    """The loadable llama library filename for this platform."""
    if sys.platform == "win32":
        return "llama.dll"
    if sys.platform == "darwin":
        return "libllama.dylib"
    return "libllama.so"


def _ggml_glob() -> str:
    """Glob matching the bundled ggml dependency libraries for this platform."""
    if sys.platform == "win32":
        return "ggml*.dll"
    if sys.platform == "darwin":
        return "libggml*.dylib"
    return "libggml*.so*"          # also matches versioned libggml.so.N


# The message logged for the current broken-install warning, or None. Read by
# last_runtime_resolution_warning().
_last_broken_runtime_warning: Optional[str] = None
# The last broken-runtime message actually logged at WARNING, or None. Lets a
# repeat of the SAME message log at DEBUG instead, while a NEW or first-seen
# message still reaches WARNING.
_last_warned_broken_runtime: Optional[str] = None


def explicit_lib_dir(value: str) -> Path:
    """The folder that ``LLAMA_CPP_LIB=value`` names: the folder *value* is in when
    *value* is a file or, not being a folder, ends like a library, else *value*."""
    path = Path(value)
    a_file = os.path.isfile(path) or (
        path.suffix.lower() in (".dll", ".so", ".dylib") and not os.path.isdir(path))
    return path.parent if a_file else path


def _candidate_dirs() -> list[Path]:
    """Directories that may hold the native library, in priority order."""
    dirs: list[Path] = []

    explicit = os.environ.get("LLAMA_CPP_LIB")
    if explicit:
        dirs.append(explicit_lib_dir(explicit))

    try:
        from localm.config import load_config
        bd = load_config().get("binary_dir")
        if bd:
            dirs.append(Path(bd))
    except (OSError, TypeError, ValueError) as e:
        logger.warning("the binary_dir setting is ignored (%s: %s); the bundled "
                       "llama.cpp runtime is used instead", type(e).__name__, e)

    # The self-contained location: binaries bundled in the venv via the
    # localm-llama-runtime wheel (populated by `localm setup-llama`).
    global _last_broken_runtime_warning, _last_warned_broken_runtime
    try:
        from localm import runtime_location
        d = runtime_location.provisioned_lib_dir()
        if d:
            dirs.append(Path(d))
        _last_broken_runtime_warning = None    # this resolution was clean
        _last_warned_broken_runtime = None
    except ImportError:
        _last_broken_runtime_warning = None    # not installed yet, not broken
        _last_warned_broken_runtime = None
        pass   # the wheel is not installed yet - normal before `localm setup-llama`
    except Exception as e:
        # Anything other than "not installed" (e.g. an AttributeError from a
        # broken or incomplete install that resolves as an empty namespace
        # package with no lib_dir()) is reported here.
        _last_broken_runtime_warning = (
            f"localm_llama_runtime is installed but broken ({e!r}); skipping it "
            f"as a runtime candidate. Try reinstalling it: uv pip install -e ./runtime")
        if _last_warned_broken_runtime != _last_broken_runtime_warning:
            _last_warned_broken_runtime = _last_broken_runtime_warning
            logger.warning(_last_broken_runtime_warning)
        else:
            logger.debug(_last_broken_runtime_warning)

    return dirs


_warned_explicit_lib = False
# The message logged for the current bad-LLAMA_CPP_LIB warning, or None. Read
# by last_runtime_resolution_warning().
_last_explicit_lib_warning: Optional[str] = None


def runtime_binary_dir() -> Optional[Path]:
    """The directory the llama library will be loaded from, or None if unprovisioned."""
    name = lib_filename()
    result: Optional[Path] = None
    for d in _candidate_dirs():
        try:
            if d and d.is_dir() and (d / name).exists():
                result = d
                break
        except OSError:
            continue
    # Warn once per process, naming the bad path, when an explicit LLAMA_CPP_LIB
    # override does not actually yield the library and the fallback is used.
    global _warned_explicit_lib, _last_explicit_lib_warning
    explicit = os.environ.get("LLAMA_CPP_LIB")
    if not explicit:
        _warned_explicit_lib = False
        _last_explicit_lib_warning = None
    else:
        explicit_dir = explicit_lib_dir(explicit)
        if result == explicit_dir:
            # The override resolves correctly (now, or as always): nothing to
            # warn about, and a fix must clear any earlier warning.
            _warned_explicit_lib = False
            _last_explicit_lib_warning = None
        elif not _warned_explicit_lib:
            _warned_explicit_lib = True
            fallback_desc = (f"the provisioned runtime ({result})" if result
                             else "no runtime (none found - run 'localm setup-llama')")
            _last_explicit_lib_warning = (
                f"LLAMA_CPP_LIB={explicit} does not contain {name}; ignoring it "
                f"and falling back to {fallback_desc}.")
            logger.warning(_last_explicit_lib_warning)
    return result


def last_runtime_resolution_warning() -> Optional[str]:
    """The current runtime-resolution warning text (a broken localm_llama_runtime
    install, a bad LLAMA_CPP_LIB override, or both joined), or None when neither
    is in effect. Reflects whatever _candidate_dirs()/runtime_binary_dir() have
    already logged in this process; calling this does not itself probe anything."""
    parts = [w for w in (_last_broken_runtime_warning, _last_explicit_lib_warning) if w]
    return "; ".join(parts) if parts else None


def hip_library_dirs(binary_dir: Optional[Path]) -> list[Path]:
    """The folder of the ROCm libraries setup added to the runtime in
    *binary_dir* (``HIP_LIBRARIES_DIR/bin``, see setup_llama/hip_libraries.py),
    as a one-element list, or ``[]`` when it has none or the set has no
    ``HIP_LIBRARIES_MARKER`` (an incomplete set)."""
    if binary_dir is None:
        return []
    from localm.setup_llama.library_files import HIP_LIBRARIES_DIR, HIP_LIBRARIES_MARKER
    folder = Path(binary_dir) / HIP_LIBRARIES_DIR
    d = folder / "bin"
    try:
        return [d] if d.is_dir() and (folder / HIP_LIBRARIES_MARKER).is_file() else []
    except OSError:
        return []


def _preload_hip_libraries(binary_dir: Path, hip_dirs: list[Path]) -> None:
    """Load the runtime's own HIP runtime (``amdhip64_*.dll`` in *binary_dir*)
    and then ``hipblas.dll`` from *hip_dirs* by absolute path, so the imports of
    ggml-hip.dll and of the ROCm libraries resolve to these files and not to a
    same-named DLL in the system folder or in another directory on the search
    path. A no-op when *hip_dirs* is empty."""
    if not hip_dirs:
        return
    try:
        runtimes = sorted(binary_dir.glob("amdhip64_*.dll"))
    except OSError:
        runtimes = []
    for path in runtimes:
        _preload(path)
    for d in hip_dirs:
        path = d / "hipblas.dll"
        if path.is_file():
            _preload(path)


def _runtime_ships_rocblas_data(dirs: list[Path]) -> bool:
    """Whether one of *dirs* holds ``rocblas.dll`` with its ``rocblas/library``
    kernel data beside it, which that rocBLAS reads without
    ROCBLAS_TENSILE_LIBPATH."""
    for d in dirs:
        try:
            if (d / "rocblas.dll").is_file() and (d / "rocblas" / "library").is_dir():
                return True
        except OSError:
            continue
    return False


def _ensure_rocblas_tensile_path(runtime_dirs: Optional[list[Path]] = None) -> None:
    """Point rocBLAS at its Tensile library if the caller has not already.

    The bundled rocm-sdk wheel ships ``rocblas/library/*.dat`` (the gfx-specific
    GEMM kernels), but rocBLAS otherwise looks beside its own DLL - often an
    empty location in this layout - and aborts a GEMM with "Cannot read
    TensileLibrary.dat". Dense text matmuls have a fallback; the multimodal/clip
    encode (mtmd, GGUF vision) and the MoE expert matmul (ggml_mul_mat_id) of ANY
    Mixture-of-Experts model, text-only ones included, do NOT and abort the
    native process outright. This call is REQUIRED for MoE and vision on ROCm.

    No-op when already set, when no such directory exists (non-ROCm builds, or
    a runtime without the rocm-sdk wheel), and when one of *runtime_dirs* (the
    runtime's own library folders) ships rocBLAS with its kernel data beside it."""
    if os.environ.get("ROCBLAS_TENSILE_LIBPATH"):
        return
    if _runtime_ships_rocblas_data(runtime_dirs or []):
        return
    for d in rocm_runtime_dirs():
        lib = d / "rocblas" / "library"
        try:
            if lib.is_dir():
                os.environ["ROCBLAS_TENSILE_LIBPATH"] = str(lib)
                return
        except OSError:
            continue


def _add_to_search_path(directory: Path) -> None:
    """Make *directory* resolvable by the OS loader for transitive deps."""
    if sys.platform == "win32":
        os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
        add = getattr(os, "add_dll_directory", None)
        if add is not None:
            try:
                add(str(directory))
            except OSError:
                pass
    else:
        # glibc reads LD_LIBRARY_PATH at startup, so mutating it here is only a
        # best-effort hint; the RTLD_GLOBAL preloads in load_lib() and the
        # build's own rpath are what resolve the deps.
        os.environ["LD_LIBRARY_PATH"] = (
            str(directory) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))


def _preload(path: Path) -> None:
    """Best-effort dlopen of a dependency. On POSIX use RTLD_GLOBAL so its
    symbols are visible to libraries loaded afterwards (libllama)."""
    try:
        if sys.platform == "win32":
            ctypes.CDLL(str(path))
        else:
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass  # already loaded or not needed on this system


def missing_dll_clause(binary_dir: Optional[Path], images: list) -> Optional[str]:
    """Windows: after a library in *images* failed to load, a clause naming the
    DLLs that neither the runtime folder, the ROCm folders, Python's own folder
    nor the system folder holds, and that this process has not loaded (for
    example "msvcp140.dll is missing (the Microsoft Visual C++ runtime; needed
    by llama.dll)"). None elsewhere, or when every import is found."""
    if sys.platform != "win32" or binary_dir is None:
        return None
    from localm import vc_runtime
    return vc_runtime.missing_clause(
        images, [Path(binary_dir), *hip_library_dirs(binary_dir), *rocm_runtime_dirs()])


def _vc_runtime_short(binary_dir: Optional[Path], error_text: str) -> bool:
    """Windows: whether a failed load of the libraries in *binary_dir*, with
    *error_text*, is down to the Microsoft Visual C++ runtime
    (:func:localm.vc_runtime.blocks_load). False elsewhere, or when the check
    fails (logged)."""
    if sys.platform != "win32" or binary_dir is None:
        return False
    from localm import vc_runtime
    try:
        return vc_runtime.blocks_load(Path(binary_dir), error_text)
    except Exception:
        logger.warning("could not check the Visual C++ runtime for %s", binary_dir,
                       exc_info=True)
        return False


def _vc_install_hint() -> str:
    from localm import vc_runtime
    return vc_runtime.install_hint()


# ggml shared libraries that are NOT compute backends (do not register them).
_GGML_NON_BACKENDS = {"ggml-base", "ggml"}


def _ggml_dev_count(handles: list[ctypes.CDLL]) -> Optional[int]:
    """Number of ggml backend DEVICES currently registered, queried from
    whichever handle exports ``ggml_backend_dev_count`` (ggml.dll), or None when
    no handle exports it (an older build without the registry query). A count > 0
    means the compute backends are already registered and there is nothing to do."""
    for h in handles:
        fn = getattr(h, "ggml_backend_dev_count", None)
        if fn is not None:
            fn.restype = ctypes.c_size_t
            try:
                return int(fn())
            except Exception:
                return None
    return None


def _register_ggml_backends(binary_dir: Path, lib: ctypes.CDLL) -> bool:
    """Ensure the ggml compute backends (CPU, GPU, ...) are registered.

    Registration model differs by build, so this DETECTS before acting:

    * The bundled AMD ROCm build and any statically-linked build self-register
      their backends the moment ``ggml.dll`` loads - a GPU device is already
      present (``ggml_backend_dev_count() > 0``). For these, do NOTHING. In
      particular do NOT call ``ggml_backend_load`` on the ``ggml-*`` libraries:
      that is the generic dynamic-plugin loader, it looks for a
      ``ggml_backend_init`` entry point these non-plugin DLLs do not export, and
      every such call prints ``load_backend: failed to find ggml_backend_init in
      ...ggml-cpu.dll`` to stderr.

    * Some upstream prebuilts ship the backends as real ``GGML_BACKEND_DL``
      plugins that are NOT auto-registered, so a model load aborts with "no
      backends are loaded". Only THEN register them - preferring the build's own
      ``ggml_backend_load_all_from_path`` discovery over *binary_dir* (one
      registration per backend; for the CPU, the ``ggml-cpu-*`` variant that
      scores best on this CPU), then the bare ``ggml_backend_load_all``,
      falling back to loading each ``ggml-*`` plugin explicitly by absolute
      path (every CPU variant this CPU supports registers; the first in name
      order is the one llama.cpp uses).

    Returns True when backends are registered (already, or by this call)."""
    # Handles that may export the registry-query / loader symbols (they live in
    # ggml.dll on a split build, possibly the main lib on a monolithic one).
    candidates: list[ctypes.CDLL] = [lib]
    try:
        for p in sorted(binary_dir.glob(_ggml_glob())):
            try:
                candidates.append(ctypes.CDLL(str(p)))
            except OSError:
                pass
    except OSError:
        pass

    # Already registered (a self-registering or statically linked build): done,
    # with no probing.
    dev_count = _ggml_dev_count(candidates)
    if dev_count is not None and dev_count > 0:
        return True

    # Nothing registered: the build's own discovery over binary_dir first,
    # then its bare form.
    for h in candidates:
        from_path = getattr(h, "ggml_backend_load_all_from_path", None)
        if from_path is not None:
            from_path.restype = None
            from_path.argtypes = [ctypes.c_char_p]
            try:
                from_path(str(binary_dir).encode("utf-8"))
            except Exception:
                pass
            after = _ggml_dev_count(candidates)
            if after is not None and after > 0:
                return True
            break
    for h in candidates:
        load_all = getattr(h, "ggml_backend_load_all", None)
        if load_all is not None:
            load_all.restype = None
            try:
                load_all()
            except Exception:
                pass
            after = _ggml_dev_count(candidates)
            if after is not None and after > 0:
                return True
            break

    # Last resort: explicit per-plugin load by absolute path. If it still fails,
    # the model load surfaces "no backends are loaded".
    load_fn = None
    for h in candidates:
        fn = getattr(h, "ggml_backend_load", None)
        if fn is not None:
            fn.restype = ctypes.c_void_p          # ggml_backend_reg_t (or NULL)
            fn.argtypes = [ctypes.c_char_p]
            load_fn = fn
            break
    if load_fn is None:
        return False   # no loader symbol: nothing more we can do

    loaded_any = False
    try:
        for p in sorted(binary_dir.glob(_ggml_glob())):
            stem = p.stem.lower()
            if stem.startswith("lib"):
                stem = stem[3:]
            if stem in _GGML_NON_BACKENDS:
                continue
            try:
                if load_fn(str(p).encode("utf-8")):
                    loaded_any = True
            except Exception:
                continue
    except OSError:
        pass
    # Trust the device REGISTRY over the raw load signal: when the count symbol
    # is queryable it is authoritative; only a build without the symbol falls
    # back to "did any plugin load".
    final = _ggml_dev_count(candidates)
    if final is not None:
        return final > 0
    return loaded_any


_HOST_VIS_VAR = "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"

# Values that mean "leave host-visible video memory alone", including the empty
# string: `set VAR=` does NOT unset a variable, and ggml reads an empty string as
# still PRESENT, i.e. still disabled.
_HOST_VIS_OPT_OUT = frozenset({"0", "false", "off", "no", ""})


def _force_vulkan_dedicated_vram(binary_dir: Path) -> None:
    """On a Windows Vulkan build, keep model weights in DEDICATED VRAM.

    On a resizable-BAR device ggml-vulkan allocates the model into HOST-VISIBLE
    video memory. On Windows/WDDM that allocation is physically backed by SHARED
    system RAM, so the entire model runs at PCIe speed. Setting
    GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM makes ggml-vulkan allocate DEVICE_LOCAL
    (dedicated VRAM) plus a staging buffer instead, so the model stays in VRAM
    and any compute-buffer overflow falls to host memory.

    Scope: only a Vulkan build (the var is ggml-vulkan-specific), only on Windows
    (on Linux/amdgpu host-visible VRAM is real device memory), and only when the
    user has not opted out.

    NO EFFECT ON AN INTEGRATED GPU. ggml-vulkan selects the model buffer's memory
    in one if/else-if chain that tests its own UMA flag, set from Vulkan's
    deviceType == eIntegratedGpu, BEFORE it tests this variable. An integrated
    device therefore takes the UMA branch and keeps its host-visible preference
    whatever this variable is set to; only a device Vulkan reports as discrete
    reaches the branch this function is arming.

    OPTING OUT MEANS REMOVING THE VARIABLE, NOT SETTING IT TO "0". ggml switches
    on PRESENCE, never on value:

        const char* GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM = getenv(...);
        device->disable_host_visible_vidmem = GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM != nullptr;

    so "0" disables host-visible vidmem exactly as "1" does. A falsey value is
    therefore translated into the variable being ABSENT, which is the only thing
    ggml understands as "off". Do NOT replace this with ``setdefault``.

    A non-falsey explicit value is left exactly as the user set it."""
    if sys.platform != "win32":
        return
    try:
        is_vulkan = ((binary_dir / "ggml-vulkan.dll").exists()
                     or any(binary_dir.glob("*ggml-vulkan*")))
    except OSError:
        return
    if not is_vulkan:
        return
    raw = os.environ.get(_HOST_VIS_VAR)
    if raw is None:
        os.environ[_HOST_VIS_VAR] = "1"
    elif raw.strip().lower() in _HOST_VIS_OPT_OUT:
        # The user asked to KEEP host-visible memory. ggml switches on PRESENCE,
        # so the variable is unset; leaving "0" in place would mean the opposite.
        os.environ.pop(_HOST_VIS_VAR, None)
        logger.debug("%s=%r reads as an opt-out, and ggml switches on PRESENCE, "
                     "so the variable is unset to actually keep host-visible "
                     "video memory enabled", _HOST_VIS_VAR, raw)


def _warn_if_not_bundled(binary_dir: Path) -> None:
    """Say WHERE the native runtime is being loaded from when it is not the
    bundled ``localm-llama-runtime`` wheel directory.

    Everything in *binary_dir* is about to be given native code execution in this
    process: the directory is prepended to the OS loader search path, every
    ``ggml*`` in it is CDLL()'d, and the main library is loaded from it. The two
    ways to move that directory are the ``LLAMA_CPP_LIB`` process env var and the
    ``binary_dir`` config key (owner-only). Both are legitimate, so this is NOT an
    error and does not fail the load; it is announced once, at WARNING, naming
    the directory.

    Best-effort: a path comparison that itself raises must not take down a load
    that would otherwise succeed."""
    global _warned_foreign_binary_dir
    if _warned_foreign_binary_dir:
        return
    try:
        from localm import runtime_location
        bundled = runtime_location.provisioned_lib_dir()
        # Compared WITHOUT Path.resolve(): normcase + abspath is pure string
        # work and makes no filesystem syscall on a config-supplied directory.
        # A symlinked-but-equivalent directory therefore compares UNEQUAL and
        # warns.
        if bundled and (os.path.normcase(os.path.abspath(bundled))
                        == os.path.normcase(os.path.abspath(binary_dir))):
            return                       # the normal, self-contained case
        why = ("the bundled runtime is overridden" if bundled
               else "the wheel is installed but not provisioned")
    except ImportError:
        why = "no localm-llama-runtime wheel is installed"
    except Exception:
        return    # _candidate_dirs already warned about a broken wheel
    _warned_foreign_binary_dir = True
    source = ("the LLAMA_CPP_LIB environment variable"
              if os.environ.get("LLAMA_CPP_LIB")
              else "the binary_dir setting (owner-only)")
    logger.warning(
        "loading the native llama runtime from %s, NOT the bundled wheel "
        "directory (%s; source: %s). Everything in that directory is loaded as "
        "native code into this process. If you did not choose it, clear "
        "binary_dir / LLAMA_CPP_LIB and run 'localm setup-llama'.",
        binary_dir, why, source)


_warned_foreign_binary_dir = False


def _register_compute_backends(binary_dir, lib) -> bool:
    """``_register_ggml_backends`` as a bool. A registration that raises is
    logged with its traceback and counts as no backends registered."""
    try:
        return bool(_register_ggml_backends(binary_dir, lib))
    except Exception:
        logger.warning("ggml compute backend registration raised", exc_info=True)
        return False


def runtime_replaced_since(identity: list) -> bool:
    """Whether the runtime was replaced since ``installed_runtime_identity()`` answered
    *identity*. Waits for a replacement that runs."""
    from localm.setup_llama import installed_runtime_identity
    wait_for_runtime_files()
    return installed_runtime_identity() != identity


def wait_for_runtime_files() -> None:
    """Return once no replacement of the bundled runtime's files runs. Never raises."""
    from localm import runtime_location
    from localm.update_mechanism import steps
    bundled = Path(os.path.realpath(runtime_location.runtime_lib_dir()))
    steps.unsettled(bundled.parent, wait_s=steps.SETTLE_WAIT_S)


def _settled_binary_dir(explicit: Optional[str]) -> Optional[Path]:
    """:func:`runtime_binary_dir`; when that is the bundled runtime, or nothing was found,
    an unfinished replacement of the bundled runtime's files is undone first, and one that
    runs is waited for (``update_mechanism.steps``). Raises RuntimeError while its files are
    incomplete."""
    found = runtime_binary_dir()
    try:
        from localm import runtime_location
        bundled = Path(os.path.realpath(runtime_location.runtime_lib_dir()))
    except (ImportError, AttributeError, TypeError):
        return found
    if Path(os.path.realpath(found)) != bundled if found else explicit:
        return found
    from localm.update_mechanism import steps
    why = steps.unsettled(bundled.parent, wait_s=steps.SETTLE_WAIT_S,
                          repair="Install it again: localm setup-llama")
    if why:
        raise RuntimeError(f"{_RUNTIME_UNSETTLED_TEXT}: {why}")
    return runtime_binary_dir()


# The error text load_lib raises for a runtime that is not installed, and the
# openings of the two it raises for one that is installed and cannot be started.
RUNTIME_MISSING_TEXT = "the llama.cpp runtime is not installed"
_RUNTIME_UNSETTLED_TEXT = "the runtime cannot be used now"


# The error texts of a runtime that starts and cannot be used: the ABI check's
# summary, and ctypes reporting a function the library does not export.
_RUNTIME_UNUSABLE_RE = re.compile(
    r"incompatible struct layout \(ABI mismatch\)"
    r"|^AttributeError: (?:function '\w{1,128}' not found"
    r"|[^\r\n]{0,1024}undefined symbol: )")


def vc_runtime_line(text: str) -> str:
    """The line of a ``load_lib`` error that says to install the Microsoft Visual
    C++ runtime, the one cause a runtime repair does not fix, else ""."""
    return next((line for line in text.splitlines()
                 if "Visual C++" in line and not line.startswith("Failed to load ")), "")


def runtime_failure_kind(text: str) -> Optional[str]:
    """"missing" or "broken" when *text* is the error of a load whose runtime is
    not installed, or is installed and cannot be started or used, else None."""
    if RUNTIME_MISSING_TEXT in text:
        return "missing"
    if (_RUNTIME_UNSETTLED_TEXT in text or _RUNTIME_UNUSABLE_RE.search(text)
            or text.startswith(f"Failed to load {lib_filename()} from ")):
        return "broken"
    return None


def load_lib() -> ctypes.CDLL:
    """Load (and cache) the native llama shared library.

    Idempotent: subsequent calls return the already-loaded handle.
    Raises RuntimeError if the library cannot be found or loaded.
    """
    global _loaded_lib, _loaded_build
    if _loaded_lib is not None:
        return _loaded_lib

    name = lib_filename()
    explicit = os.environ.get("LLAMA_CPP_LIB")
    binary_dir = _settled_binary_dir(explicit)
    if binary_dir is None or not (binary_dir / name).exists():
        raise RuntimeError(f"Cannot find {name} - {RUNTIME_MISSING_TEXT}.")
    lib_path = binary_dir / name
    _warn_if_not_bundled(binary_dir)
    from localm import card_code, comgr_temp, elf_deps
    from localm.setup_llama import _provisioned_build, card_family
    _loaded_build = _provisioned_build(binary_dir)
    comgr_temp.register_if_hip(binary_dir)
    # Before any library of the engine: hide the cards it has no code for.
    card_code.hide_unfit_cards(card_family.engine(binary_dir))

    # Before any other library of the engine.
    elf_deps.open_cxx_library(binary_dir)

    # Keep the Vulkan backend's model weights in DEDICATED VRAM. Must run before
    # ggml-vulkan initialises, i.e. before the preload below.
    _force_vulkan_dedicated_vram(binary_dir)

    # Make the binary dir, the ROCm libraries setup added to it, AND the venv's
    # ROCm runtime resolvable by the loader.
    hip_dirs = hip_library_dirs(binary_dir)
    _add_to_search_path(binary_dir)
    for d in hip_dirs:
        _add_to_search_path(d)
    for d in rocm_runtime_dirs():
        _add_to_search_path(d)
    for why in elf_deps.open_libraries(binary_dir, rocm_runtime_dirs()):
        logger.warning("a library of ROCm did not open: %s", why)
    _ensure_rocblas_tensile_path([binary_dir, *hip_dirs])
    _preload_hip_libraries(binary_dir, hip_dirs)

    # POSIX only. The runtime ships one libggml-cpu-<tier>.so per x86
    # microarchitecture and every tier exports identically-named global C
    # symbols (llamafile_sgemm, ggml_backend_cpu_init, ...), so two tiers
    # dlopen'd with RTLD_GLOBAL can cross-resolve into an incompatible tier and
    # execute an illegal instruction. cpu_backend_select prunes every tier but
    # the one safe for this machine, and must run BEFORE the glob preload below
    # can see them. Windows resolves per import table, so it has no equivalent.
    if sys.platform != "win32":
        from localm.cpu_backend_select import ensure_cpu_tier_selected
        try:
            ensure_cpu_tier_selected(binary_dir)
        except Exception as e:
            # Best-effort: a failure here falls through and lets the ordinary
            # load path surface the real problem.
            logger.warning("CPU backend tier selection failed in %s: %s",
                           binary_dir, e)

    # Pre-load ggml deps (dependency order: base < cpu < hip/vulkan < ggml,
    # which sorts correctly since '-'/'.' precede the suffix) by absolute path,
    # so the main library resolves them even without a manifest.
    try:
        ggml = sorted(binary_dir.glob(_ggml_glob()))
    except OSError:
        ggml = []
    for path in ggml:
        _preload(path)

    try:
        if sys.platform == "win32":
            _loaded_lib = ctypes.CDLL(str(lib_path))
        else:
            _loaded_lib = ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
    except OSError as e:
        clause = missing_dll_clause(binary_dir, [*ggml, lib_path])
        if (clause and "Visual C++" in clause) or _vc_runtime_short(binary_dir, str(e)):
            raise RuntimeError(
                f"Failed to load {name} from {lib_path}: "
                f"{clause + '. ' if clause else ''}{e}\n"
                "Windows does not have the Microsoft Visual C++ runtime this build "
                f"needs, or has an older version. {_vc_install_hint()}"
            ) from e
        if re.search(r"version `GLIBC(?:XX)?_[\d.]+' not found", str(e)):
            raise RuntimeError(
                f"Failed to load {name} from {lib_path}: {e}\n"
                "This Linux has an older system library than this build needs. With glibc 2.34 or "
                "newer on x64, LocaLM can install one that fits:  localm setup-llama --force"
            ) from e
        raise RuntimeError(
            f"Failed to load {name} from {lib_path}: "
            f"{clause + '. ' if clause else ''}{e}\n"
            "This usually means the provisioned build does not match this "
            "machine - e.g. an AMD ROCm or NVIDIA CUDA build on a box without "
            "that GPU or its runtime. Re-provision a backend that fits:\n"
            "  localm setup-llama --backend vulkan --force   (any GPU, no vendor toolkit)\n"
            "  localm setup-llama --backend cpu --force       (no GPU)\n"
            "  localm setup-llama --backend cuda --force      (NVIDIA)\n"
            "  localm setup-llama --backend amd-rocm --force  (AMD gfx103X, Windows)"
        ) from e

    # Ensure the ggml compute backends are registered before any model loads.
    # _register_ggml_backends checks first and only acts when needed. False here
    # means even the explicit-load fallback registered no compute backends, so
    # record it as a warning AND in _compute_backends_ok, which setup's
    # load-test reads.
    global _compute_backends_ok
    _compute_backends_ok = _register_compute_backends(binary_dir, _loaded_lib)
    if not _compute_backends_ok:
        logger.warning(
            'no ggml compute backends registered; model load will fail '
            'with "no backends are loaded"'
        )

    # Validate the runtime's struct layout BEFORE any by-value struct crosses the
    # FFI boundary. verify_abi refuses with a clear, reportable error, and fails
    # OPEN when its own probe cannot run. A failed check resets the cache so a
    # re-provision can retry cleanly.
    from ._abi import verify_abi
    try:
        verify_abi(_loaded_lib, str(lib_path))
    except Exception:
        _loaded_lib = None
        raise

    return _loaded_lib


def compute_backends_available() -> bool:
    """True when load_lib() registered at least one ggml compute backend.

    Loads the library first (idempotent). A False result means model inference
    will fail with "no backends are loaded"; setup-llama's load-test uses this to
    reject a build that loads but cannot compute."""
    load_lib()
    return bool(_compute_backends_ok)


# ggml_backend_dev_type values (ggml-backend.h): the class of device the runtime
# will run ops on. A GPU build registers a GPU (or an accelerator) device
# ALONGSIDE the CPU one; a cpu build registers only CPU, so "any device whose
# type is not CPU" is the test for whether localm runs inference on the GPU,
# independent of nvidia-smi/rocm-smi/torch.
#
# ONLY CPU AND GPU ARE DECLARED. The remaining members of this enum have moved
# between runtime versions (IGPU was inserted ahead of ACCEL), and localm does
# not pin which llama.cpp a user has, so no single value is correct for them.
# CPU 0 and GPU 1 hold at every tag sampled, and discover.implicit_split_capacity
# ALLOWLISTS GPU. Anything needing another member must read the header for the
# runtime actually provisioned rather than add a constant here.
GGML_DEV_TYPE_CPU = 0
GGML_DEV_TYPE_GPU = 1


def _ggml_dev_handles() -> list[ctypes.CDLL]:
    """Every loaded handle that MIGHT export the ggml_backend_dev_* registry
    symbols: the main library on a monolithic build, ggml.dll / ggml-base.dll on a
    split one (the symbols are split across them). Same candidate set as
    _register_ggml_backends."""
    handles: list[ctypes.CDLL] = []
    if _loaded_lib is not None:
        handles.append(_loaded_lib)
    binary_dir = runtime_binary_dir()
    if binary_dir is not None:
        try:
            for p in sorted(binary_dir.glob(_ggml_glob())):
                try:
                    handles.append(ctypes.CDLL(str(p)))
                except OSError:
                    pass
        except OSError:
            pass
    return handles


def cpu_buffer_type() -> Optional[int]:
    """The ggml CPU backend's buffer type, as an opaque pointer, or None.

    This is the destination half of a per-tensor placement override: pointing
    ``llama_model_params.tensor_buft_overrides`` at it keeps the matched tensors
    in system RAM while the rest of the model still goes to the GPU (see
    LlamaCpp's n_cpu_moe handling).

    Returns None rather than raising when the registry cannot answer - an older
    build without the device accessors, or a build that registered no CPU device
    at all. The caller then skips the override entirely and loads normally."""
    load_lib()
    handles = _ggml_dev_handles()
    cnt = _ggml_sym(handles, "ggml_backend_dev_count")
    get = _ggml_sym(handles, "ggml_backend_dev_get")
    name_fn = _ggml_sym(handles, "ggml_backend_dev_name")
    buft_fn = _ggml_sym(handles, "ggml_backend_dev_buffer_type")
    if not (cnt and get and name_fn and buft_fn):
        return None
    cnt.restype = ctypes.c_size_t
    get.restype = ctypes.c_void_p
    get.argtypes = [ctypes.c_size_t]
    name_fn.restype = ctypes.c_char_p
    name_fn.argtypes = [ctypes.c_void_p]
    buft_fn.restype = ctypes.c_void_p
    buft_fn.argtypes = [ctypes.c_void_p]
    try:
        for i in range(int(cnt())):
            dev = get(i)
            if not dev:
                continue
            if (name_fn(dev) or b"").decode("utf-8", "replace").upper() == "CPU":
                return buft_fn(dev) or None
    except Exception as e:  # noqa: BLE001 - a probe must never break a load
        logger.debug("cpu_buffer_type() query failed (%s); skipping the "
                     "tensor-placement override", type(e).__name__)
    return None


def _ggml_sym(handles: list[ctypes.CDLL], name: str):
    for h in handles:
        fn = getattr(h, name, None)
        if fn is not None:
            return fn
    return None


def compute_devices() -> list[tuple]:
    """The ggml compute DEVICES the provisioned runtime registers, as a list of
    ``(name, type)`` where *type* is a raw ``ggml_backend_dev_type`` value.
    COMPARE IT AGAINST :data:`GGML_DEV_TYPE_CPU` / :data:`GGML_DEV_TYPE_GPU`,
    never against a literal: the enum has GROWN (IGPU was inserted AHEAD of
    ACCEL, so ACCEL is 2 on an older runtime and 3 on a newer one). Loads the
    library first (idempotent, which also registers the backends), so this
    reports the devices a real model load would use.

    Returns ``[]`` when the ggml device-registry symbols are unavailable (an
    older build without ``ggml_backend_dev_*``); the caller then has no
    device-level signal and must fall back to the provisioned-backend name."""
    return [(dname, dtype) for dname, dtype, _ in _compute_device_entries()]


def compute_device_handle(name: str) -> Optional[int]:
    """The ``ggml_backend_dev_t`` of the registered compute device called
    *name* (as :func:`compute_devices` reports it), or None when no device has
    that name or the registry cannot be read."""
    for dname, _, dev in _compute_device_entries():
        if dname == name and dev:
            return dev
    return None


def _compute_device_entries() -> list[tuple]:
    """``(name, type, handle)`` for every registered ggml compute device; see
    :func:`compute_devices`."""
    load_lib()
    handles = _ggml_dev_handles()

    def _sym(sym_name: str):
        return _ggml_sym(handles, sym_name)

    cnt = _sym("ggml_backend_dev_count")
    get = _sym("ggml_backend_dev_get")
    name_fn = _sym("ggml_backend_dev_name")
    type_fn = _sym("ggml_backend_dev_type")
    if not (cnt and get and name_fn and type_fn):
        return []
    cnt.restype = ctypes.c_size_t
    get.restype = ctypes.c_void_p
    get.argtypes = [ctypes.c_size_t]
    name_fn.restype = ctypes.c_char_p
    name_fn.argtypes = [ctypes.c_void_p]
    type_fn.restype = ctypes.c_int
    type_fn.argtypes = [ctypes.c_void_p]

    devices: list[tuple] = []
    try:
        n = int(cnt())
    except Exception:
        return []
    for i in range(n):
        try:
            dev = get(i)
            raw = name_fn(dev)
            dname = raw.decode("utf-8", "replace") if raw else f"device{i}"
            devices.append((dname, int(type_fn(dev)), dev))
        except Exception:
            # One unreadable device must not lose the others.
            continue
    return devices


def cpu_extra_buffer_type_names() -> Optional[list[str]]:
    """Names of the extra buffer types the loaded runtime's CPU device offers
    for weights (``ggml_backend_dev_get_extra_bufts`` of the CPU device's
    backend registry, read with ``ggml_backend_buft_name``), in the runtime's
    order: for example ``["AMX", "CPU_REPACK"]``. An empty list when it offers
    none, None when the runtime, the registry or the function cannot be read.
    Loads the native library. Never raises; a failed read is logged at DEBUG."""
    try:
        load_lib()
    except Exception as e:  # noqa: BLE001 - no runtime: nothing to read
        logger.debug("cpu_extra_buffer_type_names(): the runtime did not load (%s)",
                     type(e).__name__)
        return None
    handles = _ggml_dev_handles()
    reg_fn = _ggml_sym(handles, "ggml_backend_dev_backend_reg")
    proc_fn = _ggml_sym(handles, "ggml_backend_reg_get_proc_address")
    name_fn = _ggml_sym(handles, "ggml_backend_buft_name")
    if not (reg_fn and proc_fn and name_fn):
        return None
    reg_fn.restype = ctypes.c_void_p
    reg_fn.argtypes = [ctypes.c_void_p]
    proc_fn.restype = ctypes.c_void_p
    proc_fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    name_fn.restype = ctypes.c_char_p
    name_fn.argtypes = [ctypes.c_void_p]
    try:
        cpu = next((dev for _name, dev_type, dev in _compute_device_entries()
                    if dev_type == GGML_DEV_TYPE_CPU), None)
        if cpu is None:
            return None
        addr = proc_fn(reg_fn(cpu), b"ggml_backend_dev_get_extra_bufts")
        if not addr:
            return []
        get = ctypes.CFUNCTYPE(ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p)(addr)
        bufts = get(cpu)
        names: list[str] = []
        i = 0
        while bufts and bufts[i]:
            raw = name_fn(bufts[i])
            names.append(raw.decode("utf-8", "replace") if raw else "")
            i += 1
        return names
    except Exception as e:  # noqa: BLE001 - the caller keeps the runtime's default
        logger.debug("cpu_extra_buffer_type_names(): the CPU extra buffer types could "
                     "not be read (%s)", type(e).__name__)
        return None


_NON_GPU_BACKENDS = frozenset(
    {"cpu", "blas", "amx", "rpc", "accelerate", "kleidiai", "zendnn", "zdnn"})


def classify_gpu_devices(devices: list[tuple]) -> Optional[bool]:
    """Whether *devices*, a list of ``(ggml_backend_dev_type, backend_name)``
    with ``backend_name`` None when unreadable, holds a GPU: True for a device of
    type :data:`GGML_DEV_TYPE_GPU`, or of any type past it whose backend is not
    in :data:`_NON_GPU_BACKENDS`. False when no device qualifies, None when a
    device past GPU has no readable backend name and no other device qualifies."""
    undecided = False
    for dev_type, backend in devices:
        if dev_type == GGML_DEV_TYPE_CPU:
            continue
        if dev_type == GGML_DEV_TYPE_GPU:
            return True
        if backend is None:
            undecided = True
        elif backend.lower() not in _NON_GPU_BACKENDS:
            return True
    return None if undecided else False


def has_gpu_device() -> Optional[bool]:
    """True when the loaded runtime registers a GPU device, False when it
    registers none, None when the device registry cannot be read. See
    :func:`classify_gpu_devices`. Loads the native library."""
    devices = _device_backends()
    if devices is None:
        return None
    result = classify_gpu_devices([(dev_type, backend) for _dev, dev_type, backend in devices])
    if result is None:
        logger.debug("has_gpu_device(): a non-CPU device has no readable backend name; "
                     "the device check is skipped")
    return result


def integrated_gpu_names() -> list[str]:
    """The names of the devices of a type past :data:`GGML_DEV_TYPE_GPU` that
    :func:`classify_gpu_devices` counts as a GPU. Loads the native library."""
    inside = {dev for dev, dev_type, backend in _device_backends() or ()
              if dev_type > GGML_DEV_TYPE_GPU and classify_gpu_devices([(dev_type, backend)])}
    return [name for name, _type, dev in _compute_device_entries() if dev in inside]


def _device_backends() -> Optional[list[tuple]]:
    """``(handle, type, backend name or None)`` of every device the runtime registers, or
    None when the device registry cannot be read. Loads the native library."""
    load_lib()
    handles = _ggml_dev_handles()
    cnt = _ggml_sym(handles, "ggml_backend_dev_count")
    get = _ggml_sym(handles, "ggml_backend_dev_get")
    type_fn = _ggml_sym(handles, "ggml_backend_dev_type")
    if not (cnt and get and type_fn):
        logger.debug("has_gpu_device(): the runtime lacks the ggml_backend_dev_* "
                     "registry symbols; the device check is skipped")
        return None
    reg_fn = _ggml_sym(handles, "ggml_backend_dev_backend_reg")
    reg_name_fn = _ggml_sym(handles, "ggml_backend_reg_name")
    cnt.restype = ctypes.c_size_t
    get.restype = ctypes.c_void_p
    get.argtypes = [ctypes.c_size_t]
    type_fn.restype = ctypes.c_int
    type_fn.argtypes = [ctypes.c_void_p]
    if reg_fn is not None and reg_name_fn is not None:
        reg_fn.restype = ctypes.c_void_p
        reg_fn.argtypes = [ctypes.c_void_p]
        reg_name_fn.restype = ctypes.c_char_p
        reg_name_fn.argtypes = [ctypes.c_void_p]
    devices: list[tuple] = []
    try:
        for i in range(int(cnt())):
            dev = get(i)
            dev_type = int(type_fn(dev))
            backend = None
            if reg_fn is not None and reg_name_fn is not None:
                raw = reg_name_fn(reg_fn(dev))
                backend = raw.decode("utf-8", "replace") if raw else None
            devices.append((dev, dev_type, backend))
    except Exception as e:  # noqa: BLE001 - the caller falls back to the offload flag
        logger.debug("has_gpu_device(): the device registry could not be read (%s); "
                     "the device check is skipped", type(e).__name__)
        return None
    return devices


def native_device_inventory(may_open: Optional[dict] = None) -> Optional[list]:
    """``[{"index", "name", "description", "type", "free", "total"}, ...]`` for
    every NON-CPU compute device the ACTIVE ggml runtime registers, or ``None``
    when the core registry symbols are unavailable (an older build without
    ``ggml_backend_dev_*``). An empty list is a real answer: the runtime
    registers no non-CPU device.

    ``index`` is the device's position AMONG the non-CPU devices (0-based), in
    ggml's own registry order. On the vulkan build no torch/nvidia-smi source can
    see or number these devices.

    IT IS NOT, IN GENERAL, THE INDEX SPACE ``mp.main_gpu`` / ``mp.tensor_split``
    CONSUME. llama.cpp's ``llama_prepare_model_devices`` builds ``model->devices``
    by hoisting RPC devices to the FRONT, deduplicating GPUs by device_id,
    SKIPPING ACCEL and META, and admitting iGPUs only when NO discrete GPU was
    found (then at most one). ggml-vulkan enumerates integrated GPUs and types
    them ``GGML_BACKEND_DEVICE_TYPE_IGPU``, so on a box with a discrete card plus
    integrated graphics this list contains a device llama.cpp's does not, and
    every index past it refers to a different card.

    The two sequences ARE identical when every entry here has ``type`` ==
    :data:`GGML_DEV_TYPE_GPU`, which a caller mapping an index to a device can
    check for itself (``mtmd._resolve_backend_device_name`` does exactly that,
    and refuses otherwise).

    FOR A CONFIGURED ``gpu_split_indices`` / ``main_gpu_index``, DO NOT MAP AN
    INDEX FROM THIS LIST AT ALL: use :func:`localm.discover.native_gpu_devices`,
    which derives llama.cpp's device list from this inventory and renumbers into
    it. Those two settings are enumerated, written and read back exclusively in
    that derived space (the GUI selectors, ``resolve_auto_split_ratios`` and
    ``implicit_split_capacity`` all go through it).

    ``description`` is the human device name when the build exposes
    ``ggml_backend_dev_description`` (ggml-vulkan's terse ``name`` is
    "Vulkan<n>"), else "". ``free``/``total`` are ``ggml_backend_dev_memory``'s
    live bytes, 0 when that call fails for a device. ``device_id`` is the
    lower-case PCI bus id ``ggml_backend_dev_get_props`` reports
    (``"0000:2d:00.0"``), present only when the build exports that call and
    the backend knows the id.

    The devices of a CUDA build are read through ``nvidia_look.cards``, which opens no card. Where that does
    not say what one of several has free, only those of *may_open* (``nvidia_look.may_be_opened``; None:
    each) are opened for it, with ``opened`` in the entry; ``free`` of the others is 0, and ``total`` too when
    nothing told it. Every other device is opened to be asked for its memory and its id.

    Calls ``load_lib()`` and per-device native queries IN-PROCESS: the memory
    query shares ``gpu_memory()``'s abort risk (see its RISK docstring), so
    call this ONLY from a process whose crash is acceptable - in practice the
    disposable probe daemon (``_vram_probe``); parents use
    ``gpu_devices_isolated()`` below."""
    load_lib()
    handles = _ggml_dev_handles()
    cnt = _ggml_sym(handles, "ggml_backend_dev_count")
    get = _ggml_sym(handles, "ggml_backend_dev_get")
    type_fn = _ggml_sym(handles, "ggml_backend_dev_type")
    name_fn = _ggml_sym(handles, "ggml_backend_dev_name")
    if not (cnt and get and type_fn and name_fn):
        return None
    desc_fn = _ggml_sym(handles, "ggml_backend_dev_description")
    mem_fn = _ggml_sym(handles, "ggml_backend_dev_memory")
    cnt.restype = ctypes.c_size_t
    get.restype = ctypes.c_void_p
    get.argtypes = [ctypes.c_size_t]
    type_fn.restype = ctypes.c_int
    type_fn.argtypes = [ctypes.c_void_p]
    name_fn.restype = ctypes.c_char_p
    name_fn.argtypes = [ctypes.c_void_p]
    if desc_fn is not None:
        desc_fn.restype = ctypes.c_char_p
        desc_fn.argtypes = [ctypes.c_void_p]
    if mem_fn is not None:
        mem_fn.restype = None
        mem_fn.argtypes = [ctypes.c_void_p,
                           ctypes.POINTER(ctypes.c_size_t),
                           ctypes.POINTER(ctypes.c_size_t)]
    out: list = []
    try:
        n = int(cnt())
    except Exception:
        return None
    unopened: Optional[dict] = None
    for i in range(n):
        try:
            dev = get(i)
            dev_type = int(type_fn(dev))
            if dev_type == GGML_DEV_TYPE_CPU:
                continue
            raw = name_fn(dev)
            name = raw.decode("utf-8", "replace") if raw else f"device{i}"
            desc = ""
            if desc_fn is not None:
                try:
                    raw_d = desc_fn(dev)
                    desc = raw_d.decode("utf-8", "replace") if raw_d else ""
                except Exception:
                    desc = ""   # optional nicety - the name below still identifies it
            opened = False
            if name.startswith("CUDA") and not os.environ.get("GGML_CUDA_DEVICES"):
                nvidia_look = _nvidia_look()
                if unopened is None:
                    unopened = {f"CUDA{c['index']}": c for c in nvidia_look.cards() or []}
                card = unopened.get(name) or {}
                opened = card.get("free") is None
                if not opened or (_several_cuda_devices(n, get, name_fn) and not nvidia_look.may_be_opened(
                        int(name[4:]), card.get("uuid"), may_open)):
                    out.append({"index": len(out), "name": name, "description": desc, "type": dev_type,
                                "free": card.get("free") or 0, "total": card.get("total", 0),
                                **({"device_id": card["device_id"]} if card else {})})
                    continue
            free = total = 0
            if mem_fn is not None:
                try:
                    f = ctypes.c_size_t(0)
                    t = ctypes.c_size_t(0)
                    mem_fn(dev, ctypes.byref(f), ctypes.byref(t))
                    free, total = int(f.value), int(t.value)
                except Exception:
                    free = total = 0   # memory unreadable; the device itself still counts
            entry = {"index": len(out), "name": name, "description": desc,
                     "type": dev_type, "free": free, "total": total}
            device_id = _device_pci_id(handles, dev)
            if device_id:
                entry["device_id"] = device_id
            if opened:
                entry["opened"] = True
            out.append(entry)
        except Exception:
            # One unreadable device must not lose the others.
            continue
    return out


def _nvidia_look():
    """The ``localm.nvidia_look`` module."""
    from localm import nvidia_look
    return nvidia_look


def _several_cuda_devices(count: int, get: Callable, name_of: Callable) -> bool:
    """Whether more than one of the *count* registered devices is a CUDA one."""
    return sum((name_of(get(i)) or b"").startswith(b"CUDA") for i in range(count)) > 1


class _GgmlDevCaps(ctypes.Structure):
    _fields_ = [("async_", ctypes.c_bool), ("host_buffer", ctypes.c_bool),
                ("buffer_from_host_ptr", ctypes.c_bool), ("events", ctypes.c_bool),
                ("mmap_support", ctypes.c_bool)]


class _GgmlDevProps(ctypes.Structure):
    """``struct ggml_backend_dev_props``, with trailing room for fields a newer
    build appends."""
    _fields_ = [("name", ctypes.c_char_p), ("description", ctypes.c_char_p),
                ("memory_free", ctypes.c_size_t), ("memory_total", ctypes.c_size_t),
                ("type", ctypes.c_int), ("device_id", ctypes.c_char_p),
                ("caps", _GgmlDevCaps), ("_room", ctypes.c_char * 256)]


def _device_pci_id(handles, dev) -> Optional[str]:
    """The lower-case PCI bus id of ggml device *dev*
    (``ggml_backend_dev_get_props``' ``device_id``), or None when the build
    does not export the call or the backend does not know the id."""
    props_fn = _ggml_sym(handles, "ggml_backend_dev_get_props")
    if props_fn is None:
        return None
    try:
        props_fn.restype = None
        props_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_GgmlDevProps)]
        props = _GgmlDevProps()
        props_fn(dev, ctypes.byref(props))
        raw = props.device_id
        return raw.decode("ascii", "replace").strip().lower() if raw else None
    except Exception as e:
        logger.debug("ggml_backend_dev_get_props failed (%s)", type(e).__name__)
        return None


def gpu_device_handles() -> list:
    """The ``ggml_backend_dev_t`` handles of the GPU-type
    (:data:`GGML_DEV_TYPE_GPU`) devices of the native registry, in registry
    order: llama.cpp's own device list on a box with a discrete GPU, the
    numbering ``discover.native_gpu_devices`` and the GPU readings are mapped
    to. Reads only each device's type, which initialises no device. Loads the
    native library. Call only in a process whose crash is acceptable (the
    model worker)."""
    load_lib()
    handles = _ggml_dev_handles()
    cnt = _ggml_sym(handles, "ggml_backend_dev_count")
    get = _ggml_sym(handles, "ggml_backend_dev_get")
    type_fn = _ggml_sym(handles, "ggml_backend_dev_type")
    if not (cnt and get and type_fn):
        return []
    cnt.restype = ctypes.c_size_t
    get.restype = ctypes.c_void_p
    get.argtypes = [ctypes.c_size_t]
    type_fn.restype = ctypes.c_int
    type_fn.argtypes = [ctypes.c_void_p]
    out = []
    for i in range(int(cnt())):
        dev = get(i)
        if int(type_fn(dev)) == GGML_DEV_TYPE_GPU:
            out.append(dev)
    return out


def device_pci_id(dev) -> Optional[str]:
    """The lower-case PCI bus id of native device handle *dev*, or None (see
    :func:`_device_pci_id`). On a CUDA or HIP build this initialises the
    device (its properties include a memory reading)."""
    return _device_pci_id(_ggml_dev_handles(), dev)


# Cache of (gpu_device_handle, bound ggml_backend_dev_memory) once resolved, or
# False when unavailable (no GPU / no symbol / multi-GPU). The native lib is loaded
# once for the process lifetime, so the device handle is stable.
_gpu_mem_cache = None
# Whether the device in that cache is of ggml's GPU type.
_gpu_mem_is_gpu = False


def _non_cpu_devices(handles: list) -> Optional[list]:
    """The ``ggml_backend_dev_t`` handles of the devices that are not of the CPU type, or None when
    the registry cannot be read. Reads only each device's type."""
    cnt = _ggml_sym(handles, "ggml_backend_dev_count")
    get = _ggml_sym(handles, "ggml_backend_dev_get")
    type_fn = _ggml_sym(handles, "ggml_backend_dev_type")
    if not (cnt and get and type_fn):
        return None
    cnt.restype = ctypes.c_size_t
    get.restype = ctypes.c_void_p
    get.argtypes = [ctypes.c_size_t]
    type_fn.restype = ctypes.c_int
    type_fn.argtypes = [ctypes.c_void_p]
    try:
        n = int(cnt())
    except Exception:
        return None
    out = []
    for i in range(n):
        try:
            dev = get(i)
            if int(type_fn(dev)) != GGML_DEV_TYPE_CPU:
                out.append(dev)
        except Exception:
            continue
    return out


def several_devices() -> bool:
    """Whether the runtime loaded in this process lists two or more devices past the CPU, for which
    :func:`gpu_memory` and so the probe have no one figure. False with no runtime loaded and when
    the list cannot be read. Opens no device."""
    if _loaded_lib is None:
        return False
    return len(_non_cpu_devices(_ggml_dev_handles()) or []) > 1


def _resolve_gpu_memory():
    """Resolve (single GPU device handle, bound ggml_backend_dev_memory fn), or
    None when there is not exactly one GPU device or the symbol is missing."""
    handles = _ggml_dev_handles()
    type_fn = _ggml_sym(handles, "ggml_backend_dev_type")
    mem_fn = _ggml_sym(handles, "ggml_backend_dev_memory")
    if not (type_fn and mem_fn):
        return None
    gpus = _non_cpu_devices(handles)
    if gpus is None:
        return None
    type_fn.restype = ctypes.c_int
    type_fn.argtypes = [ctypes.c_void_p]
    mem_fn.restype = None
    mem_fn.argtypes = [ctypes.c_void_p,
                       ctypes.POINTER(ctypes.c_size_t),
                       ctypes.POINTER(ctypes.c_size_t)]
    # Exactly one GPU is an unambiguous device to budget against. Zero GPUs (a
    # cpu build) or two or more answer None; the caller reads the device of a
    # load that runs on one of them through discover.load_device_memory_isolated.
    if len(gpus) != 1:
        return None
    global _gpu_mem_is_gpu
    _gpu_mem_is_gpu = int(type_fn(gpus[0])) == GGML_DEV_TYPE_GPU
    return (gpus[0], mem_fn)


# What gpu_memory answers for a GPU device that reports 0 of 0 bytes: the runtime
# sees the card and cannot open it (no video memory left, or its driver fails).
NO_ROOM = (0, 0)
# The probe daemon's refusal to measure a load on such a card.
NO_ROOM_REASON = "the graphics card has no room for a reading"


def gpu_memory() -> Optional[tuple]:
    """(free, total) VRAM bytes of the GPU compute device as the ACTIVE ggml
    backend itself sees it (ggml_backend_dev_memory), :data:`NO_ROOM` when the
    one GPU device reports 0 of 0 bytes, or None when unavailable.

    DO NOT CALL THIS DIRECTLY from a process that must not crash - use
    gpu_memory_isolated() below instead, which runs this exact query in a
    throwaway subprocess. This function is the ISOLATED PROBE'S implementation
    (see _vram_probe.py) and is for direct use only when the caller has
    independently decided the crash risk is acceptable.

    It matches how the model's OWN backend budgets its allocations - the Vulkan /
    CUDA / Metal / bundled-ROCm runtime actually running the model - and needs no
    torch, which the Vulkan/Metal builds ship without.

    RISK: the mem_fn() ctypes call below (ggml_backend_dev_memory) is NOT
    exception-safe against a transient driver failure. llama.cpp's own CUDA/HIP
    error macro treats ANY non-success return from the underlying
    hipMemGetInfo/cudaMemGetInfo as unrecoverable and calls abort() in C - a
    hard, whole-PROCESS crash ("Fatal Python error: Aborted") that no Python
    try/except, including this function's own, can catch.

    Returns None when the native lib is not loaded yet (it is NOT force-loaded
    just to measure), the build lacks the symbol, or there is not exactly one GPU
    device (see _resolve_gpu_memory). This reflects the driver's committed
    budget, not necessarily physical dedicated VRAM: on Windows/WDDM a backend
    allocation that the driver pages to shared system memory still counts against
    this number, and that same budget governs whether the backend's NEXT
    allocation fits or spills."""
    if _loaded_lib is None:
        return None
    global _gpu_mem_cache
    if _gpu_mem_cache is None:
        _gpu_mem_cache = _resolve_gpu_memory() or False
    if not _gpu_mem_cache:
        return None
    dev, mem_fn = _gpu_mem_cache
    free = ctypes.c_size_t(0)
    total = ctypes.c_size_t(0)
    try:
        mem_fn(dev, ctypes.byref(free), ctypes.byref(total))
    except Exception:
        return None
    if total.value <= 0:
        # An accelerator such as BLAS has no memory and reports 0 of 0 too.
        return NO_ROOM if free.value == 0 and _gpu_mem_is_gpu else None
    return (int(free.value), int(total.value))


_ISOLATED_PROBE_TIMEOUT = 5.0     # per-QUERY timeout against the running daemon
# First query after a (re)spawn pays a cold DLL load, so it gets a much larger
# budget than a query against an already-running daemon.
_ISOLATED_PROBE_SPAWN_TIMEOUT = 20.0

# The long-lived probe daemon (see _vram_probe.py): a subprocess.Popen spawned
# once and reused for the rest of this process's lifetime, or None before the
# first query and after a detected crash. Guarded by _PROBE_LOCK - every query
# (spawn-if-needed, write request, read response) happens under the lock so
# concurrent callers cannot interleave writes and reads on the same pipe. A
# query against a live daemon is a pipe round-trip; only the first spawn and any
# crash-triggered respawn pay the DLL load.
import threading as _threading

_PROBE_PROC = None
_PROBE_LOCK = _threading.Lock()
# How many probe_daemon_held() blocks are active (no daemon is spawned above 0).
_PROBE_HOLDS = 0
# The environment that shows the running daemon its cards (discover.shown_cards), None for all.
_PROBE_CARDS: Optional[dict] = None
# Whether a request opened a card in the running daemon, and what each card had free
# before the first one did (discover.driver_free; {}: not known).
_PROBE_ON_CARD = False
_PROBE_FREE_BEFORE: dict = {}
# For a request that every running daemon can answer, whichever cards it sees.
_ANY_CARDS: dict = {}


class _MeasuringBlock:
    """The open :func:`measuring` block: its thread, how deep it is nested, whether a
    load runs in it, and the answers of :func:`reading_of_block`."""

    def __init__(self, owner: int) -> None:
        self.owner, self.depth, self.loads = owner, 0, False
        self.readings: dict = {}


_BLOCK_CHANGED = _threading.Condition()
_block: Optional[_MeasuringBlock] = None


class measuring:
    """Context manager around everything that reads or measures for one load: the probe daemon
    stays for all of it and is ended after it (:func:`leave_cards`). Entered value: whether this
    thread may measure. One thread at a time has the block, others wait for it; while a load
    runs in it (*load*) they do not wait and get False. Nests. Lock order:
    ``engine._LOAD_LOCK``, this block, ``_PROBE_LOCK``."""

    def __init__(self, *, load: bool = False) -> None:
        self._load, self._entered = load, False

    def __enter__(self) -> bool:
        global _block
        me = _threading.get_ident()
        with _BLOCK_CHANGED:
            while _block is not None and _block.owner != me:
                if _block.loads and not self._load:
                    return False
                _BLOCK_CHANGED.wait()
            _block = _block or _MeasuringBlock(me)
            _block.depth += 1
            _block.loads = _block.loads or self._load
            _BLOCK_CHANGED.notify_all()
        self._entered = True
        return True

    def __exit__(self, *exc) -> None:
        global _block
        if not self._entered or _block is None:
            return
        try:
            if _block.depth == 1:
                leave_cards(now=True)
        finally:
            with _BLOCK_CHANGED:
                _block.depth -= 1
                if not _block.depth:
                    _block = None
                _BLOCK_CHANGED.notify_all()


def reading_of_block(read):
    """``read()``, taken once in this thread's :func:`measuring` block and the same for the rest
    of it (:func:`forget_readings`); outside one it is taken anew."""
    block = _block
    if block is None or block.owner != _threading.get_ident():
        return read()
    key = getattr(read, "__name__", read)
    if key not in block.readings:
        block.readings[key] = read()
    return block.readings[key]


def forget_readings() -> None:
    """Make :func:`reading_of_block` read anew in this thread's block."""
    if _block is not None and _block.owner == _threading.get_ident():
        _block.readings.clear()


def _discover():
    """The ``localm.discover`` module."""
    from localm import discover
    return discover


# How long the memory of an ended daemon is waited for, how often it is looked at, and
# how much may be missing of what was free before.
_LEAVE_WAIT_S = 3.0
_LEAVE_POLL_S = 0.1
_LEAVE_SLACK_BYTES = 64 * 1024 ** 2


def leave_cards(*, now: bool = False) -> bool:
    """End the probe daemon where a request opened a card in it, and wait until the cards have
    the memory again they had before. False when that did not happen within
    :data:`_LEAVE_WAIT_S`. Nothing is done where the runtime itself bounds its cards
    (``discover.reads_from_driver``), in a process that has loaded the runtime, and, without
    *now*, while a :func:`measuring` block is open, which does it at its end."""
    if not _PROBE_ON_CARD or _loaded_lib is not None or (_block is not None and not now):
        return True
    discover = _discover()
    if not discover.reads_from_driver():
        return True
    before = dict(_PROBE_FREE_BEFORE)
    stop_probe_daemon()
    until = time.monotonic() + _LEAVE_WAIT_S
    while before:
        found = discover.driver_free()
        if not found or all(found.get(i, free) >= free - _LEAVE_SLACK_BYTES for i, free in before.items()):
            return True
        if time.monotonic() >= until:
            logger.debug("vram-probe: %.1fs after the daemon ended the cards have %s bytes free, "
                         "before it was asked %s", _LEAVE_WAIT_S, found, before)
            return False
        time.sleep(_LEAVE_POLL_S)
    return True


def _spawn_probe_daemon(cards: Optional[dict] = None):
    """Start the long-lived VRAM-probe daemon, with the environment *cards* (None as a value:
    the variable is removed) on top of this process's own. Caller holds _PROBE_LOCK.
    Line-buffered stdin/stdout text pipes (bufsize=1) so a single print()/
    readline() on either side is exactly one protocol message - see
    _vram_probe.py for the request/response contract. stderr is discarded; a
    load failure is carried in the protocol itself as an "ERR <cause>" reply.

    Spawned via ``_mp_spawn.interpreter_for_localm_children()``, NOT bare
    ``sys.executable``: inside a Windows multiprocessing-spawn worker,
    ``sys.executable`` is the BASE interpreter, whose children get no venv
    context, so a daemon spawned from it cannot resolve localm or the
    localm-llama-runtime wheel and answers ERR to every query. The resolver keeps
    ``sys.executable`` for ordinary venv processes and only redirects where that
    would fail."""
    import subprocess
    from localm import comgr_temp, selfcmd
    from localm._mp_spawn import interpreter_for_localm_children
    global _PROBE_CARDS
    comgr_temp.watch()
    _PROBE_CARDS = dict(cards) if cards else None
    env = {k: v for k, v in {**os.environ, **(cards or {})}.items() if v is not None}
    return subprocess.Popen(
        selfcmd.module_argv("localm.inference.backends.llamacpp._vram_probe",
                            python=interpreter_for_localm_children(), flags=("-u",)),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, bufsize=1, env=env if cards else None)


def _readline_with_timeout(stream, timeout: float) -> Optional[str]:
    """stream.readline() with a timeout, so a daemon that hangs cannot stall the
    caller. Python's blocking file-object readline() has no native timeout, so
    the read runs in a daemon THREAD (a Windows pipe handle offers no
    select()-style wait) and this function waits on it with a timeout via a
    queue; on timeout the reader thread is abandoned rather than joined, so this
    function never blocks past `timeout`. Returns None on timeout, EOF (empty
    read - the daemon exited or crashed), or any read error."""
    import queue
    q: queue.Queue = queue.Queue(maxsize=1)

    def _reader():
        try:
            q.put(stream.readline())
        except Exception:
            q.put(None)

    t = _threading.Thread(target=_reader, daemon=True)
    t.start()
    try:
        line = q.get(timeout=timeout)
    except queue.Empty:
        return None
    if not line:
        return None                      # EOF - the daemon process ended
    return line


def gpu_memory_isolated() -> Optional[tuple]:
    """Like gpu_memory(), but SAFE to call automatically: queries the long-lived
    VRAM-probe daemon (spawning or respawning it as needed) so a native abort
    there (see gpu_memory()'s RISK section) only kills that disposable
    subprocess, never this one. This is the function GgufBackend._free_vram_bytes
    calls when torch cannot answer.

    Returns None on ANY failure - spawn failure, a query timeout, the daemon
    replying "ERR" (its own load_lib()/query failed), or the daemon having
    crashed/exited (detected via poll() or a read returning EOF) - exactly
    gpu_memory()'s own "unmeasurable" contract. Never raises. A crashed or
    unresponsive daemon is killed and cleared so the NEXT call spawns a fresh
    one.

    Cost: a plain pipe round-trip after the first call in this process; the first
    call (or the first after a crash) pays the daemon's cold start, several
    seconds for the import + load_lib() + query chain. Not cached beyond that:
    each successful query reflects current, live VRAM state."""
    def _parse(line: str):
        free_s, total_s = line.split()
        return int(free_s), int(total_s)
    answer = _probe_roundtrip("q\n", _parse, opens=True)
    leave_cards()
    return answer if isinstance(answer, tuple) else None


def gpu_devices_isolated() -> Optional[list]:
    """``native_device_inventory()``, read crash-isolated via the same probe
    daemon as ``gpu_memory_isolated()`` (the "devices" request line - see
    _vram_probe.py's protocol). Returns the inventory list (possibly empty),
    or ``None`` when it cannot be read this call - spawn/write failure,
    timeout, EOF, an "ERR" reply, or a desynced (non-JSON / wrong-shape)
    reply. Never raises; safe to call from a process that must not crash."""
    import json

    def _parse(line: str):
        devs = json.loads(line)
        if not isinstance(devs, list) or not all(
                isinstance(d, dict) and isinstance(d.get("index"), int)
                for d in devs):
            raise ValueError("device inventory reply has the wrong shape")
        return devs
    discover = _discover()
    allowed = discover._may_open()
    request = "devices" if allowed is None else f"devices may-open={_nvidia_look().as_text(allowed)}"
    answer = _probe_roundtrip(request + "\n", _parse, opens=True)
    leave_cards()
    if not isinstance(answer, list):
        return None
    discover._say_opened([{**d, "name": d.get("description") or d["name"]} for d in answer], "the llama.cpp probe")
    for d in answer:
        d.pop("opened", None)
    return answer


def adapter_budgets_isolated() -> Optional[list]:
    """``[(budget, usage, dedicated, name, luid), ...]``, the DXGI video memory reading
    of each hardware adapter as the probe daemon sees it (the "budgets"
    request; ``usage`` is the daemon's own), the shape of
    ``gpu_usage._dxgi_adapters``. ``None`` when it cannot be read this call
    (off Windows, no daemon, no answer). Never raises."""
    import json

    def _parse(line: str):
        rows = json.loads(line)
        if not isinstance(rows, list) or not all(
                isinstance(r, list) and len(r) == 5 and isinstance(r[0], int)
                and isinstance(r[1], int) and isinstance(r[2], int)
                and isinstance(r[4], str) for r in rows):
            raise ValueError("budgets reply has the wrong shape")
        return [tuple(r) for r in rows]
    answer = _probe_roundtrip("budgets\n", _parse, cards=_ANY_CARDS)
    return answer if isinstance(answer, list) else None


def runtime_identity() -> str:
    """The runtime resolved now, by library file and modification time. The probe
    daemon reports the identity it loaded, so an answer is only used for the
    runtime it describes."""
    try:
        binary_dir = runtime_binary_dir()
        if binary_dir is None:
            return "none"
        lib = Path(binary_dir) / lib_filename()
        return f"{lib}|{lib.stat().st_mtime_ns}"
    except (OSError, RuntimeError):
        return "unknown"


def grammar_opaque_tokens_isolated() -> Optional[tuple]:
    """``(opaque, identity)``: whether the runtime keeps a token named in a
    grammar's token rule out of every character rule, and the
    :func:`runtime_identity` the probe daemon loaded when it answered (the
    "opaque" request; see ``_vram_probe._opaque_tokens``). ``None`` when it
    cannot be read this call: the daemon did not start, did not answer, or the
    check could not tell. Never raises."""
    def _parse(line: str):
        verdict, _, identity = line.partition(" ")
        return {"0": False, "1": True}[verdict], identity
    answer = _probe_roundtrip("opaque\n", _parse, cards=_ANY_CARDS)
    return answer if isinstance(answer, tuple) else None


# The cause the daemon gave in its last ERR reply ("" after any other outcome).
_PROBE_LAST_ERROR = ""


def last_probe_error() -> str:
    """The cause the probe daemon gave in the ERR reply of the last round-trip,
    or "" when that round-trip ended any other way. Read right after a call
    that returned None; not safe to rely on when several threads query."""
    return _PROBE_LAST_ERROR


_BREAKDOWN_TIMEOUT = 90.0         # one "breakdown" request: a model handle load and its contexts


def breakdown_isolated(params: dict, n_ctxs: list) -> Optional[dict]:
    """``{"read": {n_ctx: {buffer type: [model, context, compute]}}, "why": str}``:
    the memory a main context of each of *n_ctxs* cells would hold for the load
    described by *params* (the worker parameters ``GgufBackend._load_native``
    builds; ``cards`` are those of the load: ``env``, what shows them to the daemon,
    ``discover.shown_cards``, and ``index``, their numbers), read by the probe daemon from a handle of the model loaded without
    allocating (the "breakdown" request, ``GgufWorker.measure_breakdowns``).
    ``read`` holds the contexts that were read, ``why`` the first reason one
    was not. ``None`` when the daemon cannot answer this call (no daemon, no
    reply within :data:`_BREAKDOWN_TIMEOUT`, the model does not load), and with
    :data:`NO_ROOM_REASON` when no card has room for the opened one it needs. Notes how
    much an opened card takes (``_measured.note_opened_card``). Never raises."""
    import json

    def _parse(line: str):
        answer = json.loads(line)
        read = answer["read"]
        if (not isinstance(read, dict) or not isinstance(answer["why"], str)
                or not all(isinstance(v, dict) for v in read.values())):
            raise ValueError("breakdown reply has the wrong shape")
        return {"read": {int(k): {str(n): [int(x) for x in f] for n, f in v.items()}
                         for k, v in read.items()},
                "why": answer["why"]}
    from ._measured import _identity
    params = dict(params)
    cards = params.pop("cards", None) or {}
    try:
        request = "breakdown " + json.dumps({"params": params,
                                             "n_ctxs": [int(n) for n in n_ctxs],
                                             "stamp": _identity(params.get("model_path", ""))}) + "\n"
    except (TypeError, ValueError) as e:
        logger.debug("vram-probe: breakdown request not sent (%s)", e)
        return None
    from . import _measured
    discover = _discover()
    global _PROBE_LAST_ERROR
    card = reading_of_block(discover.load_card_reading)
    if card is not None and not _PROBE_ON_CARD and card["free"] < _measured.opened_card_bytes():
        _PROBE_LAST_ERROR = NO_ROOM_REASON
        return None
    opened = cards.get("index")
    early = _driver_free_of(opened) if not _PROBE_ON_CARD else {}
    answer = _probe_roundtrip(request, _parse, timeout=_BREAKDOWN_TIMEOUT, cards=cards.get("env"), opens=opened or True)
    if early and isinstance(answer, dict) and early.keys() == _PROBE_FREE_BEFORE.keys() and all(
            abs(free - _PROBE_FREE_BEFORE[i]) <= 16 * 1024 ** 2 for i, free in early.items()):
        _measured.note_opened_card(_PROBE_FREE_BEFORE, _driver_free_of(opened))
    return answer if isinstance(answer, dict) else None


def _driver_free_of(cards: Optional[list]) -> dict:
    """``discover.driver_free`` of the cards with the numbers *cards* (None: every card), {} where
    the drivers are not asked (``discover.reads_from_driver``)."""
    discover = _discover()
    found = discover.driver_free() if discover.reads_from_driver() else {}
    return {i: free for i, free in found.items() if cards is None or i in cards}


def _probe_roundtrip(request: str, parse, timeout: Optional[float] = None, *,
                     cards: Optional[dict] = None, opens: Union[bool, list] = False) -> Optional[object]:
    """One request/reply round-trip against the long-lived probe daemon
    (spawning or respawning it as needed), entirely under ``_PROBE_LOCK`` so
    concurrent callers cannot interleave writes/reads on the shared pipe.
    Shared by ``gpu_memory_isolated`` and ``gpu_devices_isolated`` so both
    queries keep the identical daemon lifecycle, lock, and timeout discipline.

    The daemon that answers sees the cards of the environment *cards* (None: all of them); one
    that sees others is ended first, unless *cards* is :data:`_ANY_CARDS`. *opens* says that
    the request may open a card, with a list which ones (their numbers), which
    :func:`leave_cards` then ends the daemon for.

    *parse* maps a non-ERR reply line to the caller's result; a *parse* raise
    means protocol DESYNC - the daemon is killed and cleared so the NEXT call
    respawns fresh rather than trusting a desynced pipe again. Returns
    *parse*'s result, or ``None`` on: spawn/write failure, reply timeout, EOF
    (daemon crashed/exited), an "ERR" reply (the daemon is alive and answered
    "genuinely unmeasurable" - it is NOT killed), desync, or while
    :class:`probe_daemon_held` is active (nothing is spawned)."""
    global _PROBE_PROC, _PROBE_LAST_ERROR, _PROBE_ON_CARD, _PROBE_FREE_BEFORE

    def sees_others() -> bool:
        return (cards is not _ANY_CARDS and _PROBE_PROC is not None
                and (cards or None) != (_PROBE_CARDS or None))
    if sees_others():
        stop_probe_daemon()
    before: dict = {}
    if opens and not _PROBE_ON_CARD and _loaded_lib is None:
        before = _driver_free_of(opens if isinstance(opens, list) else None)
    with _PROBE_LOCK:
        _PROBE_LAST_ERROR = ""
        if _PROBE_HOLDS > 0:
            return None
        if sees_others():
            _kill_and_clear_probe()
        first_spawn = False
        if _PROBE_PROC is None or _PROBE_PROC.poll() is not None:
            try:
                if _PROBE_PROC is not None:
                    _PROBE_PROC.kill()
            except Exception:
                pass
            try:
                _PROBE_ON_CARD = False
                _PROBE_PROC = _spawn_probe_daemon(cards) if cards else _spawn_probe_daemon()
                first_spawn = True
            except Exception as e:
                # Logged, not swallowed: a silent None here is
                # indistinguishable from "no GPU" to every caller.
                logger.debug("vram-probe: daemon spawn failed (%s)", e)
                _PROBE_PROC = None
                return None
        proc = _PROBE_PROC
        if opens and not _PROBE_ON_CARD:
            _PROBE_ON_CARD, _PROBE_FREE_BEFORE = True, before
        try:
            proc.stdin.write(request)
            proc.stdin.flush()
        except Exception as e:
            logger.debug("vram-probe: request write failed (%s); a fresh daemon "
                         "spawns on the next query", e)
            _kill_and_clear_probe()
            return None
        if timeout is None:
            timeout = (_ISOLATED_PROBE_SPAWN_TIMEOUT if first_spawn
                       else _ISOLATED_PROBE_TIMEOUT)
        elif first_spawn:
            timeout += _ISOLATED_PROBE_SPAWN_TIMEOUT
        line = _readline_with_timeout(proc.stdout, timeout)
        if line is None:
            logger.debug("vram-probe: no reply (timeout after %.1fs, or EOF - "
                         "daemon rc=%s, None means still running); killed, a "
                         "fresh daemon spawns on the next query",
                         timeout, proc.poll())
            _kill_and_clear_probe()
            return None
        line = line.strip()
        if line.startswith("ERR") or not line:
            # The daemon is alive and answered "genuinely unmeasurable". A load
            # failure on its side arrives as "ERR <cause>" and is logged here;
            # its stderr is discarded.
            logger.debug("vram-probe: daemon answered unmeasurable%s",
                         f" ({line[4:]})" if len(line) > 4 else "")
            _PROBE_LAST_ERROR = line[4:].strip()
            return None
        try:
            return parse(line)
        except Exception as e:
            logger.debug("vram-probe: reply desync (%.80r: %s); daemon killed, "
                         "a fresh one spawns on the next query", line, e)
            _kill_and_clear_probe()      # protocol desync - do not trust this daemon again
            return None


def probe_daemon_running() -> bool:
    """True while the probe daemon is alive."""
    with _PROBE_LOCK:
        return _PROBE_PROC is not None and _PROBE_PROC.poll() is None


def _probe_descendants(proc) -> list:
    """``(pid, start)`` of each running descendant of the process *proc*,
    deepest first (``install_manifest.descendants``). On Windows a daemon started through a
    venv launcher is that launcher, and the process that loads the runtime is
    its child. Empty when processes cannot be listed. Never raises."""
    try:
        from localm import install_manifest
        pid = proc.pid
        procs = install_manifest.list_processes()
        if not procs:
            return []
        by_pid = {p[0]: p for p in procs}
        return [(d, by_pid[d][3]) for d in install_manifest.descendants(by_pid, pid)
                if d != pid]
    except Exception as e:
        logger.debug("vram-probe: could not list the daemon's processes (%s)", e)
        return []


def stop_probe_daemon(wait: float = 5.0, lock_wait: float = -1) -> None:
    """Stop the probe daemon, if one is running, and its descendants
    (:func:`_probe_descendants`), waiting up to *wait* seconds for each of them
    to exit, so the runtime it loaded is free on return. A running query is waited
    for *lock_wait* seconds (-1: until it ends); after that nothing is stopped. The
    next query spawns a fresh one. Never raises."""
    if not _PROBE_LOCK.acquire(timeout=lock_wait):
        logger.debug("vram-probe: not stopped, a query runs")
        return
    try:
        proc = _PROBE_PROC
        children = _probe_descendants(proc) if proc is not None and proc.poll() is None else []
        _kill_and_clear_probe()
        if proc is not None:
            try:
                proc.wait(timeout=wait)
            except Exception as e:
                logger.debug("vram-probe: stopped daemon did not exit within "
                             "%.1fs (%s)", wait, type(e).__name__)
            if children:
                from localm import install_manifest
                for pid, start in children:
                    if not install_manifest._stop(pid, timeout=wait, start=start):
                        logger.debug("vram-probe: process %s of the stopped daemon did "
                                     "not exit within %.1fs", pid, wait)
    finally:
        _PROBE_LOCK.release()


class probe_daemon_held:
    """Context manager: on entry stops the probe daemon (:func:`stop_probe_daemon`);
    while active no query spawns one (each answers None, "unmeasurable"), so no
    process of this install holds the runtime for the GPU meter. Nests."""

    def __enter__(self):
        global _PROBE_HOLDS
        with _PROBE_LOCK:
            _PROBE_HOLDS += 1
        stop_probe_daemon()
        return self

    def __exit__(self, *exc):
        global _PROBE_HOLDS
        with _PROBE_LOCK:
            _PROBE_HOLDS = max(0, _PROBE_HOLDS - 1)
        return False


def _kill_and_clear_probe() -> None:
    """Caller holds _PROBE_LOCK. Best-effort kill of a dead/hung/desynced daemon
    so the NEXT gpu_memory_isolated() call spawns a fresh one."""
    global _PROBE_PROC, _PROBE_ON_CARD
    _PROBE_ON_CARD = False
    if _PROBE_PROC is not None:
        try:
            _PROBE_PROC.kill()
        except Exception:
            pass
    _PROBE_PROC = None
