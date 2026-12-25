# SPDX-License-Identifier: AGPL-3.0-or-later
"""Load-testing a provisioned runtime in a child interpreter, and turning a
failed load into a one-line cause.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import click

import localm.setup_llama as _sl
from localm import selfcmd

_EXC_HEADER_RE = re.compile(
    r"^(?:[\w.]+\.)?\w*(?:Error|Exception|Warning|Interrupt|Exit)(?::|\s|\Z)")


def _informative_error_line(text: str) -> str:
    """Pull the line that actually explains a failed load from a subprocess's
    captured output.

    A Python traceback ends with the exception, but when that exception carries a
    MULTI-LINE message the literal last line is not the cause. ``load_lib()``
    raises a ``RuntimeError`` whose first line is the real dlopen error (e.g.
    ``libgomp.so.1: cannot open shared object file``) followed by four
    re-provision hint lines; a blind ``splitlines()[-1]`` returns the last hint
    (``localm setup-llama --backend amd-rocm --force  (AMD RX 6000)``) and throws
    the actual cause away, so setup reports a nonsensical "still failed to load
    (<a command>)" reason.

    Prefer the exception HEADER line (``SomeError: <cause>``), which carries the
    real error even when the message spans several lines; fall back to the last
    non-empty line when the output is not a recognisable traceback."""
    lines = [ln.rstrip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return "library failed to load"
    for ln in reversed(lines):
        if _EXC_HEADER_RE.match(ln.lstrip()):
            return ln.strip()
    return lines[-1].strip()


# Sonames known to reach the dlopen error a load failure can carry, mapped to
# the Debian/Ubuntu package that provides them - used only to phrase an
# actionable message. libgomp.so.1 is bundled automatically on Linux (see
# _bundle_missing_native_deps), so this fires for it only when that bundling
# did not run or did not help; a vendor library like libvulkan genuinely has
# to come from the system either way.
_KNOWN_SHARED_LIB_PACKAGES = {
    "libgomp.so.1": "libgomp1",
    "libvulkan.so.1": "libvulkan1 (or your GPU vendor's Vulkan ICD/driver package)",
}


_MISSING_SO_RE = re.compile(r"([\w.+-]+\.so(?:\.[\w.]+)?): cannot open shared object file")


# The clause localm.vc_runtime.describe_missing writes into the loader's error
# on Windows: "<a.dll>[, <b.dll>...] is|are missing (the Microsoft Visual C++
# runtime; needed by ...)" or the same without the runtime label.
_MISSING_DLL_RE = re.compile(
    r"((?:[\w.+-]+\.dll)(?:, [\w.+-]+\.dll)*) (?:is|are) missing "
    r"\((the Microsoft Visual C\+\+ runtime; )?needed by ([^)]*)\)", re.IGNORECASE)


def _name_missing_dll(detail: str) -> Optional[str]:
    """The Windows half of :func:`_name_missing_shared_lib`."""
    m = _MISSING_DLL_RE.search(detail or "")
    if not m:
        return None
    names, vc, users = m.group(1), m.group(2), m.group(3)
    if vc:
        from localm import vc_runtime
        return f"{names} (the Microsoft Visual C++ runtime) - {vc_runtime.install_hint()}"
    return (f"{names} (needed by {users}) - install the driver or program that "
            "provides it, then retry")


def _name_missing_shared_lib(detail: str) -> Optional[str]:
    """A plain-words description of the OS shared library a dlopen failure in
    *detail* named, or None when *detail* is not that shape.

    *detail* is already the trimmed exception-header line
    _informative_error_line produces (e.g. ``RuntimeError: Failed to load
    libllama.so from ...: libgomp.so.1: cannot open shared object file: No
    such file or directory``); this pulls the soname back out of it rather
    than re-running the load probe. On Windows the loader's error names the
    missing DLL itself (see ``_loader.missing_dll_clause``)."""
    named = _name_missing_dll(detail)
    if named:
        return named
    m = _MISSING_SO_RE.search(detail or "")
    if not m:
        return None
    soname = m.group(1)
    package = _KNOWN_SHARED_LIB_PACKAGES.get(soname)
    if package:
        return f"{soname} - on Debian/Ubuntu: sudo apt install {package}"
    return f"{soname} - install the OS package that provides it, then retry"


# Exit codes the load probe uses to tell its outcomes apart STRUCTURALLY rather
# than by matching text in a traceback. 88 predates this. 89 exists so the tag
# walk-back can fire on an ABI rejection SPECIFICALLY and not on, say, a CUDA
# build refusing to load because the driver is too old - those need opposite
# responses (walk back a release vs fall back to another backend), and telling
# them apart by grepping an exception message would depend on wording that is
# upstream's to change, not ours.
_PROBE_NO_BACKENDS = 88


_PROBE_ABI_MISMATCH = 89


_PROBE_MODEL_FAILED = 91


# The prefix _native_loads_ok puts on an ABI rejection. A string WE own on both
# ends - written here, matched by _is_abi_rejection - so it cannot drift with
# anyone else's message. Not a substring search over a traceback.
_ABI_REJECT_PREFIX = "the runtime does not match this build's struct layout"


# load_lib() runs verify_abi and RE-RAISES (see _loader.py: `except Exception:
# _loaded_lib = None; raise`), so AbiMismatch propagates out uncaught and can be
# caught here. Verified by reading that call site, not assumed.
# argv: a model file (``tiny_model``) to load, on the GPU where there is one, and to
# decode two tokens with.
_LOAD_PROBE_CODE = f"""\
import sys
from localm.inference.backends.llamacpp import _loader
from localm.inference.backends.llamacpp._abi import AbiMismatch
try:
    _loader.load_lib()
except AbiMismatch as e:
    sys.stderr.write(str(e))
    sys.exit({_PROBE_ABI_MISMATCH})
if not _loader.compute_backends_available():
    sys.exit({_PROBE_NO_BACKENDS})
try:
    from localm.inference.backends.llamacpp.llama import LlamaCpp
    model = LlamaCpp(sys.argv[1], n_ctx=64, n_gpu_layers=99)
    for _ in model._generate([1, 10, 11], 2, 0.0, 1, 1.0, 1.0):
        pass
    model.close()
except Exception as e:
    sys.stderr.write(type(e).__name__ + ": " + str(e).split(chr(10))[0])
    sys.exit({_PROBE_MODEL_FAILED})
"""

# Seconds the load test may take (a GPU backend may compile its shaders in it).
_LOAD_PROBE_LIMIT_S = 300


_PROBE_NO_GPU_DEVICE = 90
# The only GPU devices are graphics inside the processor.
_PROBE_ONLY_INTEGRATED = 91
_ONLY_INTEGRATED = "it found only the graphics inside the processor, not "


_GPU_LOAD_PROBE_CODE = f"""\
import sys
from localm.inference.backends.llamacpp import _loader
from localm.inference.backends.llamacpp._abi import AbiMismatch
try:
    _loader.load_lib()
except AbiMismatch as e:
    sys.stderr.write(str(e))
    sys.exit({_PROBE_ABI_MISMATCH})
devices = _loader.compute_devices()
if any(kind == _loader.GGML_DEV_TYPE_GPU for _, kind in devices):
    sys.exit(0)
sys.stdout.write(", ".join(name for name, _ in devices) or "none")
if _loader.has_gpu_device():
    sys.exit({_PROBE_ONLY_INTEGRATED})
import ctypes
d = _loader.runtime_binary_dir()
for p in sorted(d.glob(_loader._ggml_glob())) if d is not None else []:
    kind = next((k for k in ("cuda", "hip", "sycl", "vulkan") if "ggml-" + k in p.name.lower()), None)
    if kind is None:
        continue
    try:
        ctypes.CDLL(str(p))
    except OSError as e:
        msg = str(e).splitlines()[0] if str(e) else type(e).__name__
        if "Could not find module" in msg:
            msg = _loader.missing_dll_clause(d, [p]) or "it or a library it needs is missing"
        sys.stdout.write("\\n" + p.name + " did not load: " + msg)
    if kind == "cuda":
        lib = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
        try:
            ctypes.CDLL(lib)
        except OSError:
            sys.stdout.write("\\n" + lib + " is missing: the NVIDIA driver provides it")
    break
sys.exit({_PROBE_NO_GPU_DEVICE})
"""


_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

# Times a load test that could not be made is tried, and the seconds in between.
_TRIES, _PAUSE_S = 3, 2.0

#: Everything the last failed load test of :func:`_native_loads_ok` wrote, or "".
last_failed_output = ""


class LoadTestNotRun(click.ClickException):
    """The load test could not be made; nothing is known about the build."""


def _run_probe(code: str, *args: str, env: Optional[dict] = None, limit_s: int = 120):
    """Run the load test *code* in a fresh interpreter. Raises subprocess.TimeoutExpired,
    and OSError when the interpreter could not be started."""
    return subprocess.run(selfcmd.code_argv(code, *args), capture_output=True, text=True,
                          timeout=limit_s, env=env, creationflags=_NO_WINDOW)


def _made(test):
    """What *test* returns, tried again when it could not be made (OSError). Raises
    :class:`LoadTestNotRun`."""
    tries = _TRIES
    while True:
        try:
            return test()
        except OSError as e:
            tries -= 1
            if not tries:
                raise _sl.LoadTestNotRun(f"the load test of the runtime could not be run: {e}") from e
            time.sleep(_PAUSE_S)


def _run_model_probe(env: Optional[dict]):
    """:func:`_run_probe` of :data:`_LOAD_PROBE_CODE` on a tiny model, in a temporary
    folder or, where none can be used, in the data folder."""
    from localm.config import home_dir
    from localm.setup_llama import tiny_model
    tmp = None
    try:
        try:
            tmp = tempfile.mkdtemp(prefix="localm-runtime-check-")
            model = tiny_model.write(Path(tmp) / "check.gguf")
        except OSError:
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)
            tmp = tempfile.mkdtemp(prefix=".runtime-check-", dir=home_dir())
            model = tiny_model.write(Path(tmp) / "check.gguf")
        return _run_probe(_LOAD_PROBE_CODE, str(model), env=env, limit_s=_LOAD_PROBE_LIMIT_S)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def _is_abi_rejection(detail: Optional[str]) -> bool:
    """Whether *detail* is _native_loads_ok reporting OUR OWN ABI gate refusing
    the runtime, as opposed to any other load failure.

    The discriminator for the tag walk-back: an ABI rejection means the BUILD is
    wrong for this code, which a different release can fix; every other load
    failure is about this machine, which a different release cannot."""
    return str(detail or "").startswith(_ABI_REJECT_PREFIX)


def _native_loads_ok(env: Optional[dict] = None) -> tuple:
    """Load-test the provisioned native library in a FRESH interpreter, exactly
    as ``localm run`` will, AND confirm it registered a compute backend and loads and
    runs a tiny model. A build
    can load cleanly yet register ZERO backends ("no backends are loaded"), which
    must count as a FAILED provision, not a silent success - otherwise
    _provision_with_fallback's "prove it loads" guarantee holds only for
    self-registering builds and a broken runtime slips through, failing only at
    the first model load with the real cause already lost. A subprocess keeps the
    setup process clean (the loader mutates the DLL/lib search path) and matches
    the real run environment. *env* is the child's environment (default this
    process's). Returns (ok, last_error_line), False only for what the build itself did;
    raises :class:`LoadTestNotRun` when the test could not be made."""
    try:
        r = _made(lambda: _run_model_probe(env))
    except subprocess.TimeoutExpired as e:
        return False, str(e)
    if r.returncode == 0:
        return True, ""
    global last_failed_output
    last_failed_output = f"{r.stdout or ''}{r.stderr or ''}".strip()
    if r.returncode == _PROBE_NO_BACKENDS:
        return False, ('runtime loaded but registered no compute backends '
                       '("no backends are loaded") - this build does not fit this machine')
    if r.returncode == _PROBE_MODEL_FAILED:
        why = _informative_error_line((r.stderr or "").strip())
        return False, f"the runtime loaded but could not run a model: {why}"
    if r.returncode == _PROBE_ABI_MISMATCH:
        # Kept behind its own prefix so callers can recognise this specific
        # outcome without re-parsing upstream's wording - see _is_abi_rejection.
        why = _informative_error_line((r.stderr or "").strip()) or "layout drift"
        return False, f"{_ABI_REJECT_PREFIX}: {why}"
    detail = (r.stderr or r.stdout or "").strip()
    if not detail and r.returncode:
        return False, f"the load test ended with exit code {r.returncode:#x}"
    return False, _informative_error_line(detail)


def _native_gpu_loads_ok(env: Optional[dict] = None) -> tuple:
    """Like :func:`_native_loads_ok`, but passes only when the runtime registers
    a GPU. Graphics inside the processor count when the machine has no separate
    card (``hwdetect.separate_cards``). A GPU build whose GPU library fails to load still
    registers the CPU device, which satisfies :func:`_native_loads_ok`. Returns
    (ok, last_error_line); the failure line names the devices that did register.
    *env* is the child's environment (default this process's). Raises
    :class:`LoadTestNotRun` when the test could not be made."""
    try:
        r = _made(lambda: _run_probe(_GPU_LOAD_PROBE_CODE, env=env))
    except subprocess.TimeoutExpired as e:
        return False, str(e)
    if r.returncode == 0:
        return True, ""
    if r.returncode == _PROBE_ONLY_INTEGRATED:
        from localm import hwdetect
        missing = hwdetect.separate_cards(hwdetect.detect())
        if not missing:
            return True, ""
        return False, ("the runtime loaded but registered no GPU device "
                       f"(registered: {(r.stdout or '').strip()}); "
                       f"{_ONLY_INTEGRATED}{', '.join(missing)}")
    if r.returncode == _PROBE_NO_GPU_DEVICE:
        lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
        registered = lines[0] if lines else "none"
        causes = "; ".join(lines[1:]) or "the GPU driver libraries may be missing"
        return False, ("the runtime loaded but registered no GPU device "
                       f"(registered: {registered}); {causes}")
    if r.returncode == _PROBE_ABI_MISMATCH:
        why = _informative_error_line((r.stderr or "").strip()) or "layout drift"
        return False, f"{_ABI_REJECT_PREFIX}: {why}"
    detail = (r.stderr or r.stdout or "").strip()
    return False, _informative_error_line(detail)
